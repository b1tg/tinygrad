from __future__ import annotations
import functools, threading
from typing import Callable
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.engine.jit import _TinyJit
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, _GGML_QUANT, find_packed
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import ops as mops
from slopkernels.models.helpers import embed, kv_update, make_lin, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.qwen4exp import Qwen4ExpConfig, ple_hash_ids

class _PLERunner(LLMRunner):
  def __init__(self, jits:dict[int, _TinyJit], weights:dict[str, Tensor], max_context:int, on_chunk:Callable[[list[int], int, int, int], None]):
    super().__init__(jits, weights, max_context, recurrent=True)
    self._on_chunk = on_chunk

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    max_cs = self._buckets[-1] if self._buckets else 1
    chunk_size = min(chunk_size, max_cs) if chunk_size is not None else max_cs
    v_start_pos, v_toks = UOp.variable("start_pos", 0, self.max_context - 1), {cs: UOp.variable("toks", 1, cs) for cs in self._buckets}
    temp, start_pos = Tensor([temperature]), self.get_start_pos(tokens)
    self._cached_tokens, out, prompt_len = [], None, len(tokens)
    if start_pos == 0: self._ring_hwm = 0
    while len(tokens) < self.max_context:
      n_toks = min(chunk_size, len(tokens) - start_pos)
      cs = next((c for c in self._buckets if c >= n_toks), max_cs) if n_toks > 1 else 1
      sp = v_start_pos.bind(start_pos)
      if start_pos < prompt_len:
        inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (cs - n_toks)], dtype="int32")
        if cs > 1: inp = inp[:, :v_toks[cs].bind(n_toks)]
      else: inp = unwrap(out)
      self._on_chunk(tokens, start_pos, n_toks, cs)
      self._ring_hwm = max(self._ring_hwm, start_pos + n_toks)
      out = self.jits[cs](inp.contiguous(), temp, sp).realize()
      start_pos += n_toks
      if start_pos < len(tokens): continue
      tokens.append(tok := int(out.item()))
      self._cached_tokens = tokens[:-1]
      yield tok

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None,
          ple_entry:tuple[Tensor, tuple[int, ...], int]|None=None) -> LLMRunner:
  ple_hd = int(ple_entry[1][1]) if ple_entry is not None else 0
  c, dev = Qwen4ExpConfig.from_kv(kv, weights, max_context, ple_head_dim=ple_hd), weights["token_embd.weight"].device
  nd = len(dev) if isinstance(dev, tuple) else 1
  f16_suffixes = ("ffn_gate_inp.weight", "ple_key.weight", "ple_value.weight", "indexer.q_proj.weight", "indexer.k_proj.weight",
                  "ssm_alpha.weight", "ssm_beta.weight", "hc_attn_inject.weight", "hc_ffn_inject.weight")
  for k in list(weights):
    if k.startswith("blk.") and int(k.split(".")[1]) >= c.n_blk: weights.pop(k)
    elif (v := weights[k]).ndim <= 1 or k.endswith(("ssm_conv1d.weight", "ple_conv1d.weight")):
      if v.dtype != dtypes.float32 or not v.uop.is_realized: weights[k] = v.float().contiguous()
    elif k.endswith(f16_suffixes) and find_packed(v, int(v.shape[-1])) is None:
      if k.endswith(("hc_attn_inject.weight", "hc_ffn_inject.weight")) and int(v.shape[0]) < 16:
        weights[k] = v.half().pad(((0, 16 - int(v.shape[0])), (0, 0))).contiguous()
      elif v.dtype != dtypes.half or not v.uop.is_realized: weights[k] = v.half().contiguous()
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  qd, vd = c.num_k_heads * c.head_k_dim, c.num_v_heads * c.head_v_dim
  conv_ch, C_hc, R_hc, D = 2 * qd + vd, c.hc_count, c.hc_low_rank, c.dim
  use_idx, kp_i, K_pools = c.max_context > c.indexer_top_k, c.indexer_kpool, c.indexer_top_k // c.indexer_kpool

  default_cs = (64, 256, 1024) if c.max_context >= 1024 else None
  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes if chunk_sizes is not None else default_cs)
  N_kg = round_up(c.max_context, kp_i)
  N_pools = N_kg // kp_i

  # Fuse compatible packed/f16 weights in-place layer-by-layer to save launches with zero extra permanent VRAM.
  def _free_dev():
    for d in (dev if isinstance(dev, tuple) else (dev,)):
      if d is not None: Device[d].allocator.free_cache()

  pad_packed: dict[str, tuple[int, Tensor, int, int, int|None]] = {}
  moe_packed: dict[str, tuple[int, Tensor, Tensor|None]] = {}
  dev_i = Tensor(list(range(nd)), dtype=dtypes.int32, device="CPU").shard(dev, 0).realize() if isinstance(dev, tuple) else None
  def _sh0(t:Tensor, g:int=1) -> Tensor:
    assert dev_i is not None
    return (t.reshape(g, nd, -1, *t.shape[1:]).permute(1, 0, 2, *range(3, t.ndim + 2))[dev_i]
            .reshape(t.shape).contiguous().realize())
  def _sh_in(raw:Tensor, outf:int, g:int=1) -> Tensor:
    assert dev_i is not None
    return raw.reshape(outf, g, nd, -1).permute(2, 0, 1, 3)[dev_i].flatten().contiguous().realize()
  def _pair_packed(k0:str, k1:str, *, allow_ax0:bool=False) -> tuple[int, Tensor, Tensor, Tensor, Tensor]|None:
    if (w0 := weights.get(k0)) is None or (w1 := weights.get(k1)) is None or w0.uop.axis != w1.uop.axis: return None
    if w0.uop.axis not in ((None, 0) if allow_ax0 else (None,)): return None
    if (f0 := find_packed(w0, D)) is not None and (f1 := find_packed(w1, D)) is not None and f0[0] == f1[0]: return f0[0], f0[1], f1[1], w0, w1
    return None

  gdn_sharded: set[int] = set()
  shexp_sharded: set[int] = set()
  for i in range(c.n_blk):
    p = f"blk.{i}."
    for suf in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
      if (w := weights.get(k := p + suf)) is not None and (fp := find_packed(w, int(w.shape[-1]))) is not None:
        outf, inf = int(w.shape[0]), int(w.shape[1])
        if (outf_p := round_up(outf, 32)) != outf:
          qt, raw = fp
          pad_packed[k] = (qt, raw.pad(((0, (outf_p - outf) * (int(raw.numel()) // outf)),)).contiguous().realize(), inf, outf_p, w.uop.axis)
          weights.pop(k)
    if (sh := _pair_packed(kg := p + "ffn_gate_shexp.weight", ku := p + "ffn_up_shexp.weight")) is not None:
      qt, r0, r1, w0, w1 = sh
      wd_sh = weights.get(kd_sh := p + "ffn_down_shexp.weight")
      fpd_sh = find_packed(wd_sh, c.shared_expert_dim) if wd_sh is not None and wd_sh.uop.axis is None else None
      w_de = weights.get(p + "ffn_down_exps.weight")
      if (nd > 1 and dev_i is not None and fpd_sh is not None
          and w_de is not None and w_de.uop.axis == 0 and find_packed(w_de, int(w_de.shape[-1])) is not None
          and c.shared_expert_dim % nd == 0 and (c.shared_expert_dim // nd) % 16 == 0
          and (c.shared_expert_dim // nd) % _GGML_QUANT[fpd_sh[0]][0] == 0):
        raw_gu_sh = r0.reshape(nd, -1)[dev_i].cat(r1.reshape(nd, -1)[dev_i], dim=1).flatten().contiguous().realize()
        pad_packed[p + "ffn_gu_shexp.weight"] = (qt, raw_gu_sh, D, int(w0.shape[0]) + int(w1.shape[0]), 0)
        pad_packed[kd_sh] = (fpd_sh[0], _sh_in(fpd_sh[1], D), c.shared_expert_dim, D, 1)
        for kk in (kg, ku, kd_sh): weights.pop(kk)
        shexp_sharded.add(i)
      else:
        pad_packed[p + "ffn_gu_shexp.weight"] = (qt, r0.cat(r1, dim=0).contiguous().realize(), D, int(w0.shape[0]) + int(w1.shape[0]), None)
        for kk in (kg, ku): weights.pop(kk)
    if not c.ssm_layers[i]:
      wq, wk, wv = weights[p + "attn_q.weight"], weights[p + "attn_k.weight"], weights[p + "attn_v.weight"]
      if wq.uop.axis == wk.uop.axis == wv.uop.axis and wq.uop.axis in (None, 0):
        fpq, fpk, fpv = find_packed(wq, D), find_packed(wk, D), find_packed(wv, D)
        if fpq is not None and fpk is not None and fpv is not None and fpq[0] == fpk[0] == fpv[0]:
          ax = wq.uop.axis
          raw_qkv = (fpq[1].reshape(nd, -1).cat(fpk[1].reshape(nd, -1), fpv[1].reshape(nd, -1), dim=1).flatten()
                     if ax == 0 else fpq[1].cat(fpk[1], fpv[1], dim=0)).contiguous().realize()
          pad_packed[p + "attn_qkv.weight"] = (fpq[0], raw_qkv, D, int(wq.shape[0]) + int(wk.shape[0]) + int(wv.shape[0]), ax)
          for kk in (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"): weights.pop(kk)
      if nd > 1 and (wo := weights.get(ko := p + "attn_output.weight")) is not None and wo.uop.axis == 1:
        if (fpo := find_packed(wo, int(wo.shape[-1]))) is not None:
          pad_packed[ko] = (fpo[0], fpo[1], int(wo.shape[1]), int(wo.shape[0]), 1)
          weights.pop(ko)
      if use_idx:
        iq_w, ik_w = weights[p + "indexer.q_proj.weight"], weights[p + "indexer.k_proj.weight"]
        if iq_w.dtype == dtypes.half and ik_w.dtype == dtypes.half and iq_w.uop.axis is None and ik_w.uop.axis is None:
          weights[p + "indexer.qk_proj.weight"] = iq_w.cat(ik_w, dim=0).contiguous().realize()
          for kk in (p + "indexer.q_proj.weight", p + "indexer.k_proj.weight"): weights.pop(kk)
    else:
      if (wba := weights.get(p + "ssm_beta_alpha.weight")) is not None and wba.uop.axis is None:
        wb, wa = wba.half().chunk(2, dim=0)
        weights[p + "ssm_beta.weight"], weights[p + "ssm_alpha.weight"] = wb.contiguous().realize(), wa.contiguous().realize()
        weights.pop(p + "ssm_beta_alpha.weight")
      qg = _pair_packed(kq := p + "attn_qkv.weight", kg_a := p + "attn_gate.weight")
      w_qkvg = weights.get(kqg := p + "attn_qkv_gate.weight")
      fp_qkvg = find_packed(w_qkvg, D) if w_qkvg is not None and w_qkvg.uop.axis is None else None
      w_so = weights.get(kso := p + "ssm_out.weight")
      fp_so = find_packed(w_so, vd) if w_so is not None and w_so.uop.axis is None else None
      g_kv = c.num_v_heads // c.num_k_heads if c.num_k_heads and c.num_v_heads % c.num_k_heads == 0 else 0
      can_sh_gdn = (nd > 1 and dev_i is not None and g_kv > 0 and c.num_k_heads % nd == 0
                    and (vd // nd) % 32 == 0 and fp_so is not None and ((c.num_k_heads // nd) * c.head_v_dim) % _GGML_QUANT[fp_so[0]][0] == 0
                    and (qg is not None or fp_qkvg is not None) and p + "ssm_alpha.weight" in weights)
      if can_sh_gdn:
        assert dev_i is not None and fp_so is not None
        if qg is not None:
          qt, r0, r1, _, _ = qg
          r0_2 = r0.reshape(conv_ch, -1)
          rq, rk, rv, rg = r0_2[:qd], r0_2[qd:2*qd], r0_2[2*qd:], r1
          for kk in (kq, kg_a): weights.pop(kk)
        else:
          assert fp_qkvg is not None
          qt, r_all = fp_qkvg
          ra2 = r_all.reshape(conv_ch + vd, -1)
          rq, rk, rv, rg = ra2[:qd], ra2[qd:2*qd], ra2[2*qd:conv_ch], ra2[conv_ch:]
          weights.pop(kqg)
        raw_qkvg = (rq.reshape(nd, -1)[dev_i].cat(rk.reshape(nd, -1)[dev_i],
                    rv.reshape(g_kv, nd, -1).permute(1, 0, 2)[dev_i].reshape(nd, -1),
                    rg.reshape(g_kv, nd, -1).permute(1, 0, 2)[dev_i].reshape(nd, -1), dim=1).flatten().contiguous().realize())
        pad_packed[kqg] = (qt, raw_qkvg, D, conv_ch + vd, 0)
        pad_packed[kso] = (fp_so[0], _sh_in(fp_so[1], D, g_kv), vd, D, 1)
        weights.pop(kso)
        cw = weights[p + "ssm_conv1d.weight"].reshape(conv_ch, c.conv_kernel)
        weights[p + "ssm_conv1d.weight"] = (cw[:qd].reshape(nd, qd // nd, c.conv_kernel)[dev_i]
                                            .cat(cw[qd:2*qd].reshape(nd, qd // nd, c.conv_kernel)[dev_i],
                                                 cw[2*qd:].reshape(g_kv, nd, vd // (g_kv * nd), c.conv_kernel).permute(1, 0, 2, 3)[dev_i]
                                                 .reshape(nd, vd // nd, c.conv_kernel), dim=1)
                                            .reshape(conv_ch, c.conv_kernel).contiguous().realize())
        for sk in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a"): weights[p + sk] = _sh0(weights[p + sk], g_kv)
        gdn_sharded.add(i)
        _free_dev()
      elif qg is not None:
        qt, r0, r1, w0, w1 = qg
        pad_packed[kqg] = (qt, r0.cat(r1, dim=0).contiguous().realize(), D, int(w0.shape[0]) + int(w1.shape[0]), None)
        for kk in (kq, kg_a): weights.pop(kk)
    if (me := _pair_packed(kge := p + "ffn_gate_exps.weight", kue := p + "ffn_up_exps.weight", allow_ax0=True)) is not None:
      qt, r0, r1, w0, _ = me
      E_n, h_e, ax_e = int(w0.shape[0]), int(w0.shape[1]), w0.uop.axis
      raw_gu = r0.reshape(E_n, -1).cat(r1.reshape(E_n, -1), dim=1).flatten().contiguous().realize()
      w_gu = Tensor.zeros(E_n, h_e * 2, D, dtype=dtypes.half, device=None if ax_e == 0 else dev)
      if ax_e == 0 and isinstance(dev, tuple): w_gu = w_gu.shard(dev, 0)
      moe_packed[p + "ffn_gu_exps.weight"] = (qt, raw_gu, w_gu)
      for kk in (kge, kue): weights.pop(kk)
      _free_dev()
    else:
      for k_e in (kge, kue):
        if (fp := find_packed(weights[k_e], int(weights[k_e].shape[-1]))) is not None: moe_packed[k_e] = (fp[0], fp[1], None)
    if (fp := find_packed(weights[kd := p + "ffn_down_exps.weight"], int(weights[kd].shape[-1]))) is not None: moe_packed[kd] = (fp[0], fp[1], None)
  _free_dev()
  _base_lin = make_lin(weights)

  def _lin(key:str, x:Tensor) -> Tensor:
    if (pp := pad_packed.get(key)) is not None:
      if (o := ops.linear_quant(pp[1], x, pp[0], in_features=pp[2], out_features=pp[3], shard_axis=pp[4])) is not None: return o
    return _base_lin(key, x)

  def _lin_local(key:str, x:Tensor) -> Tensor|None:
    if (pp := pad_packed.get(key)) is not None and pp[4] == 1:
      return mops.linear_quant_local(pp[1], x, pp[0], in_features=pp[2], out_features=pp[3])
    return None

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    if (mp := moe_packed.get(key)) is not None:
      if (o := ops.expert_moe(mp[1], mp[2] if mp[2] is not None else weights[key], sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ weights[key][sel].transpose(-1, -2)).squeeze(-2)

  def _z_sh(sh:tuple[int, ...], axis:int, dt=dtypes.float32) -> Tensor:
    assert isinstance(dev, tuple)
    return (Tensor.zeros(nd, dtype=dt, device="CPU").shard(dev, 0).reshape(*(nd if j == axis else 1 for j in range(len(sh) + 1)))
            .expand(*sh[:axis], nd, sh[axis] // nd, *sh[axis + 1:]).reshape(*sh).contiguous())
  kvs = {i: (_z_sh((2, 1, n_kv, max_phys, c.head_dim), 2, dtypes.half) if isinstance(dev, tuple)
             else Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=dev))
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  conv_states = {i: (_z_sh((1, c.conv_kernel - 1, conv_ch), 2) if i in gdn_sharded and isinstance(dev, tuple)
                     else Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev)) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: (_z_sh((1, c.num_v_heads, c.head_v_dim, c.head_k_dim), 1) if i in gdn_sharded and isinstance(dev, tuple)
                    else Tensor.zeros(1, c.num_v_heads, c.head_v_dim, c.head_k_dim, device=dev)) for i in range(c.n_blk) if c.ssm_layers[i]}
  kgs = {i: Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=dev) for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
  kps = {i: Tensor.zeros(1, N_pools, c.indexer_head_dim, device=dev) for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
  ple_table = GGUFPackedTable(ple_entry) if ple_entry is not None else None
  ple_dil = len(c.ple_multipliers) // len(c.ple_layers) if c.ple_layers else 1
  ple_hist = (c.ple_conv_kernel - 1) * ple_dil if c.ple_conv_kernel else 0
  ple_states = {i: Tensor.zeros(1, ple_hist, C_hc * D, device=dev) for i in c.ple_layers} if ple_table is not None and ple_hist else {}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  small_sufs = ("ssm_conv1d.weight", "ple_conv1d.weight", *f16_suffixes, "indexer.qk_proj.weight")
  small_ws = [v for k, v in weights.items() if v.ndim <= 1 or (k.endswith(small_sufs) and find_packed(v, int(v.shape[-1])) is None)]
  ones_k1 = Tensor.ones(1, max(cs_list, default=1), 1, device=dev)
  Tensor.realize(*kvs.values(), *conv_states.values(), *rec_states.values(),
                 *kgs.values(), *kps.values(), *ple_states.values(), frq_t, ones_k1, *small_ws)

  q8_up: dict[str, Tensor] = {}
  for k in (*(f"blk.{i}.hc_{s}_up.weight" for i in range(c.n_blk) for s in ("attn", "ffn")), "output_hc_up.weight"):
    if (w := weights.get(k)) is not None and w.uop.axis is None and (fp := find_packed(w, R_hc)) is not None and fp[0] == 8: q8_up[k] = fp[1]

  def _ar(t:Tensor, tp:int) -> Tensor: return t.half().sum(0).float() if tp > 1 else t.sum(0)

  def _hc_mix(xn:Tensor, pfx:str, T:int|UOp, T_pad:int, *, has_inject:bool=True) -> tuple[Tensor, Tensor, int]:
    di_k, up_k = pfx + "_down_inject.weight", pfx + "_up.weight"
    if has_inject and (di_k in pad_packed or di_k in weights):
      di = inj = _lin(di_k, xn)
      inj_off = R_hc
    else:
      di = _lin(pfx + "_down.weight", xn)
      if has_inject:
        w_inj = weights[pfx + "_inject.weight"]
        if T_pad == 1 and int(w_inj.shape[0]) > C_hc:
          inj = o if (o := ops.linear_dense(w_inj[:C_hc], xn)) is not None else xn.float() @ w_inj[:C_hc].float().T
        else: inj = _lin(pfx + "_inject.weight", xn)
        inj_off = 0
      else: inj, inj_off = di, 0
    if T_pad == 1 and (pu := q8_up.get(up_k)) is not None:
      if (h := mops.hc_up_mix_q8(pu, di, xn, C=C_hc, D=D, R=R_hc)) is not None: return h, inj, inj_off
    if (ds := mops.hc_down_silu(di, T, R=R_hc, C=C_hc, out_f16=(T_pad > 1))) is None: ds = (di[:, :, :R_hc] / C_hc).silu()
    up = _lin(up_k, ds)
    if (h := mops.hc_up_mix(up, xn, T, C=C_hc, D=D, out_f16=(T_pad > 1))) is None:
      h = (up.sigmoid() * xn.float()).reshape(1, T_pad, C_hc, D).mean(2).cast(dtypes.half if T_pad > 1 else dtypes.float32)
    return h, inj, inj_off

  def _hc_step(x:Tensor, sub:Tensor, di:Tensor, w:Tensor, T:int|UOp, T_pad:int, *,
               mode:int, inj_off:int=R_hc, last_only:bool=False) -> tuple[Tensor, Tensor]:
    if (rn := mops.hc_res_norm(x, sub, di, w, c.norm_eps, T, C=C_hc, D=D, R=inj_off,
                               mode=mode, out_f16=(T_pad > 1), last_only=last_only)) is not None:
      return rn
    if mode == 2: x = x.unsqueeze(2).expand(1, T_pad, C_hc, D).contiguous()
    elif mode == 1: x = x + sub.unsqueeze(2) * (di[:, :, inj_off:inj_off + C_hc] / C_hc).sigmoid().unsqueeze(-1) * 2
    xr = x[:, T - 1:T] if last_only and isinstance(T, UOp) else x[:, -1:] if last_only else x
    xn = (rmsnorm(xr, None, c.norm_eps) * w.float().reshape(C_hc, D)).flatten(2)
    return x, xn.half().contiguous() if T_pad > 1 and not last_only else xn

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], tokens.max_shape[1]
    symbolic, initial = isinstance(T, UOp), Tensor(start_pos).eq(0)
    tok_p = tokens.pad_to((1, T_pad)) if symbolic else tokens
    x0 = embed(weights["token_embd.weight"], tok_p.to(dev)).float()
    z_sub, z_di = x0, x0
    x, xn = _hc_step(x0, z_sub, z_di, weights["blk.0.hc_attn_norm.weight"], T, T_pad, mode=2)
    for i in range(c.n_blk):
      p = f"blk.{i}."
      if ple_table is not None and i in c.ple_layers:
        emb = ple_table.read(start_pos, T_pad, dev).reshape(1, T_pad, -1)
        emb_in = emb.half().contiguous() if T_pad > 1 else emb.float()
        pk, pv = _lin(p+"ple_key.weight", emb_in).float().reshape(1, T_pad, C_hc, D), _lin(p+"ple_value.weight", emb_in).float()
        pk_n = (rmsnorm(pk, None, c.norm_eps) * weights[p+"ple_norm_key.weight"].reshape(C_hc, D)).contiguous()
        x_n = (rmsnorm(x, None, c.norm_eps) * weights[p+"ple_norm_query.weight"].reshape(C_hc, D)).contiguous()
        s = (pk_n * x_n).sum(-1, keepdim=True) * (D ** -0.5)
        gated = pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
        nc = (rmsnorm(gated, None, c.norm_eps) * weights[p+"ple_norm_conv.weight"].reshape(C_hc, D)).flatten(2)
        ps_t = ple_states[i]
        win = initial.where(0, ps_t).cat(nc, dim=1).contiguous()
        p_store = ps_t.uop.store(win[:, T:T + ple_hist].uop)
        cw = weights[p+"ple_conv1d.weight"]
        pconv = functools.reduce(lambda a, b: a + b, (win[:, j * ple_dil:j * ple_dil + T_pad] * cw[..., j] for j in range(c.ple_conv_kernel))).silu()
        x = Tensor((x + gated + pconv.reshape(1, T_pad, C_hc, D)).contiguous().uop.after(p_store))
        _, xn = _hc_step(x, z_sub, z_di, weights[p+"hc_attn_norm.weight"], T, T_pad, mode=0)

      h, di_a, io_a = _hc_mix(xn, p+"hc_attn", T, T_pad)
      if c.ssm_layers[i]:
        is_sh_gdn = i in gdn_sharded
        loc_conv_ch = conv_ch // nd if is_sh_gdn else conv_ch
        if p + "attn_qkv_gate.weight" in pad_packed or p + "attn_qkv_gate.weight" in weights:
          qkvg = og_in = _lin(p+"attn_qkv_gate.weight", h)
          og_off = loc_conv_ch
        else:
          qkvg, og_in, og_off = _lin(p+"attn_qkv.weight", h), _lin(p+"attn_gate.weight", h), 0
        if p + "ssm_alpha.weight" in weights and (bap := mops.gdn_ab(h, weights[p+"ssm_alpha.weight"], weights[p+"ssm_beta.weight"],
                                                                     weights[p+"ssm_dt.bias"], weights[p+"ssm_a"], T)) is not None:
          beta, alpha = bap
        else:
          if p + "ssm_beta_alpha.weight" in weights: br, ar = _lin(p+"ssm_beta_alpha.weight", h).chunk(2, dim=-1)
          else: br, ar = _lin(p+"ssm_beta.weight", h), _lin(p+"ssm_alpha.weight", h)
          beta = br.sigmoid().reshape(1, T_pad, c.num_v_heads).transpose(1, 2).float()
          alpha = ((ar.float() + weights[p+"ssm_dt.bias"]).softplus() * weights[p+"ssm_a"]).reshape(1, T_pad, c.num_v_heads, 1).transpose(1, 2).exp()
        cs_t = conv_states[i]
        cqk = mops.gdn_conv_qknorm(cs_t, qkvg, weights[p+"ssm_conv1d.weight"], start_pos, T,
                                   n_k_heads=c.num_k_heads, n_v_heads=c.num_v_heads, head_dim=c.head_k_dim)
        if cqk is not None: q, k, v, rec_in = *cqk, rec_states[i]
        else:
          win = initial.where(0, cs_t).cat(qkvg[:, :, :conv_ch].cast(cs_t.dtype), dim=1).contiguous()
          c_store = cs_t.uop.store(win[:, T:T + c.conv_kernel - 1].uop)
          cw = weights[p+"ssm_conv1d.weight"].flatten(1)
          conv = functools.reduce(lambda a, b: a + b, (win[:, j:j + T_pad] * cw[:, j] for j in range(c.conv_kernel))).silu()
          qk, v = conv[:, :, :2 * qd], conv[:, :, 2 * qd:]
          qk = qk.reshape(1, T_pad, 2, c.num_k_heads, c.head_k_dim).rmsnorm(eps=1e-6 / c.head_k_dim) / c.head_k_dim**0.5
          q, k = (qk[:, :, 0] * c.head_k_dim**-0.5).transpose(1, 2), qk[:, :, 1].transpose(1, 2)
          v, rec_in = v.reshape(1, T_pad, c.num_v_heads, c.head_v_dim).transpose(1, 2), Tensor(rec_states[i].uop.after(c_store))
        core = unwrap(mops.gated_delta(q, k, v, beta, alpha, rec_in, start_pos, T))
        z = mops.gdn_norm_gate(core, og_in, weights[p+"ssm_norm.weight"], c.norm_eps, T, out_f16=(T_pad > 1), silu_gate=False, gate_off=og_off)
        if z is None:
          og = og_in[:, :, og_off:].reshape(1, T_pad, c.num_v_heads, c.head_v_dim)
          z = (rmsnorm(core.transpose(1, 2), weights[p+"ssm_norm.weight"], c.norm_eps) * og.sigmoid()).cast(
            dtypes.half if T_pad > 1 else dtypes.float32).reshape(1, T_pad, -1).contiguous()
        sub = _ar(sub_loc, T_pad) if (sub_loc := _lin_local(p+"ssm_out.weight", z)) is not None else _lin(p+"ssm_out.weight", z)
      else:
        q_f16: Tensor|None = None
        if p + "attn_qkv.weight" in pad_packed:
          qkv = _lin(p + "attn_qkv.weight", h)
          q_nd = nd if qkv.uop.axis is not None else 1
          qkv_g = qkv.reshape(1, T_pad, q_nd, -1)
          q_lw, kv_lw = 2 * (c.n_heads // q_nd) * c.head_dim, (n_kv // q_nd) * c.head_dim
          gate = qkv_g[:, :, :, :q_lw].reshape(1, T_pad, c.n_heads, 2, c.head_dim)[:, :, :, 1, :].reshape(1, T_pad, c.n_heads * c.head_dim)
          if (qk_kv := mops.qkv_norm_rope_kv(qkv, kvs[i], weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"], frq_t, start_pos, T,
                                             H=c.n_heads, H_kv=n_kv, D_h=c.head_dim, rope_dim=c.rope_dim, eps=c.norm_eps)) is not None:
            q_f16, assigned_kv_21 = qk_kv
            assigned_kv = assigned_kv_21.transpose(0, 1)
          else:
            q = qkv_g[:, :, :, :q_lw].reshape(1, T_pad, c.n_heads, 2, c.head_dim)[:, :, :, 0, :].transpose(1, 2)
            k = qkv_g[:, :, :, q_lw:q_lw + kv_lw].reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
            v = qkv_g[:, :, :, q_lw + kv_lw:].reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
        else:
          qg = _lin(p+"attn_q.weight", h).reshape(1, T_pad, c.n_heads, 2, c.head_dim)
          k = _lin(p+"attn_k.weight", h).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
          v = _lin(p+"attn_v.weight", h).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
          q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(1, T_pad, c.n_heads * c.head_dim)
        if q_f16 is None:
          q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
          frq = frq_t[start_pos:start_pos + T_pad]
          q, k = apply_rope(q, frq, interleaved=False), apply_rope(k, frq, interleaved=False)
          ks, vs = (k[:, :, :T], v[:, :, :T]) if symbolic else (k, v)
          assigned_kv = kv_update(kvs[i].transpose(0, 1), Tensor.stack(ks, vs, dim=1), start_pos)
          assigned_kv_21, q_f16 = assigned_kv.transpose(0, 1), q.half()
        if use_idx:
          if p + "indexer.qk_proj.weight" in weights: iq_in, ik_in = _lin(p+"indexer.qk_proj.weight", h), None
          else: iq_in, ik_in = _lin(p+"indexer.q_proj.weight", h), _lin(p+"indexer.k_proj.weight", h)
          attn_raw = unwrap(mops.qsa_attn(q_f16, assigned_kv_21, iq_in, ik_in, kgs[i], kps[i],
                                          weights[p+"indexer.q_norm.weight"], weights[p+"indexer.k_norm.weight"], frq_t, start_pos, T,
                                          H_i=c.indexer_n_heads, D_i=c.indexer_head_dim, kpool=kp_i, K_pools=K_pools,
                                          rope_dim=c.rope_dim, eps=c.norm_eps))
          attn = attn_raw.transpose(1, 2).reshape(1, T_pad, -1)
        else:
          attn = unwrap(ops.flash_attn(q_f16[:, :, :T] if symbolic else q_f16, assigned_kv, (start_pos,), sw=0, causal=True, ring=0))
          attn = attn.transpose(1, 2).reshape(1, T, -1)
          if symbolic: attn = attn.pad_to((1, T_pad, c.n_heads * c.head_dim))
        ao_in = (attn * gate.sigmoid()).cast(dtypes.half if T_pad > 1 else dtypes.float32)
        sub = _ar(sub_loc, T_pad) if (sub_loc := _lin_local(p+"attn_output.weight", ao_in)) is not None else _lin(p+"attn_output.weight", ao_in)

      x, xn = _hc_step(x, sub, di_a, weights[p+"hc_ffn_norm.weight"], T, T_pad, mode=1, inj_off=io_a)
      h, di_f, io_f = _hc_mix(xn, p+"hc_ffn", T, T_pad)
      r_logits = _lin(p+"ffn_gate_inp.weight", h)
      if (tk := mops.moe_topk_softmax(r_logits, T, K=c.num_experts_per_tok)) is not None: sel, probs = tk
      else:
        _, sel = r_logits.float().topk(c.num_experts_per_tok)
        probs = r_logits.float().gather(-1, sel).softmax(-1)
      he = h.unsqueeze(2)
      if p + "ffn_gu_exps.weight" in moe_packed:
        gu_e = _moe(p + "ffn_gu_exps.weight", sel, he)
        x_mid = gu_e[..., :c.hidden_dim].silu() * gu_e[..., c.hidden_dim:]
      else: x_mid = _moe(p+"ffn_gate_exps.weight", sel, he).silu() * _moe(p+"ffn_up_exps.weight", sel, he)
      x_down = _moe(p+"ffn_down_exps.weight", sel, x_mid)
      wn_next, lo_next = (weights[f"blk.{i + 1}.hc_attn_norm.weight"], False) if i + 1 < c.n_blk else (weights["output_hc_norm.weight"], True)
      if i in shexp_sharded and x_down.ndim == 5:
        gu_s = _lin(p + "ffn_gu_shexp.weight", h).reshape(1, T_pad, nd, 2, c.shared_expert_dim // nd)
        sh_dt = dtypes.half if T_pad > 1 else dtypes.float32
        sh_in = (gu_s[:, :, :, 0, :].silu() * gu_s[:, :, :, 1, :]).reshape(1, T_pad, c.shared_expert_dim).cast(sh_dt)
        shexp_loc = unwrap(_lin_local(p + "ffn_down_shexp.weight", sh_in))
        if T_pad > 1 and (ff_loc := mops.moe_ep_combine(x_down, sel, probs, shexp_loc, h, weights[p+"ffn_gate_inp_shexp.weight"], T,
                                                        local_experts=c.num_experts // nd)) is not None:
          ff = ff_loc.sum(0).float()
        else:
          sg = (h.float() * weights[p+"ffn_gate_inp_shexp.weight"]).sum(-1, keepdim=True).sigmoid()
          ff = _ar((x_down * probs.unsqueeze(-1)).sum(-2) + shexp_loc * sg, T_pad)
        x, xn = _hc_step(x, ff, di_f, wn_next, T, T_pad, mode=1, inj_off=io_f, last_only=lo_next)
      else:
        if x_down.ndim == 5: x_down, probs_r = _ar((x_down * probs.unsqueeze(-1)).sum(-2), T_pad).unsqueeze(2), ones_k1[:, :T_pad]
        else: probs_r = probs
        if p + "ffn_gu_shexp.weight" in pad_packed:
          gu_s = _lin(p + "ffn_gu_shexp.weight", h)
          sh_in = (gu_s[:, :, :c.shared_expert_dim].silu() * gu_s[:, :, c.shared_expert_dim:]).cast(dtypes.half if T_pad > 1 else dtypes.float32)
        else:
          sh_in = (_lin(p+"ffn_gate_shexp.weight", h).silu() * _lin(p+"ffn_up_shexp.weight", h)).cast(dtypes.half if T_pad > 1 else dtypes.float32)
        shexp = _lin(p+"ffn_down_shexp.weight", sh_in)
        if (rn := mops.hc_moe_res_norm(x, x_down, probs_r, shexp, h, weights[p+"ffn_gate_inp_shexp.weight"], di_f, wn_next,
                                       c.norm_eps, T, C=C_hc, D=D, R=io_f, out_f16=(T_pad > 1), last_only=lo_next)) is not None:
          x, xn = rn
        else:
          sg = (h.float() * weights[p+"ffn_gate_inp_shexp.weight"]).sum(-1, keepdim=True).sigmoid()
          ff = (x_down * probs_r.unsqueeze(-1)).sum(-2) + shexp * sg
          x, xn = _hc_step(x, ff, di_f, wn_next, T, T_pad, mode=1, inj_off=io_f, last_only=lo_next)

    h_out, _, _ = _hc_mix(xn, "output_hc", 1, 1, has_inject=False)
    lg = _lin("output.weight", h_out)[:, 0].to(tokens.device)
    return sample(lg, temperature, c.vocab_size)

  ple_slots = c.max_context + max(cs_list, default=1)
  pf_state: list[tuple[int, int, threading.Thread]|None] = [None]
  def _on_chunk(tokens:list[int], sp:int, n_toks:int, cs:int) -> None:
    if ple_table is None or not c.ple_layers: return
    if (pf := pf_state[0]) is not None:
      pf[2].join()
      pf_state[0] = None
    if pf is None or not (pf[0] <= sp and sp + n_toks <= pf[1]):
      ple_table.write(sp, ple_hash_ids(tokens, sp, n_toks, c, 0), ple_slots)
    if (nxt := sp + n_toks) < len(tokens):
      nxt_n = min(cs, len(tokens) - nxt)
      th = threading.Thread(target=lambda: ple_table.write(nxt, ple_hash_ids(tokens, nxt, nxt_n, c, 0), ple_slots), daemon=True)
      th.start()
      pf_state[0] = (nxt, nxt + nxt_n, th)

  jits = {cs: TinyJit(_step) for cs in (1, *cs_list)}
  return _PLERunner(jits, weights, c.max_context, _on_chunk) if ple_table is not None else LLMRunner(jits, weights, c.max_context, recurrent=True)
