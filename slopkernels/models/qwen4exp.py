from __future__ import annotations
import functools, threading
from typing import Callable
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.engine.jit import _TinyJit
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable, find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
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
  f16_suffixes = ("ffn_gate_inp.weight", "ple_key.weight", "ple_value.weight", "indexer.q_proj.weight", "indexer.k_proj.weight")
  for k in list(weights):
    if k.startswith("blk.") and int(k.split(".")[1]) >= c.n_blk: weights.pop(k)
    elif (v := weights[k]).uop.op is Ops.CAST and (v.ndim <= 1 or k.endswith(("ssm_conv1d.weight", "ple_conv1d.weight"))):
      weights[k] = v.float().contiguous()
    elif v.uop.op is Ops.CAST and k.endswith(f16_suffixes):
      weights[k] = v.half().contiguous()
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
  def _pair_packed(k0:str, k1:str) -> tuple[int, Tensor, Tensor, Tensor, Tensor]|None:
    if (w0 := weights.get(k0)) is None or (w1 := weights.get(k1)) is None or w0.uop.axis is not None or w1.uop.axis is not None: return None
    if (f0 := find_packed(w0, D)) is not None and (f1 := find_packed(w1, D)) is not None and f0[0] == f1[0]: return f0[0], f0[1], f1[1], w0, w1
    return None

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
      pad_packed[p + "ffn_gu_shexp.weight"] = (qt, r0.cat(r1, dim=0).contiguous().realize(), D, int(w0.shape[0]) + int(w1.shape[0]), None)
      for kk in (kg, ku): weights.pop(kk)
    if not c.ssm_layers[i]:
      wq, wk, wv = weights[p + "attn_q.weight"], weights[p + "attn_k.weight"], weights[p + "attn_v.weight"]
      if wq.uop.axis is None and wk.uop.axis is None and wv.uop.axis is None:
        fpq, fpk, fpv = find_packed(wq, D), find_packed(wk, D), find_packed(wv, D)
        if fpq is not None and fpk is not None and fpv is not None and fpq[0] == fpk[0] == fpv[0]:
          pad_packed[p + "attn_qkv.weight"] = (fpq[0], fpq[1].cat(fpk[1], fpv[1], dim=0).contiguous().realize(), D,
                                               int(wq.shape[0]) + int(wk.shape[0]) + int(wv.shape[0]), None)
          for kk in (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"): weights.pop(kk)
      if use_idx:
        iq_w, ik_w = weights[p + "indexer.q_proj.weight"], weights[p + "indexer.k_proj.weight"]
        if iq_w.dtype == dtypes.half and ik_w.dtype == dtypes.half and iq_w.uop.axis is None and ik_w.uop.axis is None:
          weights[p + "indexer.qk_proj.weight"] = iq_w.cat(ik_w, dim=0).contiguous().realize()
          for kk in (p + "indexer.q_proj.weight", p + "indexer.k_proj.weight"): weights.pop(kk)
    if c.ssm_layers[i] and (wba := weights.get(p + "ssm_beta_alpha.weight")) is not None and wba.uop.axis is None:
      wb, wa = wba.half().chunk(2, dim=0)
      weights[p + "ssm_beta.weight"], weights[p + "ssm_alpha.weight"] = wb.contiguous().realize(), wa.contiguous().realize()
      weights.pop(p + "ssm_beta_alpha.weight")
    if (me := _pair_packed(kge := p + "ffn_gate_exps.weight", kue := p + "ffn_up_exps.weight")) is not None:
      qt, r0, r1, w0, _ = me
      E_n, h_e = int(w0.shape[0]), int(w0.shape[1])
      raw_gu = r0.reshape(E_n, -1).cat(r1.reshape(E_n, -1), dim=1).flatten().contiguous().realize()
      moe_packed[p + "ffn_gu_exps.weight"] = (qt, raw_gu, Tensor.zeros(E_n, h_e * 2, D, dtype=dtypes.half, device=dev))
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

  def _moe(key:str, sel:Tensor, x:Tensor) -> Tensor:
    if (mp := moe_packed.get(key)) is not None:
      if (o := ops.expert_moe(mp[1], mp[2] if mp[2] is not None else weights[key], sel, x, mp[0])) is not None: return o
    return (x.unsqueeze(-2) @ weights[key][sel].transpose(-1, -2)).squeeze(-2)

  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=None if isinstance(dev, tuple) else dev)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  if isinstance(dev, tuple): kvs = {i: kv.shard(dev, 2) for i, kv in kvs.items()}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.num_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  kgs = {i: Tensor.zeros(1, N_kg, c.indexer_head_dim, dtype=dtypes.half, device=dev) for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
  kps = {i: Tensor.zeros(1, N_pools, c.indexer_head_dim, device=dev) for i in range(c.n_blk) if not c.ssm_layers[i] and use_idx}
  ple_table = GGUFPackedTable(ple_entry) if ple_entry is not None else None
  ple_dil = len(c.ple_multipliers) // len(c.ple_layers) if c.ple_layers else 1
  ple_hist = (c.ple_conv_kernel - 1) * ple_dil if c.ple_conv_kernel else 0
  ple_states = {i: Tensor.zeros(1, ple_hist, C_hc * D, device=dev) for i in c.ple_layers} if ple_table is not None and ple_hist else {}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  small_sufs = ("ssm_conv1d.weight", "ple_conv1d.weight", *f16_suffixes, "indexer.qk_proj.weight")
  small_ws = [v for k, v in weights.items() if v.ndim <= 1 or k.endswith(small_sufs)]
  Tensor.realize(*kvs.values(), *conv_states.values(), *rec_states.values(), *kgs.values(), *kps.values(), *ple_states.values(), frq_t, *small_ws)

  q8_up: dict[str, Tensor] = {}
  for k in (*(f"blk.{i}.hc_{s}_up.weight" for i in range(c.n_blk) for s in ("attn", "ffn")), "output_hc_up.weight"):
    if (w := weights.get(k)) is not None and w.uop.axis is None and (fp := find_packed(w, R_hc)) is not None and fp[0] == 8: q8_up[k] = fp[1]

  def _hc_mix(xn:Tensor, di_k:str, up_k:str, T:int|UOp, T_pad:int) -> tuple[Tensor, Tensor]:
    di = _lin(di_k, xn)
    if T_pad == 1 and (pu := q8_up.get(up_k)) is not None:
      if (h := mops.hc_up_mix_q8(pu, di, xn, C=C_hc, D=D, R=R_hc)) is not None: return h, di
    if (ds := mops.hc_down_silu(di, T, R=R_hc, C=C_hc, out_f16=(T_pad > 1))) is None: ds = (di[:, :, :R_hc] / C_hc).silu()
    up = _lin(up_k, ds)
    if (h := mops.hc_up_mix(up, xn, T, C=C_hc, D=D, out_f16=(T_pad > 1))) is None:
      h = (up.sigmoid() * xn.float()).reshape(1, T_pad, C_hc, D).mean(2).cast(dtypes.half if T_pad > 1 else dtypes.float32)
    return h, di

  def _hc_step(x:Tensor, sub:Tensor, di:Tensor, w:Tensor, T:int|UOp, T_pad:int, *, mode:int, last_only:bool=False) -> tuple[Tensor, Tensor]:
    if (rn := mops.hc_res_norm(x, sub, di, w, c.norm_eps, T, C=C_hc, D=D, R=R_hc, mode=mode, out_f16=(T_pad > 1), last_only=last_only)) is not None:
      return rn
    if mode == 2: x = x.unsqueeze(2).expand(1, T_pad, C_hc, D).contiguous()
    elif mode == 1: x = x + sub.unsqueeze(2) * (di[:, :, R_hc:R_hc + C_hc] / C_hc).sigmoid().unsqueeze(-1) * 2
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

      h, di_a = _hc_mix(xn, p+"hc_attn_down_inject.weight", p+"hc_attn_up.weight", T, T_pad)
      if c.ssm_layers[i]:
        qkvg = _lin(p+"attn_qkv_gate.weight", h)
        if p + "ssm_alpha.weight" in weights and (bap := mops.gdn_ab(h, weights[p+"ssm_alpha.weight"], weights[p+"ssm_beta.weight"],
                                                                     weights[p+"ssm_dt.bias"], weights[p+"ssm_a"], T)) is not None:
          beta, alpha = bap
        else:
          ba = _lin(p+"ssm_beta_alpha.weight", h)
          br, ar = ba.chunk(2, dim=-1)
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
        core = unwrap(ops.gated_delta(q, k, v, beta, alpha, rec_in, start_pos, T))
        z = mops.gdn_norm_gate(core, qkvg, weights[p+"ssm_norm.weight"], c.norm_eps, T, out_f16=(T_pad > 1), silu_gate=False, gate_off=conv_ch)
        if z is None:
          og = qkvg[:, :, conv_ch:].reshape(1, T_pad, c.num_v_heads, c.head_v_dim)
          z = (rmsnorm(core.transpose(1, 2), weights[p+"ssm_norm.weight"], c.norm_eps) * og.sigmoid()).cast(
            dtypes.half if T_pad > 1 else dtypes.float32).reshape(1, T_pad, -1).contiguous()
        sub = _lin(p+"ssm_out.weight", z)
      else:
        q_w, kv_w = 2 * c.n_heads * c.head_dim, n_kv * c.head_dim
        q_f16: Tensor|None = None
        if p + "attn_qkv.weight" in pad_packed:
          qkv = _lin(p + "attn_qkv.weight", h)
          gate = qkv[:, :, :q_w].reshape(1, T_pad, c.n_heads, 2, c.head_dim)[:, :, :, 1, :].reshape(1, T_pad, c.n_heads * c.head_dim)
          if (qk_kv := mops.qkv_norm_rope_kv(qkv, kvs[i], weights[p+"attn_q_norm.weight"], weights[p+"attn_k_norm.weight"], frq_t, start_pos, T,
                                             H=c.n_heads, H_kv=n_kv, D_h=c.head_dim, rope_dim=c.rope_dim, eps=c.norm_eps)) is not None:
            q_f16, assigned_kv_21 = qk_kv
            assigned_kv = assigned_kv_21.transpose(0, 1)
          else:
            q = qkv[:, :, :q_w].reshape(1, T_pad, c.n_heads, 2, c.head_dim)[:, :, :, 0, :].transpose(1, 2)
            k = qkv[:, :, q_w:q_w + kv_w].reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
            v = qkv[:, :, q_w + kv_w:].reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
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
        sub = _lin(p+"attn_output.weight", (attn * gate.sigmoid()).cast(dtypes.half if T_pad > 1 else dtypes.float32))

      x, xn = _hc_step(x, sub, di_a, weights[p+"hc_ffn_norm.weight"], T, T_pad, mode=1)
      h, di_f = _hc_mix(xn, p+"hc_ffn_down_inject.weight", p+"hc_ffn_up.weight", T, T_pad)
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
      if p + "ffn_gu_shexp.weight" in pad_packed:
        gu_s = _lin(p + "ffn_gu_shexp.weight", h)
        sh_in = (gu_s[:, :, :c.shared_expert_dim].silu() * gu_s[:, :, c.shared_expert_dim:]).cast(dtypes.half if T_pad > 1 else dtypes.float32)
      else:
        sh_in = (_lin(p+"ffn_gate_shexp.weight", h).silu() * _lin(p+"ffn_up_shexp.weight", h)).cast(dtypes.half if T_pad > 1 else dtypes.float32)
      shexp = _lin(p+"ffn_down_shexp.weight", sh_in)
      wn_next, lo_next = (weights[f"blk.{i + 1}.hc_attn_norm.weight"], False) if i + 1 < c.n_blk else (weights["output_hc_norm.weight"], True)
      if (rn := mops.hc_moe_res_norm(x, x_down, probs, shexp, h, weights[p+"ffn_gate_inp_shexp.weight"], di_f, wn_next,
                                     c.norm_eps, T, C=C_hc, D=D, R=R_hc, out_f16=(T_pad > 1), last_only=lo_next)) is not None:
        if lo_next: _, xn = rn
        else: x, xn = rn
      else:
        sg = (h.float() * weights[p+"ffn_gate_inp_shexp.weight"]).sum(-1, keepdim=True).sigmoid()
        ff = (x_down * probs.unsqueeze(-1)).sum(-2) + shexp * sg
        if lo_next: _, xn = _hc_step(x, ff, di_f, wn_next, T, T_pad, mode=1, last_only=True)
        else: x, xn = _hc_step(x, ff, di_f, wn_next, T, T_pad, mode=1)

    h_out, _ = _hc_mix(xn, "output_hc_down.weight", "output_hc_up.weight", 1, 1)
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
