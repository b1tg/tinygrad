from __future__ import annotations
import functools, math
from typing import Callable
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.runner import LLMRunner, _sample, _verify_draft
from tinygrad.uop.ops import Ops
from slopkernels.models import kernels as K_shared
from slopkernels.models.helpers import embed, kv_update, make_lin, packed_weights, prefill_sizes, sample
from slopkernels.models.inkling2 import kernels as K
from slopkernels.specs.inkling2 import Inkling2Config
from slopkernels.specs.ops import apply_rope, finalize_logits, rmsnorm, rope_freqs

def _unview(t:Tensor) -> Tensor:
  u = t.uop
  while u.op is Ops.CAST and u.dtype == dtypes.float32 and u.src[0].dtype in (dtypes.half, dtypes.bfloat16): u = u.src[0]
  return Tensor(u).reshape(t.shape) if u.contiguous_view() is not None else t

def _clip_norm(x:Tensor, limit:float) -> Tensor:
  return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def _topk_idx(x:Tensor, k:int) -> Tensor:
  if (idx := ops.topk_indices(x, k)) is not None: return idx
  n = int(x.shape[-1])
  idx = Tensor.arange(n).to(x.device)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & (idx.reshape(1, 1, n, 1) < idx.reshape(1, 1, 1, n)))
  vals = idx.reshape(1, 1, n).cast(x.dtype).expand(x.shape)
  return x.const_like(0).scatter(-1, cmp.sum(-1).cast(dtypes.int32), vals)[:, :, n - k:].cast(dtypes.int32)

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, n_draft:int=3) -> LLMRunner:
  c, dev = Inkling2Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  if not isinstance(dev, str): raise NotImplementedError("tensor parallel is not supported for relative attention")
  tgt = ops.amd_target(dev)
  use_amd = tgt is not None and tgt[0] in (11, 12)
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}

  packed = packed_weights(weights)
  exp_packed = {k: fp for k, w in weights.items() if w.ndim == 3 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  small_ws = [k for k, w in weights.items() if k not in packed and k not in exp_packed and not w.uop.is_realized
              and w.nbytes() <= 2_000_000 and "_ctrl_" not in k and not k.endswith("_query.weight")]
  for k in small_ws: weights[k] = _unview(weights[k]).contiguous()
  _lin = make_lin(weights, packed)

  def _rmsnorm(x:Tensor, w:Tensor, eps:float) -> Tensor:
    if use_amd and isinstance(x.numel(), int) and int(x.shape[-1]) % 32 == 0:
      D, rows = int(x.shape[-1]), int(x.numel()) // int(x.shape[-1])
      xc, wc = x.reshape(rows, D).contiguous(), _unview(w).contiguous()
      kr = K.rmsnorm_f32(rows, D, eps, x_dt=xc.dtype, w_dt=wc.dtype)
      return ops.run_uop(kr, (UOp.alloc((rows, D), dtypes.float32, device=dev),), xc, wc)[0].reshape(x.shape)
    return rmsnorm(x, w, eps)

  def _rmsnorm_q8(x:Tensor, w:Tensor, eps:float) -> tuple[Tensor, tuple[Tensor, Tensor]|None]:
    if (use_amd and x.ndim == 3 and int(x.shape[0]) == 1 and isinstance(x.shape[1], int)
        and 2 <= x.shape[1] <= 16 and int(x.shape[2]) % 32 == 0):
      T_r, D = int(x.shape[1]), int(x.shape[2])
      xc, wc = x.reshape(T_r, D).contiguous(), _unview(w).contiguous()
      kr = K.rmsnorm_f32(T_r, D, eps, x_dt=xc.dtype, w_dt=wc.dtype, emit_q8=True)
      y, xq, xds = ops.run_uop(kr, (UOp.alloc((T_r, D), dtypes.float32, device=dev),
                                    UOp.alloc((T_r, D // 32, 8), dtypes.uint32, device=dev),
                                    UOp.alloc((T_r, D // 32, 3), dtypes.float32, device=dev)), xc, wc)
      return y.reshape(1, T_r, D), (xq, xds)
    return _rmsnorm(x, w, eps), None

  def _q8_multi(keys:tuple[str, ...], x:Tensor, q8:tuple[Tensor, Tensor]|None) -> tuple[Tensor, ...]:
    if (use_amd and q8 is not None and x.ndim == 3 and isinstance(x.shape[1], int) and 2 <= x.shape[1] <= 16
        and int(x.shape[0]) == 1 and int(x.shape[2]) % 32 == 0
        and all((p := packed.get(k)) is not None and p[0] == 8 and p[4] is None for k in keys)):
      ps = [packed[k] for k in keys]
      outs = tuple(p[3] for p in ps)
      rpw = 2 if (len(keys) <= 3 and all(o % 8 == 0 for o in outs)) else 1
      if all(o % (4 * rpw) == 0 for o in outs):
        kb = K.q8_multi_sdot4(int(x.shape[1]), int(x.shape[2]), outs, tuple(int(p[1].numel()) for p in ps), w_rows=4, rpw=rpw)
        return ops.run_uop(kb, tuple(UOp.alloc((1, int(x.shape[1]), o), dtypes.float32, device=dev) for o in outs),
                           q8[0], q8[1], *(p[1] for p in ps))
    return tuple(_lin(k, x) for k in keys)

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0
  conv_ring = (c.conv_kernel - 1) + max(32, max(cs_list, default=1))

  caches: list[Tensor] = []
  def _make_slot(i:int) -> tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor]:
    kv_c = Tensor.zeros(2, 1, c.n_kv_heads, ring if ring and c.swa_layers[i] else max_phys, c.head_dim, dtype=dtypes.half, device=dev)
    k_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    v_st = Tensor.zeros(1, conv_ring, c.n_kv_heads * c.head_dim, device=dev)
    ap_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    fp_st = Tensor.zeros(1, conv_ring, c.dim, device=dev)
    caches.extend((kv_c, k_st, v_st, ap_st, fp_st))
    return (i, kv_c, k_st, v_st, ap_st, fp_st)

  has_loop = c.loop_count > 1 and c.loop_end > c.loop_start
  prelude_slots = [_make_slot(i) for i in range(c.loop_start if has_loop else c.n_blk)]
  loop_passes = [[_make_slot(i) for i in range(c.loop_start, c.loop_end)] for _ in range(c.loop_count)] if has_loop else []
  epilogue_slots = [_make_slot(i) for i in range(c.loop_end, c.n_blk)] if has_loop else []

  has_dflash = "dflash.block_count" in kv and c.max_context > n_draft + 2
  d_freqs: Tensor|None = None
  dflash_cache_ctx: Callable[[list[Tensor], int|UOp], list[Tensor]]|None = None
  dflash_draft: Callable[[UOp, UOp, Tensor], tuple[Tensor, Tensor, Tensor|None]]|None = None
  if has_dflash:
    d_n_blk, d_block_size = kv["dflash.block_count"], kv["dflash.block_size"]
    assert 0 < n_draft < d_block_size
    d_h, d_kv, d_hd = kv["dflash.attention.head_count"], kv["dflash.attention.head_count_kv"], kv["dflash.attention.key_length"]
    d_eps, d_targets = kv["dflash.attention.layer_norm_rms_epsilon"], tuple(kv["dflash.target_layers"])
    d_sw = kv.get("dflash.attention.sliding_window", 0)
    d_pat = tuple(kv.get("dflash.attention.sliding_window_pattern", ()))
    d_swa = tuple(bool(x) for x in d_pat[:d_n_blk]) if d_pat else (bool(d_sw),) * d_n_blk
    d_ring_n = round_up(max(d_sw * 2, d_sw + max((*cs_list, n_draft + 1))), 64) if d_sw > 0 else max_phys
    d_ring = d_ring_n if any(d_swa) and d_ring_n < c.max_context else 0
    d_kvs = [Tensor.zeros(2, 1, d_kv, d_ring if d_ring and d_swa[j] else max_phys, d_hd, dtype=dtypes.half, device=dev) for j in range(d_n_blk)]
    m_len = min(round_up(max(32, max(cs_list, default=1), d_block_size) + 1, 64), c.max_context)
    m_ring = m_len if m_len < c.max_context else 0
    markov_ctx = Tensor.zeros(1, 1, 1, m_len, c.dim, dtype=dtypes.half, device=dev)
    d_rank = int(weights["dflash.markov_w1.weight"].shape[1])
    d_qk_norm = int(weights[qn].shape[0]) if (qn := "dflash.blk.0.attn_q_norm.weight") in weights else 0
    d_rope_dim = kv.get("dflash.rope.dimension_count", d_hd)
    d_freqs = rope_freqs(d_rope_dim, max(flen, c.max_context + n_draft), kv.get("dflash.rope.freq_base", 10000.0), dev) if d_rope_dim else None
    caches.extend((*d_kvs, markov_ctx))

    def _dflash_cache_ctx(hiddens:list[Tensor], sp:int|UOp) -> list[Tensor]:
      feats = Tensor.stack(*(s[:, :, -1] if s.ndim == 4 else s for s in (hiddens[idx] for idx in d_targets)), dim=-1)
      T = feats.shape[1]
      updates: list[Tensor] = []
      for j in range(d_n_blk):
        dp = f"dflash.blk.{j}."
        ctx, ctx_q8 = _rmsnorm_q8((feats * weights[dp + "ctx_mix.weight"].float()).sum(-1), weights[dp + "ctx_norm.weight"], d_eps)
        k_p, v_p = _q8_multi((dp + "attn_k_ctx.weight", dp + "attn_v_ctx.weight"), ctx, ctx_q8)
        k = _rmsnorm(k_p.reshape(1, T, d_kv, d_hd).transpose(1, 2), weights[dp + "attn_k_ctx_norm.weight"], d_eps)
        if d_freqs is not None: k = apply_rope(k, d_freqs[sp:sp + T])
        v = v_p.reshape(1, T, d_kv, d_hd).transpose(1, 2)
        updates.append(kv_update(d_kvs[j], Tensor.stack(k, v), sp, d_ring if d_swa[j] else 0))
      markov = _rmsnorm((feats * weights["dflash.markov_ctx_mix.weight"].float()).sum(-1), weights["dflash.markov_ctx_norm.weight"], d_eps)
      return updates + [kv_update(markov_ctx, markov.reshape(1, 1, 1, T, c.dim), sp, m_ring)]

    def _dflash_draft(anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> tuple[Tensor, Tensor, Tensor|None]:
      anchor, V, temp_raw = Tensor(anchor_id, dtype=dtypes.int32, device=dev).reshape(1), n_draft + 1, temperature.to(dev).float()
      t_div = (temp_raw > 0).where(temp_raw.maximum(1e-12), 1.0)
      x = _rmsnorm(embed(weights["token_embd.weight"], anchor).float(), weights["dflash.token_embd_norm.weight"], d_eps).cat(
        weights["dflash.mask_embd.weight"][:n_draft].float(), dim=0).unsqueeze(0)
      for j in range(d_n_blk):
        dp, is_dswa = f"dflash.blk.{j}.", d_swa[j]
        h, h_q8 = _rmsnorm_q8(x, weights[dp + "attn_norm.weight"], d_eps)
        q, k, v = _q8_multi((dp + "attn_q.weight", dp + "attn_k.weight", dp + "attn_v.weight"), h, h_q8)
        if d_qk_norm and d_qk_norm != d_hd:
          q, k = _rmsnorm(q, weights[dp + "attn_q_norm.weight"], d_eps), _rmsnorm(k, weights[dp + "attn_k_norm.weight"], d_eps)
        q = q.reshape(1, V, d_h, d_hd).transpose(1, 2)
        k, v = k.reshape(1, V, d_kv, d_hd).transpose(1, 2), v.reshape(1, V, d_kv, d_hd).transpose(1, 2)
        if d_qk_norm == d_hd:
          q, k = _rmsnorm(q, weights[dp + "attn_q_norm.weight"], d_eps), _rmsnorm(k, weights[dp + "attn_k_norm.weight"], d_eps)
        if d_freqs is not None: q, k = apply_rope(q, d_freqs[anchor_pos:anchor_pos + V]), apply_rope(k, d_freqs[anchor_pos:anchor_pos + V])
        d_ring_j, d_sw_j = (d_ring, d_sw) if is_dswa else (0, 0)
        ckv = kv_update(d_kvs[j], Tensor.stack(k, v), anchor_pos, d_ring_j).transpose(0, 1)
        attn = unwrap(ops.flash_attn(q, ckv, (anchor_pos,), sw=d_sw_j, causal=False, ring=d_ring_j)).transpose(1, 2).reshape(1, V, -1)
        x = x + _lin(dp + "attn_output.weight", attn).float()
        hf, hf_q8 = _rmsnorm_q8(x, weights[dp + "ffn_norm.weight"], d_eps)
        fg, fu = _q8_multi((dp + "ffn_gate.weight", dp + "ffn_up.weight"), hf, hf_q8)
        if use_amd and int(fg.shape[-1]) % 4 == 0:
          fgc, fuc = fg.contiguous(), fu.contiguous()
          ksg = K_shared.swiglu(int(fg.shape[-1]), V, gate_dt=fgc.dtype, up_dt=fuc.dtype, out_dt=dtypes.float32)
          act_d = ops.run_uop(ksg, (UOp.alloc((1, V, int(fg.shape[-1])), dtypes.float32, device=dev),), fgc, fuc, V)[0]
        else:
          act_d = fg.float().silu() * fu.float()
        x = x + _lin(dp + "ffn_down.weight", act_d).float()
      h, h_q8 = _rmsnorm_q8(x[:, 1:], weights["dflash.output_norm.weight"], d_eps)
      logits = _q8_multi(("output.weight",), h, h_q8)[0].float()
      mp = (anchor_pos - 1) % int(markov_ctx.shape[3])
      ctx = markov_ctx[0, 0, :, mp:mp + 1].float().squeeze(1)
      use_fused_m = (use_amd and d_rank % 32 == 0 and "dflash.markov_w2.weight" not in packed
                     and int(weights["dflash.markov_w2.weight"].shape[0]) == c.vocab_size)
      w_m2 = _unview(weights["dflash.markov_w2.weight"]).contiguous() if use_fused_m else weights["dflash.markov_w2.weight"]
      b_m2 = _unview(weights["dflash.markov_w2.bias"]).contiguous() if use_fused_m else weights["dflash.markov_w2.bias"]
      state, drafts, cols, lses = Tensor.zeros(1, d_rank, device=dev), [anchor], [], []
      for k_i in range(n_draft):
        inp = state.cat(embed(weights["dflash.markov_w1.weight"], drafts[-1]).float(), h[:, k_i], ctx, dim=-1)
        gate, cand, markov = _lin("dflash.joint_proj.weight", inp, bias=weights["dflash.joint_proj.bias"]).float().chunk(3, dim=-1)
        state = (cs := cand.tanh()) + gate.sigmoid() * (state - cs)
        if use_fused_m:
          mt = markov.tanh().contiguous()
          lg_k = logits[:, k_i].contiguous()
          seed, cnt = Tensor._next_counter(dev, 1)
          km = K.dflash_markov_head(int(logits.shape[-1]), c.vocab_size, d_rank, scale=c.logit_scale, softcap=c.logit_softcap,
                                    w_dt=w_m2.dtype, b_dt=b_m2.dtype, m_dt=mt.dtype, l_dt=lg_k.dtype)
          tok_k, col_k, lse_k = ops.run_uop(km, (UOp.alloc((1,), dtypes.int32, device=dev),
                                                 UOp.alloc((c.vocab_size,), dtypes.float32, device=dev),
                                                 UOp.alloc((1,), dtypes.float32, device=dev)),
                                            w_m2, b_m2, mt, lg_k, temp_raw.reshape(1), seed, cnt)
          drafts.append(tok_k)
          cols.append(col_k)
          lses.append(lse_k)
        else:
          bias = _lin("dflash.markov_w2.weight", markov.tanh(), bias=weights["dflash.markov_w2.bias"]).float().pad(
            (None, (0, int(logits.shape[-1]) - c.vocab_size)))
          col = (finalize_logits(logits[:, k_i] + bias, c.vocab_size, c.logit_scale, c.logit_softcap) / t_div).contiguous()
          cols.append(col.softmax(-1))
          drafts.append(_sample(col, temp_raw))
      if use_fused_m:
        return Tensor.stack(*drafts, dim=1).cast(dtypes.int32), Tensor.stack(*cols, dim=0), Tensor.cat(*lses, dim=0)
      return Tensor.stack(*drafts, dim=1).cast(dtypes.int32), Tensor.stack(*cols, dim=1), None

    dflash_cache_ctx, dflash_draft = _dflash_cache_ctx, _dflash_draft
  Tensor.realize(*caches, *(weights[k] for k in small_ws), *([d_freqs] if d_freqs is not None else []))

  def _res_mix(xs:Tensor, qw:Tensor|None, n_q:int=1) -> Tensor:
    if qw is None:
      xn = rmsnorm(xs, None, c.norm_eps)
      return xn.squeeze(2) if n_q == 1 else xn.expand(xs.shape[0], xs.shape[1], n_q, xs.shape[3])
    return unwrap(ops.attn_res_mix(xs, qw, normed=True, norm_eps=c.norm_eps))

  def _loop_ctrl(msgs:Tensor, h:Tensor, p:str, n:str) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    wd, wf, wg = weights[f"{p}loop_{n}_ctrl_down.weight"], weights[f"{p}loop_{n}_ctrl_forget.weight"], weights[f"{p}loop_{n}_ctrl_gain.weight"]
    return unwrap(ops.loop_ctrl(msgs, h, wd, wf, wg, i))

  def _conv(state:Tensor, x:Tensor, w_conv:Tensor, sp:int|UOp, taps:Tensor|None=None) -> Tensor:
    (B, T, C), T_pad, K, R = x.shape, int(x.max_shape[1]), int(w_conv.shape[-1]), int(state.shape[1])
    hist, p = K - 1, sp % R
    w = w_conv.float()
    if taps is not None:
      w = w + taps.float().pad_to((B, T_pad, int(taps.shape[-1]))).reshape(B, T_pad, c.n_kv_heads, K).flip(-1).repeat_interleave(
        int(C) // c.n_kv_heads, dim=2)
    if T_pad == 1:
      ring_buf = Tensor(state.uop.after(state[:, p:p + 1].uop.store(x.cast(state.dtype).uop)))
    else:
      in_range = ((Tensor.arange(R).to(dev) + Tensor(R - p)) % R < Tensor(T)).reshape(1, R, 1)
      xc = x.cast(state.dtype).pad_to((B, R, C))
      ring_buf = Tensor(state.uop.after(state.uop.store(in_range.where(xc.cat(xc, dim=1)[:, R - p:2 * R - p], state).uop)))
    t = Tensor(sp) + Tensor.arange(T_pad).to(dev) - hist
    out = functools.reduce(lambda a, b: a + b, (((s := t + j) >= 0).reshape(1, T_pad, 1).where(ring_buf[:, (s + R) % R], 0) * w[..., j]
                                                for j in range(K)))
    return (x.float() + out[:, :T]) / math.sqrt((1 if taps is None else 2) * K + 1)

  def _exp_lin(prefix_name:str, sel:Tensor, x:Tensor) -> Tensor:
    w_key, s_key = prefix_name + ".weight", prefix_name + ".scale"
    w = weights[w_key]
    if (ep := exp_packed.get(w_key)) is not None and (o := ops.expert_moe(ep[1], w, sel, x, ep[0])) is not None: out = o
    else: out = (x.float().unsqueeze(-2) @ w[sel].float().transpose(-1, -2)).contiguous().squeeze(-2)
    return out * weights[s_key][sel].unsqueeze(-1) if s_key in weights else out

  def _run_slot(slot:tuple[int, Tensor, Tensor, Tensor, Tensor, Tensor], x:Tensor, prev_pass:Tensor|None, sp:int|UOp) -> Tensor:
    i, kv_c, k_st, v_st, ap_st, fp_st = slot
    p, is_swa, T = f"blk.{i}.", c.swa_layers[i], x.shape[1]
    window, ring_i = (c.sw, ring) if is_swa else (0, 0)
    new_blk = c.attn_res_block_size > 0 and i % c.attn_res_block_size == 0

    msgs = None if prev_pass is None else _res_mix(prev_pass, weights[p + "loop_msg_query.weight"])
    h = _res_mix(x, weights.get(p + "attn_res_query.weight"), n_q=1 if is_swa else 3)
    if msgs is not None:
      hq, hk, hv = (_loop_ctrl(msgs, h, p, n) for n in ("q", "k", "v"))
      if is_swa:
        wa = weights[p + "attn_norm.weight"]
        (xq, xq_q8), (xk, xk_q8), (xv, xv_q8) = _rmsnorm_q8(hq, wa, c.norm_eps), _rmsnorm_q8(hk, wa, c.norm_eps), _rmsnorm_q8(hv, wa, c.norm_eps)
      else:
        xq, xq_q8 = _rmsnorm_q8(hq, weights[p + "attn_q_inp_norm.weight"], c.norm_eps)
        xk, xk_q8 = _rmsnorm_q8(hk, weights[p + "attn_k_inp_norm.weight"], c.norm_eps)
        xv, xv_q8 = _rmsnorm_q8(hv, weights[p + "attn_v_inp_norm.weight"], c.norm_eps)
    elif is_swa:
      hn, hn_q8 = _rmsnorm_q8(h, weights[p + "attn_norm.weight"], c.norm_eps)
      xq, xk, xv, xq_q8, xk_q8, xv_q8 = hn, hn, hn, hn_q8, hn_q8, hn_q8
    else:
      xq, xq_q8 = _rmsnorm_q8(h[:, :, 0], weights[p + "attn_q_inp_norm.weight"], c.norm_eps)
      xk, xk_q8 = _rmsnorm_q8(h[:, :, 1], weights[p + "attn_k_inp_norm.weight"], c.norm_eps)
      xv, xv_q8 = _rmsnorm_q8(h[:, :, 2], weights[p + "attn_v_inp_norm.weight"], c.norm_eps)

    use_small_t = use_amd and isinstance(T, int) and 1 <= T <= 16
    use_post_conv = use_small_t and T <= 8 and c.dim % 32 == 0 and conv_ring > c.conv_kernel + T
    def _post_conv(st:Tensor, x_in:Tensor, w:Tensor, res:Tensor, K_red:int=1, new_b:bool=False, probs:Tensor|None=None) -> Tensor:
      xc, wc, rc = x_in.contiguous(), _unview(w).contiguous(), res.contiguous()
      n_res = int(rc.shape[2])
      n_out = n_res + (1 if new_b else 0)
      kp = K.post_conv_res(T, c.dim, c.conv_kernel, conv_ring, K_red, n_res, new_b,
                           x_dt=xc.dtype, w_dt=wc.dtype, st_dt=st.dtype, res_dt=rc.dtype)
      args = (xc, wc, rc, sp, probs) if K_red > 1 and probs is not None else (xc, wc, rc, sp)
      return ops.run_uop(kp, (UOp.alloc((1, T, n_out, c.dim), dtypes.float32, device=dev), st), *args)[0]

    if is_swa and xq is xk and xq is xv:
      q_p, xk_p, xv_p, rq_p, gate_proj = _q8_multi(
        (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_rel.weight", p + "attn_gate.weight"), xq, xq_q8)
    else:
      q_p, rq_p, gate_proj = _q8_multi((p + "attn_q.weight", p + "attn_rel.weight", p + "attn_gate.weight"), xq, xq_q8)
      xk_p, xv_p = _q8_multi((p + "attn_k.weight",), xk, xk_q8)[0], _q8_multi((p + "attn_v.weight",), xv, xv_q8)[0]
    rel_ext = int(weights[p + "attn_rel_bias.weight"].shape[0])
    use_q_clip = use_small_t and c.head_dim % 32 == 0 and c.head_dim <= 256
    use_rel_proj = use_small_t and 1 <= c.rel_length <= 32 and rel_ext >= 1
    log_scale: float|Tensor = 1.0
    if not is_swa and (not use_q_clip or not use_rel_proj):
      pos = Tensor(sp) + Tensor.arange(T).to(dev)
      log_scale = (1.0 + c.log_scale_alpha * ((pos + 1).float() / c.log_scale_floor).maximum(1.0).log()).reshape(1, T, 1, 1)
    if use_q_clip:
      qc, wqc = q_p.contiguous(), _unview(weights[p + "attn_q_clip.weight"]).contiguous()
      k_qc = K.q_clip_scale(T, c.n_heads, c.head_dim, c.qk_clip, is_swa, c.log_scale_alpha, c.log_scale_floor, q_dt=qc.dtype, w_dt=wqc.dtype)
      q = ops.run_uop(k_qc, (UOp.alloc((1, c.n_heads, T, c.head_dim), dtypes.half, device=dev),), qc, wqc, sp)[0].transpose(1, 2)
    else:
      q = _clip_norm(q_p.reshape(1, T, c.n_heads, c.head_dim).float() * weights[p + "attn_q_clip.weight"], c.qk_clip) * log_scale
    if use_rel_proj:
      rqc = rq_p.contiguous()
      wrc, wrb = _unview(weights[p + "attn_rel_clip.weight"]).contiguous(), _unview(weights[p + "attn_rel_bias.weight"]).contiguous()
      k_rp = K.rel_clip_proj(T, c.n_heads, c.rel_length, rel_ext, c.rel_clip, is_swa, c.log_scale_alpha, c.log_scale_floor,
                             rq_dt=rqc.dtype, wc_dt=wrc.dtype, wb_dt=wrb.dtype)
      rel = ops.run_uop(k_rp, (UOp.alloc((1, c.n_heads, T, rel_ext), dtypes.float32, device=dev),), rqc, wrc, wrb, sp)[0]
    else:
      rel_q = _clip_norm(rq_p.reshape(1, T, c.n_heads, c.rel_length).float() * weights[p + "attn_rel_clip.weight"], c.rel_clip) * log_scale
      rel = (rel_q @ weights[p + "attn_rel_bias.weight"].T).transpose(1, 2)
    sink = _lin(p + "attn_sink_proj.weight", xq).transpose(1, 2).float().contiguous()
    if use_small_t and c.head_dim % 32 == 0 and c.head_dim <= 256:
      xk_c, xv_c = xk_p.contiguous(), xv_p.contiguous()
      wk_c, wv_c = _unview(weights[p + "attn_k_conv.weight"]).contiguous(), _unview(weights[p + "attn_v_conv.weight"]).contiguous()
      if is_swa:
        tk_p = tv_p = Tensor.zeros(1, dtype=dtypes.float32, device=dev)
      else:
        tk_p = _lin(p + "attn_k_conv_proj.weight", xk).contiguous()
        tv_p = _lin(p + "attn_v_conv_proj.weight", xv).contiguous()
      k_kvc = K.kv_conv_norm_cache(T, c.n_kv_heads, c.head_dim, c.conv_kernel, conv_ring, int(kv_c.shape[3]), ring_i, not is_swa,
                                   c.qk_clip, c.norm_eps, xk_dt=xk_c.dtype, xv_dt=xv_c.dtype, tk_dt=tk_p.dtype, tv_dt=tv_p.dtype,
                                   wk_dt=wk_c.dtype, wv_dt=wv_c.dtype, kst_dt=k_st.dtype, vst_dt=v_st.dtype, kv_dt=kv_c.dtype)
      kv_upd, _, _ = ops.run_uop(k_kvc, (kv_c, k_st, v_st), xk_c, xv_c, wk_c, wv_c, tk_p, tv_p, sp)
      ckv = kv_upd.transpose(0, 1)
    else:
      k = _clip_norm(_conv(k_st, xk_p, weights[p + "attn_k_conv.weight"], sp,
                           None if is_swa else _lin(p + "attn_k_conv_proj.weight", xk)).reshape(1, T, c.n_kv_heads, c.head_dim), c.qk_clip)
      v = rmsnorm(_conv(v_st, xv_p, weights[p + "attn_v_conv.weight"], sp,
                        None if is_swa else _lin(p + "attn_v_conv_proj.weight", xv)).reshape(1, T, c.n_kv_heads, c.head_dim), None, c.norm_eps)
      ckv = kv_update(kv_c, Tensor.stack(k, v).transpose(2, 3), sp, ring_i).transpose(0, 1)
    attn_raw = unwrap(ops.rel_flash_attn(q, ckv, rel, sink, sp, T, window=window, ring=ring_i))
    if use_small_t and c.head_dim % 4 == 0:
      attn_c, gate_c = attn_raw.contiguous(), gate_proj.contiguous()
      k_ag = K_shared.attn_gate(c.n_heads, c.head_dim, T, attn_dt=attn_c.dtype, gate_dt=gate_c.dtype, out_dt=dtypes.float32)
      attn_gated = ops.run_uop(k_ag, (UOp.alloc((1, T, c.n_heads * c.head_dim), dtypes.float32, device=dev),), attn_c, gate_c, T)[0]
    else:
      attn_gated = attn_raw.transpose(1, 2).reshape(1, T, -1) * gate_proj.float().sigmoid()
    ao_in = _lin(p + "attn_output.weight", attn_gated)
    if use_post_conv:
      x = _post_conv(ap_st, ao_in, weights[p + "attn_post_conv.weight"], x, new_b=new_blk)
    else:
      attn_out = _conv(ap_st, ao_in, weights[p + "attn_post_conv.weight"], sp)
      x = x.cat(attn_out.unsqueeze(2), dim=2) if new_blk else x[:, :, :-1].cat(x[:, :, -1:] + attn_out.unsqueeze(2), dim=2)

    hf = _res_mix(x, weights[p + "ffn_res_query.weight"])
    if msgs is not None: hf = _loop_ctrl(msgs, hf, p, "ffn")
    hf, hf_q8 = _rmsnorm_q8(hf, weights[p + "ffn_norm.weight"], c.norm_eps)
    gu_ep, dn_ep = exp_packed.get(p + "ffn_gate_up_exps.weight"), exp_packed.get(p + "ffn_down_exps.weight")
    h_ffn = int(weights[p + "ffn_down_exps.weight"].shape[-1])
    if (use_post_conv and T > 1 and hf_q8 is not None and gu_ep is not None and dn_ep is not None
        and gu_ep[0] in K._SDOT4_QUANTS and dn_ep[0] in K._SDOT4_QUANTS
        and c.n_experts_per_tok <= c.n_experts <= 512 and h_ffn % 32 == 0):
      r_raw = _lin(p + "ffn_gate_inp.weight", hf).contiguous()
      has_b = (p + "exp_probs_b.bias") in weights
      b_r = _unview(weights[p + "exp_probs_b.bias"]).contiguous() if has_b else Tensor.zeros(1, dtype=dtypes.float32, device=dev)
      K_e, max_tiles = c.n_experts_per_tok, min(T * c.n_experts_per_tok, c.n_experts)
      k_rt = K.moe_route_topk(T, c.n_experts, K_e, c.routed_scale, has_b, scores_dt=r_raw.dtype, bias_dt=b_r.dtype)
      probs_f, tidx, texp, toff, tcnt, ttot = ops.run_uop(
        k_rt, (UOp.alloc((T * K_e,), dtypes.float32, device=dev), UOp.alloc((T * K_e,), dtypes.int32, device=dev),
               UOp.alloc((max_tiles,), dtypes.int32, device=dev), UOp.alloc((max_tiles,), dtypes.int32, device=dev),
               UOp.alloc((max_tiles,), dtypes.int32, device=dev), UOp.alloc((1,), dtypes.int32, device=dev)),
        r_raw, b_r)
      has_gu_s = (p + "ffn_gate_up_exps.scale") in weights
      gu_s = _unview(weights[p + "ffn_gate_up_exps.scale"]).contiguous() if has_gu_s else Tensor.zeros(1, dtype=dtypes.float32, device=dev)
      k_gu = K.moe_gate_up_situ(int(gu_ep[1].numel()), gu_ep[0], c.n_experts, h_ffn, c.dim, T, K_e, c.situ_beta, c.situ_linear_beta,
                                has_gu_s, scale_dt=gu_s.dtype)
      act = ops.run_uop(k_gu, (UOp.alloc((T * K_e, h_ffn), dtypes.float32, device=dev),),
                        gu_ep[1], hf_q8[0], hf_q8[1], gu_s, ops._iq_lut(gu_ep[0], dev), tidx, texp, toff, tcnt, ttot)[0]
      has_dn_s = (p + "ffn_down_exps.scale") in weights
      dn_s = _unview(weights[p + "ffn_down_exps.scale"]).contiguous() if has_dn_s else Tensor.zeros(1, dtype=dtypes.float32, device=dev)
      k_dn = K.moe_down_weighted(int(dn_ep[1].numel()), dn_ep[0], c.n_experts, c.dim, h_ffn, T, K_e,
                                 has_dn_s, x_dt=act.dtype, scale_dt=dn_s.dtype)
      dn_w = ops.run_uop(k_dn, (UOp.alloc((T * K_e, c.dim), dtypes.float32, device=dev),),
                         dn_ep[1], act, probs_f, dn_s, ops._iq_lut(dn_ep[0], dev), tidx, texp, toff, tcnt, ttot)[0]
      return _post_conv(fp_st, dn_w, weights[p + "ffn_post_conv.weight"], x, K_red=K_e, probs=probs_f)
    scores = _lin(p + "ffn_gate_inp.weight", hf).float().sigmoid()
    route = scores + weights[p + "exp_probs_b.bias"] if (p + "exp_probs_b.bias") in weights else scores
    sel = _topk_idx(route, c.n_experts_per_tok)
    probs = scores.gather(-1, sel)
    probs = (probs / probs.sum(-1, keepdim=True)) * c.routed_scale
    gate, up = _exp_lin(p + "ffn_gate_up_exps", sel, hf.unsqueeze(2)).chunk(2, -1)
    act = ((gate / c.situ_beta).tanh() * c.situ_beta * gate.sigmoid()
           * (up / c.situ_linear_beta).tanh() * c.situ_linear_beta).contiguous()
    dn = _exp_lin(p + "ffn_down_exps", sel, act)
    if use_post_conv:
      return _post_conv(fp_st, (dn * probs.unsqueeze(-1)).sum(-2), weights[p + "ffn_post_conv.weight"], x)
    ffn_out = _conv(fp_st, (dn * probs.unsqueeze(-1)).sum(-2), weights[p + "ffn_post_conv.weight"], sp)
    return x[:, :, :-1].cat(x[:, :, -1:] + ffn_out.unsqueeze(2), dim=2)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp, draft_probs:Tensor|None=None, draft_lse:Tensor|None=None) -> Tensor:
    t_in = tokens.to(dev)
    x = rmsnorm(embed(weights["token_embd.weight"], t_in).float(), weights["token_embd_norm.weight"], c.norm_eps).unsqueeze(2)
    hiddens: list[Tensor]|None = [] if has_dflash else None
    for slot in prelude_slots:
      if hiddens is not None: hiddens.append(x)
      x = _run_slot(slot, x, None, start_pos)
    if loop_passes:
      prelude, h, prev_pass = x, x, None
      for p_idx, pass_slots in enumerate(loop_passes):
        if p_idx > 0: prev_pass, h = h[:, :, prelude.shape[2]:], prelude
        for slot in pass_slots:
          if hiddens is not None: hiddens.append(h)
          h = _run_slot(slot, h, prev_pass, start_pos)
      x = h
      for slot in epilogue_slots:
        if hiddens is not None: hiddens.append(x)
        x = _run_slot(slot, x, None, start_pos)
    h_out, h_out_q8 = _rmsnorm_q8(_res_mix(x if has_dflash else x[:, -1:], weights["output_res_query.weight"]),
                                  weights["output_norm.weight"], c.norm_eps)
    if draft_probs is None:
      lg = _lin("output.weight", h_out[:, -1:] if has_dflash else h_out).float()[:, 0]
      out = sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap)
    elif draft_lse is not None:
      raw_lg = _q8_multi(("output.weight",), h_out, h_out_q8)[0].contiguous()
      seed, cnt = Tensor._next_counter(dev, 1)
      kv_k = K.dflash_verify(n_draft, int(raw_lg.shape[-1]), c.vocab_size, scale=c.logit_scale, softcap=c.logit_softcap, l_dt=raw_lg.dtype)
      out = ops.run_uop(kv_k, (UOp.alloc((1, n_draft + 2), dtypes.int32, device=dev),),
                        raw_lg, draft_probs.contiguous(), draft_lse.contiguous(), t_in.contiguous(),
                        temperature.to(dev).float().reshape(1), seed, cnt)[0]
    else:
      temp = temperature.to(dev).float()
      lg = finalize_logits(_lin("output.weight", h_out), c.vocab_size, c.logit_scale, c.logit_softcap) / (temp > 0).where(temp.maximum(1e-12), 1.0)
      out = _verify_draft(lg, draft_probs, t_in, temp)
    if hiddens is not None and dflash_cache_ctx is not None: Tensor.realize(out, *dflash_cache_ctx(hiddens + [h_out], start_pos))
    return out.to(tokens.device)

  def _spec_step(anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> Tensor:
    draft_tokens, draft_probs, draft_lse = unwrap(dflash_draft)(anchor_id, anchor_pos, temperature)
    Tensor.realize(draft_tokens, draft_probs, *([draft_lse] if draft_lse is not None else []))
    return _step(draft_tokens, temperature, anchor_pos, draft_probs=draft_probs, draft_lse=draft_lse)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring, recurrent=True, caches=caches,
                   spec_jit=TinyJit(_spec_step) if has_dflash else None, n_draft=n_draft if has_dflash else 0, vocab_size=c.vocab_size)
