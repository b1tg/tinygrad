from __future__ import annotations
import functools
from dataclasses import replace
from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import prod
from tinygrad.llm.gguf import QUANT_SIZES
from tinygrad.llm.ops import _iq_lut, amd_target
from tinygrad.uop.ops import Ops
from slopkernels import get

@functools.cache
def _get_kernel(name:str, **params:int|float) -> UOp|None:
  return None if (u := get(name)) is None else u.specialize(**params)

def run_multi(name:str, outs:tuple[tuple[tuple[int, ...], DType], ...], device:str|tuple[str, ...]|None,
              *args:Tensor|UOp|int, axes:tuple[int|None, ...]|None=None, **params:int|float) -> tuple[Tensor, ...]|None:
  if (kern := _get_kernel(name, **params)) is None: return None
  if kern.op is Ops.SINK and kern.arg is None:
    kern = kern.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(device), arg=replace(b.arg, device=device))
                            for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  bufs = tuple(UOp.alloc(sh, dt, device=device, axis=None if axes is None else axes[i]) for i, (sh, dt) in enumerate(outs))
  used = {p.arg.slot for p in kern.toposort() if p.op is Ops.PARAM}
  call = kern.call(*bufs, *(UOp.const(0) if i not in used else a.uop if isinstance(a, Tensor) else UOp.const(a) if isinstance(a, int) else a
                            for i, a in enumerate(args, len(bufs))))
  return tuple(Tensor(b.after(call)) for b in bufs)

def _run1(name:str, out_shape:tuple[int, ...], device:str|tuple[str, ...]|None,
          *args:Tensor|UOp|int, axis:int|None=None, dtype:DType=dtypes.float32, **params:int|float) -> Tensor|None:
  return None if (r := run_multi(name, ((out_shape, dtype),), device, *args, axes=(axis,), **params)) is None else r[0]

def linear_quant_local(packed:Tensor, x:Tensor, ggml_type:int, *, in_features:int, out_features:int) -> Tensor|None:
  if ggml_type not in QUANT_SIZES or (target := amd_target(packed.device)) is None: return None
  xp = x if isinstance(x.numel(), int) else x.pad_to(x.max_shape)
  dev, x_shape, x_shard = packed.device, tuple(int(d) for d in xp.shape), tuple(int(d) for d in xp.uop.max_shard_shape)
  if not isinstance(dev, tuple) or packed.uop.axis != 0 or xp.uop.axis != xp.ndim - 1: return None
  ndev, tokens, in_f = len(dev), int(prod(x_shape)) // in_features, x_shard[-1]
  if in_features // in_f != ndev: return None
  raw_bytes = int(prod(int(d) for d in packed.uop.max_shard_shape))
  if tokens % 16 == 0 and out_features % 16 == 0:
    arch = "cdna" if target[0] == 9 else "rdna4" if target[0] == 12 else "rdna3"
    x_f16 = xp.half().contiguous()
    mt = 8 if tokens % 128 == 0 and tokens >= 256 else 4 if tokens % 64 == 0 else 2 if tokens % 32 == 0 else 1
    vt = x.shape[1] if (x.ndim == 3 and x_shape[0] == 1 and isinstance(x.shape[1], UOp)) else tokens
    out = _run1(f"{arch}_gemm_f16", (tokens, out_features), dev, packed, x_f16, _iq_lut(ggml_type, dev), vt,
                axis=0, qtype=ggml_type, m_blks=tokens // (mt * 16), m_tiles=mt, out_features=out_features, in_features=in_f,
                raw_bytes=raw_bytes)
  else:
    x_flat = xp.float().contiguous()
    out = _run1("amd_gemv_quant_f32", (tokens, out_features), dev, packed, x_flat,
                (lut := _iq_lut(ggml_type, dev)).bitcast(dtypes.int32), lut, axis=0, qtype=ggml_type,
                tokens=tokens, x_rows=tokens, out_features=out_features, in_features=in_f, raw_bytes=raw_bytes,
                group_rows=0, use_sel=0, x_share=1, ndev=1, arch=target[0] if isinstance(x.numel(), int) else 0, num_experts=0)
  return None if out is None else out.reshape(ndev, *x_shape[:-1], out_features)

def gated_delta(q:Tensor, k:Tensor, v:Tensor, beta:Tensor, alpha:Tensor, state_dep:Tensor, pos:int|UOp, T:int|UOp) -> Tensor|None:
  ax = q.uop.axis
  if (target := amd_target(q.device)) is None or ax not in (None, 1) or any(t.uop.axis != ax for t in (k, v, beta, alpha, state_dep)):
    return None
  B, heads = int(v.uop.max_shard_shape[0]), int(v.uop.max_shard_shape[1])
  k_heads, T_pad = int(q.uop.max_shard_shape[1]), int(q.uop.max_shard_shape[2])
  head_k_dim, head_v_dim = int(q.shape[3]), int(v.shape[3])
  if not (heads % k_heads == 0 and head_k_dim % 32 == 0 and 32 <= head_k_dim <= 256 and head_v_dim % 4 == 0): return None
  alpha_k = head_k_dim if (alpha.ndim == 4 and int(alpha.shape[-1]) == head_k_dim) else 1
  alpha_in = alpha.reshape(B, int(v.shape[1]), T_pad, alpha_k).contiguous()
  return _run1("amd_gated_delta", (B, heads, T_pad, head_v_dim), q.device,
               q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous(), alpha_in, state_dep, pos, T,
               axis=ax, batch=B, heads=heads, k_heads=k_heads, tokens=T_pad, v_tiles=head_v_dim // 4,
               k_blks=head_k_dim // 32, alpha_k=alpha_k, arch=target[0])

def res_norm(x:Tensor, sub:Tensor, w:Tensor, eps:float, T:int|UOp, *, out_f16:bool=False, last_only:bool=False) -> tuple[Tensor, Tensor]|None:
  if not ((target := amd_target(x.device)) is not None and x.ndim == 3 and isinstance(x.numel(), int) and int(x.shape[0]) == 1
          and all(t.uop.axis is None for t in (x, sub, w)) and (D := int(x.shape[2])) % 4 == 0): return None
  T_pad, h_rows, h_dt = int(x.shape[1]), (1 if last_only else int(x.shape[1])), (dtypes.half if out_f16 else dtypes.float32)
  res = run_multi(f"amd_res_norm_{'f16' if out_f16 else 'f32'}", (((h_rows, D), dtypes.float32), ((h_rows, D), h_dt)), x.device,
                  x.reshape(T_pad, D).float().contiguous(), sub.reshape(T_pad, D).float().contiguous(), w.float().contiguous(), T,
                  tokens=T_pad, dim=D, last_only=int(last_only), eps=eps, arch=target[0])
  return None if res is None else (res[0].reshape(1, h_rows, D), res[1].reshape(1, h_rows, D))

def gdn_ab(x:Tensor, w_alpha:Tensor, w_beta:Tensor, dt_bias:Tensor, ssm_a:Tensor, T:int|UOp) -> tuple[Tensor, Tensor]|None:
  sh_ax = w_alpha.uop.axis
  if not ((target := amd_target(x.device)) is not None and x.ndim == 3 and isinstance(x.numel(), int) and int(x.shape[0]) == 1
          and x.dtype in (dtypes.half, dtypes.float32) and x.uop.axis is None and sh_ax in (None, 0)
          and all(t.uop.axis == sh_ax for t in (w_beta, dt_bias, ssm_a)) and (D := int(x.shape[2])) % 8 == 0): return None
  T_pad, H_v, out_ax = int(x.shape[1]), int(w_alpha.uop.max_shard_shape[0]), (1 if sh_ax == 0 else None)
  res = run_multi(f"amd_gdn_ab_{'f16' if x.dtype == dtypes.half else 'f32'}",
                  (((1, H_v, T_pad), dtypes.float32), ((1, H_v, T_pad, 1), dtypes.float32)), x.device,
                  x.reshape(T_pad, D).contiguous(), w_alpha.half().contiguous(), w_beta.half().contiguous(),
                  dt_bias.float().contiguous(), ssm_a.float().contiguous(), T, axes=(out_ax, out_ax),
                  tokens=T_pad, H_v=H_v, D=D, arch=target[0])
  return None if res is None else (res[0], res[1])

def gdn_conv_qknorm(conv_state:Tensor, qkv:Tensor, conv_w:Tensor, pos:int|UOp, T:int|UOp, *,
                    n_k_heads:int, n_v_heads:int, head_dim:int) -> tuple[Tensor, Tensor, Tensor]|None:
  cs_ax, qkv_ax, cw_ax = conv_state.uop.axis, qkv.uop.axis, conv_w.uop.axis
  if not ((target := amd_target(qkv.device)) is not None and qkv.ndim == 3 and isinstance(qkv.numel(), int) and int(qkv.shape[0]) == 1
          and ((cs_ax is None and qkv_ax is None and cw_ax is None) or (cs_ax == 2 and qkv_ax == 2 and cw_ax == 0))
          and head_dim % 32 == 0 and 32 <= head_dim <= 256 and 2 <= (K_conv := int(conv_w.shape[-1])) <= 16): return None
  nd = len(qkv.device) if isinstance(qkv.device, tuple) and qkv_ax is not None else 1
  sh_hk, sh_hv, out_ax = n_k_heads // nd, n_v_heads // nd, (1 if qkv_ax is not None else None)
  T_pad, qkv_stride = int(qkv.shape[1]), int(qkv.uop.max_shard_shape[2])
  res = run_multi("amd_gdn_conv_qknorm",
                  (((1, sh_hk, T_pad, head_dim), dtypes.float32), ((1, sh_hk, T_pad, head_dim), dtypes.float32),
                   ((1, sh_hv, T_pad, head_dim), dtypes.float32)), qkv.device,
                  conv_state, qkv.reshape(T_pad, -1).float().contiguous(), conv_w.flatten(1).float().contiguous(), pos, T,
                  axes=(out_ax, out_ax, out_ax), tokens=T_pad, H_k=sh_hk, H_v=sh_hv, D_h=head_dim, K_conv=K_conv,
                  qkv_stride=qkv_stride, arch=target[0])
  return None if res is None else (res[0], res[1], res[2])

def gdn_norm_gate(core:Tensor, out_gate:Tensor, w_norm:Tensor, eps:float, T:int|UOp, *,
                  out_f16:bool=False, silu_gate:bool=True, gate_off:int=0) -> Tensor|None:
  c_ax, g_ax = core.uop.axis, out_gate.uop.axis
  if not ((target := amd_target(core.device)) is not None and core.ndim == 4 and isinstance(core.numel(), int) and int(core.shape[0]) == 1
          and w_norm.uop.axis is None and ((c_ax is None and g_ax is None) or (c_ax == 1 and g_ax == 2))
          and (D_v := int(core.shape[3])) % 32 == 0 and 32 <= D_v <= 256): return None
  H_v, T_pad, out_ax = int(core.uop.max_shard_shape[1]), int(core.uop.max_shard_shape[2]), (1 if c_ax is not None else None)
  og = out_gate.reshape(T_pad, -1).float().contiguous()
  o = _run1(f"amd_gdn_norm_gate_{'f16' if out_f16 else 'f32'}", (T_pad, H_v * D_v), core.device,
            core.float().contiguous(), og, w_norm.float().contiguous(), T, axis=out_ax, dtype=dtypes.half if out_f16 else dtypes.float32,
            tokens=T_pad, H_v=H_v, D_v=D_v, gate_stride=int(og.uop.max_shard_shape[1]), gate_off=gate_off, eps=eps,
            silu_gate=int(silu_gate), arch=target[0])
  return None if o is None else o.reshape(1, T_pad, -1)

def hc_res_norm(x:Tensor, sub:Tensor, di:Tensor, w:Tensor, eps:float, T:int|UOp, *,
                C:int, D:int, R:int, mode:int, out_f16:bool=False, last_only:bool=False) -> tuple[Tensor, Tensor]|None:
  if not ((target := amd_target(x.device)) is not None and isinstance(x.numel(), int) and D % 4 == 0
          and all(t.uop.axis is None for t in (x, sub, di, w))): return None
  T_pad, di_w = int(x.shape[1]), int(di.shape[-1])
  h_rows, xn_dt = (1 if last_only else T_pad), (dtypes.half if out_f16 and not last_only else dtypes.float32)
  res = run_multi(f"amd_hc_res_norm_{'f16' if xn_dt == dtypes.half else 'f32'}",
                  (((h_rows, C * D), dtypes.float32), ((h_rows, C * D), xn_dt)), x.device,
                  x.reshape(T_pad, D if mode == 2 else C * D).float().contiguous(), sub.reshape(T_pad, D).float().contiguous(),
                  di.reshape(T_pad, di_w).float().contiguous(), w.float().contiguous(), T,
                  tokens=T_pad, C=C, D=D, R=R, di_w=di_w, mode=mode, last_only=int(last_only), eps=eps, arch=target[0])
  return None if res is None else (res[0].reshape(1, h_rows, C, D), res[1].reshape(1, h_rows, C * D))

def hc_down_silu(di:Tensor, T:int|UOp, *, R:int, C:int, out_f16:bool=False) -> Tensor|None:
  if amd_target(di.device) is None or di.uop.axis is not None or not isinstance(di.numel(), int) or R % 4 != 0: return None
  T_pad, di_w = int(di.shape[1]), int(di.shape[-1])
  o = _run1(f"amd_hc_down_silu_{'f16' if out_f16 else 'f32'}", (T_pad, R), di.device,
            di.reshape(T_pad, di_w).float().contiguous(), T, dtype=dtypes.half if out_f16 else dtypes.float32,
            tokens=T_pad, R=R, di_w=di_w, C=C)
  return None if o is None else o.reshape(1, T_pad, R)

def hc_up_mix(up:Tensor, xn:Tensor, T:int|UOp, *, C:int, D:int, out_f16:bool=False) -> Tensor|None:
  if amd_target(up.device) is None or up.uop.axis is not None or xn.uop.axis is not None or not isinstance(up.numel(), int) or D % 4 != 0: return None
  T_pad, dt = int(up.shape[1]), (dtypes.half if out_f16 else dtypes.float32)
  o = _run1(f"amd_hc_up_mix_{'f16' if out_f16 else 'f32'}", (T_pad, D), up.device,
            up.reshape(T_pad, C * D).float().contiguous(), xn.reshape(T_pad, C * D).cast(dt).contiguous(), T, dtype=dt,
            tokens=T_pad, C=C, D=D)
  return None if o is None else o.reshape(1, T_pad, D)

def qkv_norm_rope_kv(qkv:Tensor, kv_cache:Tensor, w_q:Tensor, w_k:Tensor, freqs:Tensor, sp:int|UOp, T:int|UOp, *,
                     H:int, H_kv:int, D_h:int, rope_dim:int, eps:float) -> tuple[Tensor, Tensor]|None:
  q_ax, kv_ax = qkv.uop.axis, kv_cache.uop.axis
  if not ((target := amd_target(qkv.device)) is not None and isinstance(qkv.numel(), int) and D_h % 64 == 0
          and ((q_ax is None and kv_ax is None) or (q_ax == 2 and kv_ax == 2))
          and all(t.uop.axis is None for t in (w_q, w_k, freqs))): return None
  nd = len(qkv.device) if isinstance(qkv.device, tuple) and q_ax is not None else 1
  sh_h, sh_hkv = H // nd, H_kv // nd
  T_pad, N_kv, flen = int(qkv.shape[1]), int(kv_cache.shape[3]), int(freqs.shape[0])
  if (kern := _get_kernel("amd_qkv_norm_rope_kv", tokens=T_pad, H=sh_h, H_kv=sh_hkv, D_h=D_h, N_kv=N_kv, F_len=flen,
                          rope_dim=rope_dim, eps=eps, arch=target[0])) is None: return None
  q_buf = UOp.alloc((1, sh_h, T_pad, D_h), dtypes.half, device=qkv.device, axis=1 if q_ax is not None else None)
  sp_u, t_u = (UOp.const(sp) if isinstance(sp, int) else sp), (UOp.const(T) if isinstance(T, int) else T)
  call = kern.call(q_buf, kv_cache.uop, qkv.reshape(T_pad, -1).float().contiguous().uop,
                   w_q.float().contiguous().uop, w_k.float().contiguous().uop, freqs.float().contiguous().uop, sp_u, t_u)
  return Tensor(q_buf.after(call)), Tensor(kv_cache.uop.after(call))

def moe_topk_softmax(logits:Tensor, T:int|UOp, *, K:int) -> tuple[Tensor, Tensor]|None:
  if (target := amd_target(logits.device)) is None or logits.uop.axis is not None or not isinstance(logits.numel(), int): return None
  T_pad, E = int(logits.shape[1]), int(logits.shape[-1])
  res = run_multi("amd_moe_topk_softmax", (((T_pad, K), dtypes.int32), ((T_pad, K), dtypes.float32)), logits.device,
                  logits.reshape(T_pad, E).float().contiguous(), T, tokens=T_pad, E=E, K=K, arch=target[0])
  return None if res is None else (res[0].reshape(1, T_pad, K), res[1].reshape(1, T_pad, K))

def hc_up_mix_q8(packed:Tensor, di:Tensor, xn:Tensor, *, C:int, D:int, R:int) -> Tensor|None:
  if not ((target := amd_target(packed.device)) is not None and isinstance(di.numel(), int) and int(di.shape[1]) == 1
          and R % 32 == 0 and D % 4 == 0 and all(t.uop.axis is None for t in (packed, di, xn))): return None
  raw_bytes = int(prod(int(d) for d in packed.uop.max_shard_shape))
  o = _run1("amd_hc_up_mix_q8", (1, D), packed.device, packed, di.reshape(1, -1).float().contiguous(),
            xn.reshape(1, C * D).float().contiguous(), C=C, D=D, R=R, di_w=int(di.shape[-1]), raw_bytes=raw_bytes, arch=target[0])
  return None if o is None else o.reshape(1, 1, D)

def hc_moe_res_norm(x:Tensor, x_down:Tensor, probs:Tensor, shexp:Tensor, h:Tensor, w_sg:Tensor, di:Tensor, w_norm:Tensor, eps:float,
                    T:int|UOp, *, C:int, D:int, R:int, out_f16:bool=False, last_only:bool=False) -> tuple[Tensor, Tensor]|None:
  if not ((target := amd_target(x.device)) is not None and isinstance(x.numel(), int) and D % 4 == 0
          and all(t.uop.axis is None for t in (x, x_down, probs, shexp, h, w_sg, di, w_norm))): return None
  T_pad, K, di_w = int(x.shape[1]), int(x_down.shape[2]), int(di.shape[-1])
  h_rows, dt = (1 if last_only else T_pad), (dtypes.half if out_f16 and not last_only else dtypes.float32)
  res = run_multi(f"amd_hc_moe_res_norm_{'f16' if dt == dtypes.half else 'f32'}", (((h_rows, C * D), dtypes.float32), ((h_rows, C * D), dt)),
                  x.device, x.reshape(T_pad, C * D).float().contiguous(), x_down.reshape(T_pad, K, D).float().contiguous(),
                  probs.reshape(T_pad, K).float().contiguous(), shexp.reshape(T_pad, D).float().contiguous(),
                  h.reshape(T_pad, D).cast(dt).contiguous(), w_sg.float().contiguous(), di.reshape(T_pad, di_w).float().contiguous(),
                  w_norm.float().contiguous(), T, tokens=T_pad, K=K, C=C, D=D, R=R, di_w=di_w, last_only=int(last_only), eps=eps, arch=target[0])
  return None if res is None else (res[0].reshape(1, h_rows, C, D), res[1].reshape(1, h_rows, C * D))

def moe_ep_combine(x_down:Tensor, sel:Tensor, probs:Tensor, shexp:Tensor, h:Tensor, w_sg:Tensor, T:int|UOp, *,
                   local_experts:int) -> Tensor|None:
  dev = x_down.device
  if not ((target := amd_target(dev)) is not None and isinstance(dev, tuple) and x_down.ndim == 5 and x_down.uop.axis == 0
          and shexp.uop.axis == 0 and all(t.uop.axis is None for t in (sel, probs, h, w_sg))
          and isinstance(x_down.numel(), int) and (T_pad := int(x_down.shape[2])) > 1 and (D := int(x_down.shape[-1])) % 4 == 0): return None
  nd, K = len(dev), int(x_down.shape[3])
  o = _run1("amd_moe_ep_combine_f16", (T_pad, D), dev,
            x_down.float().contiguous(), sel.reshape(T_pad, K).cast(dtypes.int32).contiguous(),
            probs.reshape(T_pad, K).float().contiguous(), shexp.float().contiguous(),
            h.reshape(T_pad, D).half().contiguous(), w_sg.float().contiguous(), T,
            axis=0, dtype=dtypes.half, tokens=T_pad, K=K, D=D, local_experts=local_experts, ndev=nd, arch=target[0])
  return None if o is None else o.reshape(nd, 1, T_pad, D)

def qsa_attn(q_f16:Tensor, kv_cache:Tensor, iq_in:Tensor, ik_in:Tensor|None, cache_kg:Tensor, cache_kp:Tensor,
             w_q:Tensor, w_k:Tensor, freqs:Tensor, sp:int|UOp, T:int|UOp, *,
             H_i:int, D_i:int, kpool:int, K_pools:int, rope_dim:int, eps:float) -> Tensor|None:
  q_ax, kv_ax = q_f16.uop.axis, kv_cache.uop.axis
  chk = (iq_in, cache_kg, cache_kp) if ik_in is None else (iq_in, ik_in, cache_kg, cache_kp)
  if not ((target := amd_target(q_f16.device)) is not None and isinstance(q_f16.numel(), int)
          and iq_in.dtype in (dtypes.half, dtypes.float32)
          and ((q_ax is None and kv_ax is None) or (q_ax == 1 and kv_ax == 2))
          and all(t.uop.axis is None for t in chk)): return None
  _, H, T_pad, D_h = (int(d) for d in q_f16.uop.max_shard_shape)
  H_kv, N_kv, N_kg, N_p, flen = (int(kv_cache.uop.max_shard_shape[2]), int(kv_cache.uop.max_shard_shape[3]),
                                 int(cache_kg.shape[1]), int(cache_kp.shape[1]), int(freqs.shape[0]))
  if D_h % 128 != 0 or D_i % 64 != 0 or H % H_kv != 0 or not (1 <= H // H_kv <= 16): return None
  dt_s, q_arg = ("f16" if iq_in.dtype == dtypes.half else "f32"), iq_in.reshape(T_pad, -1).contiguous()
  k_arg, k_off = (q_arg, H_i * D_i) if ik_in is None else (ik_in.reshape(T_pad, D_i).cast(iq_in.dtype).contiguous(), 0)
  iq = _run1(f"amd_qsa_q_norm_k_store_{dt_s}", (T_pad, H_i, D_i), q_f16.device, cache_kg, q_arg, k_arg,
             w_q.float().contiguous(), freqs.float().contiguous(), sp, T,
             tokens=T_pad, H_i=H_i, D_i=D_i, N_kg=N_kg, F_len=flen, q_stride=int(q_arg.shape[1]), k_stride=int(k_arg.shape[1]),
             k_off=k_off, rope_dim=rope_dim, eps=eps, arch=target[0])
  if iq is None: return None
  if (k_pool := _get_kernel("amd_qsa_pool_k", N_p=N_p, N_kg=N_kg, D_i=D_i, kpool=kpool, F_len=flen,
                            rope_dim=rope_dim, eps=eps, arch=target[0])) is None: return None
  sp_u, t_u = (UOp.const(sp) if isinstance(sp, int) else sp), (UOp.const(T) if isinstance(T, int) else T)
  kp_up = Tensor(cache_kp.uop.after(k_pool.call(cache_kp.uop, cache_kg.uop.after(iq.uop.src[1]), w_k.float().contiguous().uop,
                                                freqs.float().contiguous().uop, sp_u, t_u)))
  C = 48 if (T_pad == 1 and H_kv <= 2 and N_kv >= 2048) else (16 if T_pad == 1 else 1)
  return _run1("amd_qsa_sparse_attn", (1, H, T_pad, D_h), q_f16.device, q_f16.half().contiguous(), kv_cache, iq, kp_up, sp, T,
               axis=q_ax, tokens=T_pad, H_kv=H_kv, G=H // H_kv, d_blks=D_h // 64, N_kv=N_kv,
               H_i=H_i, D_i=D_i, N_p=N_p, kpool=kpool, K_pools=K_pools, C=C, arch=target[0])
