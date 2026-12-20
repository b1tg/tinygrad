from __future__ import annotations
import functools, math, pathlib
from collections.abc import Callable
from dataclasses import replace
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.dtype import least_upper_dtype
from tinygrad.helpers import SLOP, ceildiv, prod
from tinygrad.llm.gguf import QUANT_SIZES
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import AxisType, Ops, resolve

@functools.cache
def _amd_target_cached(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None:
  dev = device[0] if isinstance(device, tuple) else device
  if dev is None or dev.split(":")[0] != "AMD": return None
  with Context(ALLOW_DEVICE_USAGE=1):
    t = getattr(Device[dev], "target", None)
    return tuple(int(x) for x in t) if t is not None and t[0] in (9, 11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def amd_target(device:str|tuple[str, ...]|None) -> tuple[int, ...]|None: return _amd_target_cached(device) if SLOP else None
def amd_custom_kernels_supported(device:str|tuple[str, ...]|None) -> bool: return amd_target(device) is not None

def _shard_shape(shape:tuple[int, ...], axis:int|None, ndev:int) -> tuple[int, ...]:
  return tuple(s // ndev if i == axis else s for i, s in enumerate(shape))

@functools.cache
def _load_kernel(name:str) -> UOp|None:
  try:
    from slopkernels import get
    return get(name)
  except ImportError:
    if not (p := pathlib.Path(__file__).resolve().parent / "kernels" / f"{name}.uir").is_file(): return None
    from tinygrad.uop.uir import parse_uir
    with Context(SPEC=0): return parse_uir(p.read_text(encoding="utf-8"))

@functools.cache
def _get_kernel(name:str, **params:int|float) -> UOp|None:
  return None if (u := _load_kernel(name)) is None else u.specialize(**params)

def _run_kernel(name:str, out_shape:tuple[int, ...], device:str|tuple[str, ...]|None,
                *args:Tensor|UOp|int, axis:int|None=None, dtype=dtypes.float32, **params:int|float) -> Tensor|None:
  if (kern := _get_kernel(name, **params)) is None: return None
  if kern.op is Ops.SINK and kern.arg is None:
    kern = kern.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(device), arg=replace(b.arg, device=device))
                            for b in kern.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  out, used = UOp.alloc(out_shape, dtype, device=device, axis=axis), {p.arg.slot for p in kern.toposort() if p.op is Ops.PARAM}
  call_args = (UOp.const(0) if i not in used else a.uop if isinstance(a, Tensor) else UOp.const(a) if isinstance(a, int) else a
               for i, a in enumerate(args, 1))
  return Tensor(out.after(kern.call(out, *call_args)))

@functools.cache
def _iq_lut(t:int, dev:str|tuple[str, ...]) -> UOp:
  if t not in (16, 17, 18, 19, 21, 22): return UOp(Ops.STACK, (UOp.const(0, dtypes.uint32),)).cast(dtypes.uint32).copy_to_device(dev)
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid,2), 17:(g.iq2xs_grid,2), 19:(g.iq1s_grid,2), 22:(g.iq2s_grid,2), 18:(g.iq3xxs_grid,1), 21:(g.iq3s_grid,1)}[t]
  words = tuple((v >> (32*i)) & 0xffffffff for v in grid for i in range(nw))
  return UOp(Ops.STACK, tuple(UOp.const(w, dtypes.uint32) for w in words)).cast(dtypes.uint32).copy_to_device(dev)

def _unview_float(t:Tensor) -> Tensor:
  # Widening half/bfloat16 to float32 is exact; preserve casts that round or change values.
  uop = t.uop
  while uop.op is Ops.CAST and uop.dtype == dtypes.float32 and uop.src[0].dtype in (dtypes.half, dtypes.bfloat16): uop = uop.src[0]
  return Tensor(uop).reshape(t.shape)

def _is_buf_cast(u:UOp, *src_dts) -> bool:
  if not (u.op is Ops.CAST and u.dtype == dtypes.half and u.src[0].dtype in src_dts): return False
  cv = u.src[0].contiguous_view()
  return cv is not None and cv[0].op is Ops.BUFFER and (cv[1] * cv[0].dtype.itemsize) % u.src[0].dtype.itemsize == 0

def linear_quant(packed:Tensor, x:Tensor, ggml_type:int, *, in_features:int, out_features:int, groups:int=1,
                 shard_axis:int|None=None, bias:Tensor|None=None) -> Tensor|None:
  if ggml_type not in QUANT_SIZES or (target := amd_target(packed.device)) is None: return None
  xp = x.pad_to(x.max_shape)
  dev, x_shape, x_shard = packed.device, tuple(int(d) for d in xp.shape), tuple(int(d) for d in xp.uop.max_shard_shape)
  x_axis, w_axis, ndev = xp.uop.axis, shard_axis, len(dev) if isinstance(dev, tuple) else 1
  rows, tokens = int(prod(x_shape[:-2])), int(prod(x_shape)) // in_features
  out_f, in_f = out_features // groups, x_shard[-1]
  splits = in_features // in_f
  local_out = out_f // (ndev if ndev > 1 and w_axis == 0 and groups == 1 else 1)
  if (w_axis == 1) != (splits > 1) or (groups > 1 and (w_axis, x_axis) not in ((None, None), (0, len(x_shape) - 2))): return None
  local_grp = groups // (ndev if ndev > 1 and w_axis == 0 else 1) if groups > 1 else 1
  cdna_grp = (groups > 1 and target[0] == 9 and 16 <= rows <= 65536 and rows % 16 == 0 and local_out % 16 == 0 and in_f % 256 == 0
              and ggml_type in (8, 12, 13, 14, 16, 19) and local_grp <= 64)
  grp_sh = cdna_grp and x_axis is not None
  sh_rng = UOp.range(ndev, 0, AxisType.DEVICE) if grp_sh else None
  if grp_sh:
    assert sh_rng is not None and x_axis is not None
    x_in = Tensor(xp.uop._shard(x_axis, sh_rng).reshape((rows * local_grp, in_f)).unshard(0, sh_rng))
  elif groups > 1:
    x_in = (xp if cdna_grp or rows == 1 else xp.reshape(rows, groups, -1).permute(1, 0, 2)).reshape(groups * rows, in_features)
  else: x_in = xp
  out_axis = 0 if groups > 1 and x_axis is not None else None if w_axis is None else 1 - w_axis
  raw_bytes = int(prod(int(d) for d in packed.uop.max_shard_shape))
  m_fp8 = rows if groups > 1 else tokens
  use_fp8 = (target[0] == 9 and ggml_type in (8, 13, 14) and in_f % 256 == 0 and local_out >= 512 and local_out % 64 == 0
             and 128 <= m_fp8 <= 65536 and m_fp8 % 64 == 0 and (groups == 1 or cdna_grp))
  out_shape = _shard_shape((splits * tokens, out_f), out_axis, ndev)
  sym_t = x.ndim == (4 if groups > 1 else 3) and x_shape[0] == 1 and isinstance(x.shape[1], UOp) and (groups > 1 or out_shape[0] == tokens)
  vt: int|UOp = x.shape[1] if sym_t else (rows if groups > 1 else out_shape[0])
  if use_fp8:
    x_f32 = x_in.float().contiguous() if grp_sh else x_in.float().contiguous().reshape(tokens, in_features)
    w256_128, w256_160 = local_grp * (m_fp8 // 256) * ceildiv(local_out, 128), local_grp * (m_fp8 // 256) * ceildiv(local_out, 160)
    w128_128, n_kb, sk = local_grp * (m_fp8 // 128) * ceildiv(local_out, 128), in_f // 128, 1
    if m_fp8 >= 256 and local_out % 160 == 0 and 200 <= w256_160 <= 304 < w256_128: wm, tm, tn = 4, 4, 5
    elif m_fp8 >= 256 and w256_128 >= 384: wm, tm, tn = 4, 4, 4
    elif w128_128 >= 150: wm, tm, tn = (4, 2, 4) if (w128_128 < 256 and ggml_type != 8) else (2, 4, 4)
    elif n_kb >= 32 and n_kb % 4 == 0 and w128_128 * 4 <= 304: wm, tm, tn, sk = 4, 2, 4, 4
    else: wm, tm, tn = 2, 2, 2
    out = _run_kernel("cdna_gemm_fp8", out_shape, dev, packed, x_f32, vt, axis=out_axis, qtype=ggml_type, m_tok=m_fp8,
                      out_features=local_out, in_features=in_f, raw_bytes=raw_bytes, groups=local_grp, wm=wm, tm=tm, tn=tn, sk=sk)
  elif (groups == 1 and tokens % 16 == 0 and local_out % 16 == 0) or cdna_grp:
    arch = "cdna" if target[0] == 9 else "rdna4" if target[0] == 12 else "rdna3"
    x_f16 = x_in.half().contiguous().reshape(out_shape[0], in_f) if x_axis is None and groups == 1 else x_in.half().contiguous()
    m_eff = rows if groups > 1 else out_shape[0]
    mt = 8 if m_eff % 128 == 0 and m_eff >= 256 else 4 if m_eff % 64 == 0 else 2 if m_eff % 32 == 0 else 1
    out = _run_kernel(f"{arch}_gemm_f16", out_shape, dev, packed, x_f16, _iq_lut(ggml_type, dev), vt,
                      axis=out_axis, qtype=ggml_type, m_blks=m_eff // (mt * 16), m_tiles=mt, out_features=local_out, in_features=in_f,
                      raw_bytes=raw_bytes, **({"groups": local_grp} if arch == "cdna" else {}))
  else:
    x_tokens = int(prod(x_shard[:-1]))
    x_flat = x_in.float().contiguous().reshape(x_tokens, in_f) if x_in.uop.axis is None else x_in.float().contiguous()
    out = _run_kernel("amd_gemv_quant_f32", out_shape, dev, packed, x_flat,
                      (lut := _iq_lut(ggml_type, dev)).bitcast(dtypes.int32), lut, axis=out_axis, qtype=ggml_type,
                      tokens=x_tokens, x_rows=x_tokens, out_features=local_out, in_features=in_f, raw_bytes=raw_bytes,
                      group_rows=rows if groups > 1 else 0, use_sel=0, x_share=1, ndev=1,
                      arch=target[0] if isinstance(x.numel(), int) else 0, num_experts=0)
  if out is None: return None
  if splits > 1: out = out.reshape(splits, tokens, out_f).sum(0)
  if grp_sh:
    assert sh_rng is not None and x_axis is not None
    out = Tensor(out.uop._shard(0, sh_rng).reshape((*x_shape[:-2], local_grp, out_f)).unshard(x_axis, sh_rng))
  else:
    if groups > 1 and rows > 1 and not cdna_grp: out = out.reshape(groups, rows, out_f).permute(1, 0, 2)
    out = out.reshape(*x_shape[:-1], out_f)
  if not isinstance(x.numel(), int): out = out.shrink(tuple((0, s) for s in (*x.shape[:-1], out_f)))
  return out if bias is None else out + (bias.reshape(groups, -1) if groups > 1 else bias)

def linear_dense(weight:Tensor, x:Tensor, *, bias:Tensor|None=None) -> Tensor|None:
  if (target := amd_target(weight.device)) is None: return None
  out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
  if in_features % 32 != 0: return None
  tokens = int(prod(int(d) for d in x.max_shape[:-1]))
  if tokens >= 16:
    if target[0] != 9 or tokens % 16 != 0 or tokens > 65536: return None
  elif not isinstance(x.numel(), int): return None
  ok, w = (dtypes.float16, dtypes.bfloat16, dtypes.float32), _unview_float(weight)
  cast_src = (_is_buf_cast(w.uop, dtypes.bfloat16)
              or (_is_buf_cast(w.uop, dtypes.float32) and (tokens >= 16 or out_features * in_features >= 65536)))
  if not cast_src and (w.uop.op is Ops.CAST or w.uop.contiguous_view() is None): return None
  if w.uop.axis is not None or x.uop.axis is not None or w.dtype not in ok or x.dtype not in ok: return None
  if tokens >= 16 and w.dtype != dtypes.float16: return None
  if bias is not None and (bias.uop.axis is not None or bias.dtype not in ok): return None
  xp, out_dt = x.pad_to(x.max_shape), least_upper_dtype(w.dtype, x.dtype)
  xi = _unview_float(xp).float().contiguous().reshape(tokens, in_features)
  if tokens >= 16:
    vt = x.shape[1] if (x.ndim == 3 and int(x.max_shape[0]) == 1 and isinstance(x.shape[1], UOp)) else tokens
    out = _run_kernel("cdna_dense_f16_gemm", (tokens, out_features), w.device, w.contiguous(), xi, vt, M=tokens, N=out_features, K=in_features)
  else:
    w_in = Tensor(w.uop.src[0]).reshape(w.shape).contiguous() if cast_src else w.contiguous()
    vc = 4 if in_features % 128 == 0 else 1
    out = _run_kernel(f"amd_gemv_{w_in.dtype.name}_f32", (tokens, out_features), w_in.device, w_in, xi,
                      tokens=tokens, out_features=out_features, in_blks=in_features // (32 * vc), val_chunk=vc, arch=target[0])
  if out is None: return None
  out = (out if bias is None else out + _unview_float(bias).float()).cast(out_dt).reshape(*xp.shape[:-1], out_features)
  return out if isinstance(x.numel(), int) else out.shrink(tuple((0, s) for s in (*x.shape[:-1], out_features)))

def expert_moe(packed:Tensor, weight:Tensor, sel:Tensor, x:Tensor, ggml_type:int) -> Tensor|None:
  if ggml_type not in QUANT_SIZES or (target := amd_target(weight.device)) is None: return None
  T, in_features = sel.shape[1], int(weight.shape[2])
  sel_p, x_p = (sel, x) if isinstance(T, int) else (sel.pad_to(sel.max_shape, value=-1), x.pad_to(x.max_shape))
  (B, Tm, slots), dev, w_axis = (int(s) for s in sel_p.shape[-3:]), packed.device, weight.uop.axis
  local_in, x_slots = int(x_p.uop.max_shard_shape[-1]), int(x_p.shape[-2])
  local_out, global_out = int(weight.uop.max_shard_shape[1]), int(weight.shape[1])
  ndev, splits = int(weight.shape[0]) // int(weight.uop.shard_shape[0]), in_features // local_in
  if (w_axis == 2) != (splits > 1) or x_slots not in (1, slots): return None
  x_rows, raw_bytes = B * Tm * x_slots, int(prod(int(d) for d in packed.uop.max_shard_shape))
  x_flat = x_p.float().contiguous().reshape(x_rows, local_in) if x_p.uop.axis is None else x_p.float().contiguous()
  out_axis = 0 if w_axis == 2 else w_axis
  out_shape = _shard_shape((splits * ndev * B * Tm * slots, global_out), out_axis,
                           ndev if w_axis == 0 else splits if w_axis == 2 else (global_out // local_out))
  out = _run_kernel("amd_gemv_quant_f32", out_shape, dev, packed, x_flat, sel_p.cast(dtypes.int32).flatten(),
                    _iq_lut(ggml_type, dev), axis=out_axis, qtype=ggml_type, tokens=B * Tm * slots, x_rows=x_rows,
                    out_features=local_out, in_features=local_in, raw_bytes=raw_bytes, group_rows=0, use_sel=1, x_share=slots // x_slots,
                    ndev=ndev, arch=target[0], num_experts=int(weight.shape[0]))
  if out is None: return None
  out = (out.reshape(splits, B, Tm, slots, global_out).sum(0) if splits > 1 else
         out.reshape((ndev, B, Tm, slots, global_out) if ndev > 1 else (B, Tm, slots, global_out)))
  return out if isinstance(T, int) else out[..., :T, :, :]

def topk_indices(x:Tensor, k:int) -> Tensor|None:
  if not ((tgt := amd_target(x.device)) and x.ndim >= 2 and x.uop.axis is None and x.max_shape[-1] > 16 and k <= 4096): return None
  ms, M = tuple(int(s) for s in x.max_shape), x.shape[-1]
  idx = _run_kernel("amd_indexer_topk", (*ms[:-1], k), x.device, x.pad_to(ms, value=-math.inf).float().contiguous(),
                    M if isinstance(M, UOp) and M.is_bound_var else ms[-1], dtype=dtypes.int32,
                    rows=prod(ms[:-1]), N=ms[-1], k=k, arch=tgt[0])
  return None if idx is None else idx.shrink(tuple((0, s) for s in (*x.shape[:-1], k)))

def argmax(x:Tensor, keepdim:bool=False) -> Tensor|None:
  if not (amd_target(x.device) and x.dtype == dtypes.float32 and x.uop.axis is None and isinstance(x.numel(), int)
          and 1 <= (b := int(prod(x.shape[:-1]))) <= 64 and (v := int(x.shape[-1])) <= (1 << 20)): return None
  o = _run_kernel("amd_argmax", (b, 1), x.device, x.contiguous().reshape(b, v), dtype=dtypes.int32, batch=b, vocab=v)
  return None if o is None else o.reshape(*x.shape[:-1], *((1,) if keepdim else ()))

def attn_res_mix(xs:Tensor, weight:Tensor, *, normed:bool, norm_eps:float) -> Tensor|None:
  if not ((target := amd_target(xs.device)) is not None and xs.dtype == dtypes.float32 and xs.uop.axis is None
          and (w := weight.uop).axis is None and int(xs.shape[-1]) % 4 == 0 and int(xs.shape[2]) <= 16
          and (Q := int(weight.shape[0]) if weight.ndim > 1 else 1) <= 16): return None
  B, Tm, N, D = map(int, (xp := xs.pad_to(xs.max_shape)).shape)
  rw = int(w.op is Ops.CAST and w.dtype == dtypes.half and w.src[0].dtype == dtypes.float and w.src[0].contiguous_view() is not None)
  out = _run_kernel("amd_attn_res_mix", (B*Tm, Q, D), xs.device, xp.reshape(B*Tm, N, D).contiguous(),
                    (Tensor(w.src[0]) if rw else weight.float()).reshape(Q, D).contiguous(), tokens=B*Tm, n_streams=N, n_queries=Q,
                    features=D, normed=int(normed), round_w=rw, norm_eps=float(norm_eps), arch=target[0])
  return None if out is None else out.reshape(B, Tm, *weight.shape).shrink_to(*xs.shape[:2], *weight.shape)

def hc_coeffs(xs:Tensor, fn:Callable[[Tensor], Tensor], base:Tensor, scale:Tensor, *, count:int, iters:int,
              eps:float, norm_eps:float) -> tuple[Tensor, Tensor, Tensor]|None:
  if (target := amd_target(xs.device)) is None or xs.dtype != dtypes.float32 or xs.uop.axis is not None or count != 4: return None
  flat = xs.flatten(2)
  flat_pad = flat.pad_to(flat.max_shape).reshape(-1, flat.shape[-1])
  tokens, features = int(flat_pad.shape[0]), int(flat_pad.shape[-1])
  if features % 32 != 0: return None
  coeffs = _run_kernel("amd_hc_coeffs", (tokens, 24), xs.device,
                       fn(flat_pad).float().contiguous(), flat_pad.float().contiguous(), base.float().contiguous(), scale.float().contiguous(),
                       tokens=tokens, features=features, iters=iters, eps=float(eps), norm_eps=float(norm_eps), arch=target[0])
  if coeffs is None: return None
  coeffs = coeffs.reshape(*flat.max_shape[:-1], -1).shrink_to(*flat.shape[:-1], None)
  return coeffs[..., :count], coeffs[..., count:2*count], coeffs[..., 2*count:].reshape(*flat.shape[:-1], count, count)

def loop_ctrl(msgs:Tensor, h:Tensor, w_down:Tensor, w_forget:Tensor, w_gain:Tensor, i:int) -> Tensor|None:
  if not ((target := amd_target(h.device)) is not None and h.dtype == msgs.dtype == dtypes.float32 and h.uop.axis is None
          and (D := msgs.max_shape[-1]) % 4 == 0 and (R := int(w_down.shape[0])) % 4 == 0): return None
  (B, Tm, ms, _), (hs, ho), w0 = msgs.max_shape, ((h.max_shape[2], i) if h.ndim == 4 else (1, 0)), w_down.uop
  rw = int(w0.op is Ops.CAST and w0.dtype == dtypes.half and w0.src[0].dtype == dtypes.float and w0.src[0].contiguous_view() is not None)
  ws = [(Tensor(w.uop.src[0]) if rw else w.float()).contiguous() for w in (w_down, w_forget, w_gain)]
  out = _run_kernel("amd_loop_ctrl", (B*Tm, D), h.device, h.pad_to(h.max_shape).reshape(B*Tm, hs, D).contiguous(),
                    msgs.pad_to(msgs.max_shape).reshape(B*Tm, ms, D).contiguous(), *ws, tokens=B*Tm, features=D,
                    rank=R, h_stride=hs, h_off=ho, m_stride=ms, m_off=i, round_w=rw, arch=target[0])
  return None if out is None else out.reshape(B, Tm, D).shrink_to(*h.shape[:2], D)

def flash_attn(q:Tensor, assigned_kv:Tensor, start_pos:tuple[int|UOp, ...], *, sw:int, causal:bool, ring:int) -> Tensor|None:
  if not (len(start_pos) == 1 and (target := amd_target(q.device)) is not None): return None
  kv, T_real, sp = assigned_kv.transpose(0, 1), q.shape[2], start_pos[0]
  q_in = (q if not isinstance(T_real, UOp) else q.pad_to((*q.shape[:2], q.max_shape[2], q.shape[3]))).half()
  q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
  sh_b, sh_h, sh_m, D = q_shard
  _, _, sh_hkv, N_phys, _ = (int(d) for d in kv.uop.max_shard_shape)
  q_axis, valid_kv_offset, attn = q_in.uop.axis, T_real if isinstance(T_real, int) else 0, None
  if (((resolve(T_real == 1, False) and sh_m == 1) if causal else (isinstance(T_real, int) and sh_m <= 256))
      and D % 64 == 0 and 1 <= D <= 512 and 1 <= (group := sh_h // sh_hkv) <= 16 and N_phys % 64 == 0):
    sw_eff = sw + sh_m - 1 if sw and not causal else sw
    c = min(max(1, max(8, 64 // (sh_b * sh_hkv)) // sh_m), 64, ceildiv(sw_eff, 256) if sw_eff else ceildiv(N_phys, 64))
    attn = _run_kernel("amd_flash_decode", q_shard, q_in.device, q_in, kv, sp, axis=q_axis, B=sh_b, H_KV=sh_hkv, G=group, d_blks=D // 64,
                       n_blks=N_phys // 64, C=c, arch=target[0], valid_kv_offset=1 if causal else sh_m, window=sw_eff, T=sh_m,
                       causal=int(causal), ring=int(ring > 0))
  elif causal and target[0] != 9 and D % 64 == 0 and 1 <= D <= 512 and N_phys % 32 == 0 and (q_t := int(q_in.shape[2])) % 32 == 0 and sw <= 65536:
    attn = _run_kernel(f"{'rdna4' if target[0] == 12 else 'rdna3'}_flash_attn", q_shard, q_in.device, q_in, kv, sp,
                       T_real if isinstance(T_real, UOp) else q_t, axis=q_axis, B=sh_b, H=sh_h, H_KV=sh_hkv, m_blks=q_t // 32,
                       d_blks=D // 64, n_blks=N_phys // 32, valid_kv_offset=valid_kv_offset, q_start_from_end=0 if isinstance(T_real, UOp) else 1,
                       window=sw, ring=int(ring > 0), extent=0)
  return None if attn is None else (attn if not isinstance(T_real, UOp) else attn[:, :, :T_real])

def rel_flash_attn(q:Tensor, ckv:Tensor, rel:Tensor, sink:Tensor, sp:int|UOp, T:int|UOp, *, window:int, ring:int) -> Tensor|None:
  if (target := amd_target(q.device)) is None or not isinstance(B := q.shape[0], int): return None
  H, D, Hkv, N, T_pad = int(q.shape[2]), int(q.shape[3]), int(ckv.shape[2]), int(ckv.shape[3]), rel.max_shape[2]
  if not (B <= 64 and T_pad <= 256 and D % 64 == 0 and D <= 512 and H // Hkv <= 8 and N % 64 == 0
          and rel.shape[-1] <= 65536 and all(t.uop.axis is None for t in (q, rel, ckv, sink))): return None
  q_in, rel_in = q.transpose(1, 2).pad_to((B, H, T_pad, D)).half(), rel.pad_to((B, H, T_pad, rel.shape[-1]))
  sink_in = sink.reshape(B, H, T).pad_to((B, H, T_pad))
  if target[0] != 9 and T_pad % 32 == 0 and D <= 256:
    attn = _run_kernel(f"{'rdna4' if target[0] == 12 else 'rdna3'}_flash_attn", (B, H, T_pad, D), q.device, q_in, ckv.transpose(0, 1),
                       sp, T, rel_in, sink_in, B=B, H=H, H_KV=Hkv, m_blks=T_pad // 32, d_blks=D // 64, n_blks=N // 32,
                       valid_kv_offset=0, q_start_from_end=0, window=window, ring=int(ring > 0), extent=int(rel.shape[-1]))
  else:
    attn = _run_kernel("amd_flash_decode_rel", (B, H, T_pad, D), q.device, q_in, ckv.transpose(0, 1), rel_in, sink_in, sp, T,
                       B=B, H_KV=Hkv, G=H // Hkv, d_blks=D // 64, n_blks=N // 64, arch=target[0],
                       C=min(max(1, max(8, 64 // (B * Hkv)) // T_pad), 64, ceildiv(window, 256) if window and T_pad > 1 else ceildiv(N, 64)),
                       valid_kv_offset=1, window=window, extent=int(rel.shape[-1]), T=T_pad, ring=int(ring > 0))
  return None if attn is None else attn[:, :, :T]

def gated_delta(q:Tensor, k:Tensor, v:Tensor, beta:Tensor, alpha:Tensor, state_dep:Tensor, pos:int|UOp, T:int|UOp) -> Tensor|None:
  if q.uop.axis is not None or state_dep.uop.axis is not None or (target := amd_target(q.device)) is None: return None
  B, heads, T_pad, head_k_dim, head_v_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]), int(v.shape[3])
  if not (head_k_dim % 32 == 0 and 32 <= head_k_dim <= 256 and head_v_dim % 4 == 0): return None
  alpha_k = head_k_dim if (alpha.ndim == 4 and int(alpha.shape[-1]) == head_k_dim) else 1
  alpha_in = alpha.contiguous().reshape(B, heads, T_pad, alpha_k)
  return _run_kernel("amd_gated_delta", (B, heads, T_pad, head_v_dim), q.device,
                     q.contiguous(), k.contiguous(), v.contiguous(), beta.contiguous(), alpha_in, state_dep, pos, T,
                     batch=B, heads=heads, tokens=T_pad, v_tiles=head_v_dim // 4,
                     k_blks=head_k_dim // 32, alpha_k=alpha_k, arch=target[0])

def compressed_attn(q_b:Tensor, kw:Tensor, kp:Tensor|None, mask:Tensor|None, sinks:Tensor, freqs:Tensor,
                    pos:int|UOp, *, sw:int, ratio:int, rope_dim:int) -> Tensor|None:
  if ((tgt := amd_target(q_b.device)) is None or tgt[0] != 9 or q_b.uop.axis not in (None, 2)
      or any(t is not None and t.uop.axis is not None for t in (kw, kp, mask, sinks, freqs))): return None
  B, T, H, D, T_pad = int(q_b.shape[0]), q_b.shape[1], int(q_b.shape[2]), int(q_b.shape[3]), int(q_b.max_shape[1])
  q_axis, H_local = q_b.uop.axis, int(q_b.uop.max_shard_shape[2])
  ndev = H // H_local
  if not (1 <= B <= 64 and T_pad <= 4096 and 16 <= H_local <= 256 and H_local % 16 == 0 and 64 <= D <= 1024 and D % 64 == 0
          and 0 <= rope_dim <= min(D, 256) and rope_dim % 4 == 0 and 1 <= sw <= 4096 and 0 <= ratio <= 128
          and 1 <= int(kw.shape[1]) <= (1 << 20) and 1 <= int(freqs.shape[0]) <= (1 << 20)
          and int(freqs.shape[1]) == max(rope_dim, 2)): return None
  if ratio > 0 and mask is not None and mask.dtype != dtypes.int32: return None
  use_idx = ratio > 0 and mask is not None
  kp_in = kw if kp is None else (kp if kp.dtype == dtypes.half and kp.uop.has_buffer_identity(after_ok=True) else kp.half().contiguous())
  if not (1 <= int(kp_in.shape[1]) <= (1 << 20)): return None
  if use_idx:
    assert mask is not None
    p_idx = mask.reshape(B, mask.shape[2], mask.shape[3]) if int(mask.shape[1]) == 1 else mask[:, 0]
    p_in = p_idx.pad_to(p_idx.max_shape, value=-1).contiguous()
  else: p_in = Tensor.zeros(B, T_pad, 1, dtype=dtypes.int32, device=q_b.device)
  if not (1 <= int(p_in.shape[-1]) <= 4096): return None
  if T_pad == 1: C = 4 if ratio == 0 else (32 if H_local <= 16 else 16)
  else: C = 4 if T_pad <= 4 else 1
  vt = T if isinstance(T, UOp) else T_pad
  q_in = q_b.pad_to(q_b.max_shape).float().contiguous()
  sinks_in = Tensor(sinks.uop.src[0]).reshape(sinks.shape).contiguous() if _is_buf_cast(sinks.uop, dtypes.float32) else sinks.float().contiguous()
  o = _run_kernel("cdna_compressed_attn", (B, T_pad, H_local, D), q_b.device, q_in, kw, kp_in, p_in,
                  sinks_in, freqs.float().contiguous(), pos, vt, axis=q_axis, B=B, H=H_local, T=T_pad, D=D, S=sw, S_win=int(kw.shape[1]),
                  P=int(kp_in.shape[1]), K_sel=int(p_in.shape[-1]), ratio=ratio, use_idx=int(use_idx), C=C,
                  F_len=int(freqs.shape[0]), rope_dim=rope_dim, ndev=ndev)
  return None if o is None else o[:, :T, :, :]

def _pack_cdna_mask(picked:Tensor, cand:Tensor) -> Tensor:
  w = max(int(picked.shape[-1]), int(cand.shape[-1]))
  return picked.pad((0, w - int(picked.shape[-1])), value=-1).cat(cand.pad((0, w - int(cand.shape[-1])), value=-1), dim=1).contiguous()

def indexer_topk(iq:Tensor, index_k:Tensor, w_proj:Tensor, pos:int|UOp, *, ratio:int, k_sel:int,
                 prev_mask:Tensor|None=None, cand_top_k:int=0, cand_bs:int=0, produce_cand:bool=False) -> Tensor|None:
  if (tgt := amd_target(iq.device)) is None or tgt[0] != 9 or iq.uop.axis is not None or index_k.uop.axis is not None: return None
  B, T, H, D = int(iq.shape[0]), iq.shape[1], int(iq.shape[2]), int(iq.shape[3])
  T_pad, P_idx = int(iq.max_shape[1]), int(index_k.shape[1])
  if not (1 <= B <= 64 and 1 <= T_pad <= 4096 and B * T_pad <= 65536 and 16 < P_idx <= (1 << 20)
          and 16 <= H <= 128 and H % 16 == 0 and 16 <= D <= 512 and D % 16 == 0
          and 1 <= ratio <= 128 and 1 <= k_sel <= 4096
          and (cand_top_k == 0 or (1 <= cand_top_k <= 4096 and 1 <= cand_bs <= 128))): return None
  if prev_mask is not None and prev_mask.dtype != dtypes.int32: return None
  cand_idx = (prev_mask[:, 1:, :, :cand_top_k] if not produce_cand and cand_top_k > 0 and prev_mask is not None
              and int(prev_mask.shape[1]) == 2 else None)
  ik_in = index_k if index_k.dtype == dtypes.half and index_k.uop.has_buffer_identity(after_ok=True) else index_k.half().contiguous()
  uc = int(cand_idx is not None)
  cbs = cand_bs if uc else 1
  if cand_idx is not None: c_pad = (cs := cand_idx.squeeze(1)).pad_to(cs.max_shape, value=-1).contiguous()
  else: c_pad = Tensor.zeros(B, T_pad, 1, dtype=dtypes.int32, device=iq.device)
  K_c, N_out = int(c_pad.shape[-1]), (int(c_pad.shape[-1]) * cbs if uc else P_idx)
  vt = T if isinstance(T, UOp) else T_pad
  iq_in, wp_in = iq.pad_to(iq.max_shape).half().contiguous(), w_proj.pad_to(w_proj.max_shape).float().contiguous()
  sc_k = _run_kernel("cdna_indexer_score", (B, T_pad, N_out), iq.device, iq_in, ik_in, wp_in, c_pad, pos, vt,
                     B=B, T=T_pad, P=P_idx, H=H, D=D, ratio=ratio, N_out=N_out, K_c=K_c, use_cand=uc, cand_bs=cbs)
  if sc_k is None: return None
  p_idx = _run_kernel("amd_indexer_topk", (B * T_pad, k_sel), iq.device, sc_k.reshape(B * T_pad, N_out),
                      N_out, dtype=dtypes.int32, rows=B * T_pad, N=N_out, k=k_sel, arch=9)
  if p_idx is None: return None
  if cand_idx is not None:
    j = p_idx.reshape(B, T_pad, k_sel)
    blk = c_pad.gather(-1, (j // cbs).clamp(min_=0))
    picked = (j >= 0).where(blk * cbs + (j % cbs), -1).unsqueeze(1)[:, :, :T, :]
    return _pack_cdna_mask(picked, cand_idx)
  picked = p_idx.reshape(B, 1, T_pad, k_sel)[:, :, :T, :]
  if produce_cand and cand_top_k > 0 and (n_blks := ceildiv(P_idx, cand_bs)) > cand_top_k:
    blocks = sc_k.pad((0, -P_idx % cand_bs), value=-math.inf).reshape(B, T_pad, n_blks, cand_bs).max(-1)
    q_pos = Tensor(pos) + Tensor.arange(T_pad).reshape(1, T_pad, 1)
    blocks = (Tensor.arange(n_blks) == ((q_pos + 1) // ratio - 1) // cand_bs).where(math.inf, blocks)
    c_idx = _run_kernel("amd_indexer_topk", (B * T_pad, cand_top_k), iq.device, blocks.reshape(B * T_pad, n_blks).contiguous(),
                        n_blks, dtype=dtypes.int32, rows=B * T_pad, N=n_blks, k=cand_top_k, arch=9)
    if c_idx is not None: return _pack_cdna_mask(picked, c_idx.reshape(B, 1, T_pad, cand_top_k)[:, :, :T, :])
  return picked.contiguous()
