from __future__ import annotations
import functools, math, pathlib
from collections.abc import Callable
from dataclasses import replace
from tinygrad import Context, Device, Tensor, UOp, dtypes, getenv
from tinygrad.dtype import least_upper_dtype
from tinygrad.helpers import SLOP, ceildiv, prod
from tinygrad.llm.gguf import QUANT_SIZES, find_packed
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import Ops, resolve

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

_IQ_LUTS: dict[tuple[int, str|tuple[str, ...]], Tensor] = {}

@functools.cache
def _iq_lut_uop(t:int, dev:str|tuple[str, ...]) -> UOp:
  if t not in (16, 17, 18, 19, 21, 22): return UOp(Ops.STACK, (UOp.const(0, dtypes.uint32),)).cast(dtypes.uint32).copy_to_device(dev)
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid,2), 17:(g.iq2xs_grid,2), 19:(g.iq1s_grid,2), 22:(g.iq2s_grid,2), 18:(g.iq3xxs_grid,1), 21:(g.iq3s_grid,1)}[t]
  words = tuple((v >> (32*i)) & 0xffffffff for v in grid for i in range(nw))
  return UOp(Ops.STACK, tuple(UOp.const(w, dtypes.uint32) for w in words)).cast(dtypes.uint32).copy_to_device(dev)

def _iq_lut(t:int, dev:str|tuple[str, ...]|None) -> UOp:
  assert dev is not None
  return cached.uop if (cached := _IQ_LUTS.get((t, dev))) is not None else _iq_lut_uop(t, dev)

def _unview_float(t:Tensor) -> Tensor:
  # Widening half/bfloat16 to float32 is exact; preserve casts that round or change values.
  uop = t.uop
  while uop.op is Ops.CAST and uop.dtype == dtypes.float32 and uop.src[0].dtype in (dtypes.half, dtypes.bfloat16): uop = uop.src[0]
  return Tensor(uop).reshape(t.shape)

def _is_contig(u:UOp) -> bool:
  while u.op in (Ops.RESHAPE, Ops.UNSHARD, Ops.MSELECT, Ops.AFTER): u = u.src[0]
  return u.op is Ops.STAGE or u.has_buffer_identity()
def _contig(t:Tensor) -> Tensor: return t if _is_contig(t.uop) else t.contiguous()
def _f32(t:Tensor) -> Tensor: return _contig(t) if t.dtype == dtypes.float32 else t.float().contiguous()
def _pad(t:Tensor, val:int=0) -> Tensor: return t if isinstance(t.numel(), int) else t.pad_to(t.max_shape, value=val)

def linear_quant(packed:Tensor, x:Tensor, ggml_type:int, *, in_features:int, out_features:int, groups:int=1,
                 shard_axis:int|None=None, bias:Tensor|None=None) -> Tensor|None:
  if ggml_type not in QUANT_SIZES or (target := amd_target(packed.device)) is None: return None
  xp = x if isinstance(x.numel(), int) else x.pad_to(x.max_shape)
  dev, x_shape, x_shard = packed.device, tuple(int(d) for d in xp.shape), tuple(int(d) for d in xp.uop.max_shard_shape)
  x_axis, w_axis, ndev = xp.uop.axis, shard_axis, len(dev) if isinstance(dev, tuple) else 1
  rows, tokens = int(prod(x_shape[:-2])), int(prod(x_shape)) // in_features
  out_f, in_f = out_features // groups, x_shard[-1]
  splits = in_features // in_f
  local_out = out_f // (ndev if ndev > 1 and w_axis == 0 and groups == 1 else 1)
  if (w_axis == 1) != (splits > 1) or (groups > 1 and (w_axis, x_axis) not in ((None, None), (0, len(x_shape) - 2))): return None
  x_in = xp.reshape(rows, groups, -1).permute(1, 0, 2).reshape(groups * rows, in_features) if groups > 1 else xp
  out_axis = 0 if groups > 1 and x_axis is not None else None if w_axis is None else 1 - w_axis
  raw_bytes = int(prod(int(d) for d in packed.uop.max_shard_shape))
  if groups == 1 and tokens % 16 == 0 and local_out % 16 == 0:
    arch = "cdna" if target[0] == 9 else "rdna4" if target[0] == 12 else "rdna3"
    out_shape = _shard_shape((splits * tokens, out_f), out_axis, ndev)
    x_f16 = x_in.half().contiguous().reshape(out_shape[0], in_f) if x_axis is None else x_in.half().contiguous()
    mt = 8 if out_shape[0] % 128 == 0 and out_shape[0] >= 256 else 4 if out_shape[0] % 64 == 0 else 2 if out_shape[0] % 32 == 0 else 1
    vt = x.shape[1] if (out_shape[0] == tokens and x.ndim == 3 and x_shape[0] == 1 and isinstance(x.shape[1], UOp)) else out_shape[0]
    out = _run_kernel(f"{arch}_gemm_f16", out_shape, dev, packed, x_f16, _iq_lut(ggml_type, dev), vt,
                      axis=out_axis, qtype=ggml_type, m_blks=out_shape[0] // (mt * 16), m_tiles=mt, out_features=local_out, in_features=in_f,
                      raw_bytes=raw_bytes)
  elif (groups > 1 and target[0] == 9 and 16 <= rows <= 65536 and rows % 16 == 0 and local_out % 16 == 0 and in_f % 256 == 0
        and ggml_type in (13, 14) and (local_groups := groups // (ndev if ndev > 1 and w_axis == 0 else 1)) <= 64):
    out_shape = _shard_shape((splits * tokens, out_f), out_axis, ndev)
    out = _run_kernel("cdna_gemm_grouped", out_shape, dev, packed, x_in.half().contiguous(), _iq_lut(ggml_type, dev),
                      axis=out_axis, qtype=ggml_type, groups=local_groups, m_tok=rows, out_features=local_out, in_features=in_f,
                      raw_bytes=raw_bytes)
  else:
    x_tokens = int(prod(x_shard[:-1]))
    x_flat = x_in.float().contiguous().reshape(x_tokens, in_f) if x_in.uop.axis is None else x_in.float().contiguous()
    out = _run_kernel("amd_gemv_quant_f32", _shard_shape((splits * tokens, out_f), out_axis, ndev), dev, packed, x_flat,
                      (lut := _iq_lut(ggml_type, dev)).bitcast(dtypes.int32), lut, axis=out_axis, qtype=ggml_type,
                      tokens=x_tokens, x_rows=x_tokens, out_features=local_out, in_features=in_f, raw_bytes=raw_bytes,
                      group_rows=rows if groups > 1 else 0, use_sel=0, x_share=1, ndev=1,
                      arch=target[0] if isinstance(x.numel(), int) else 0, num_experts=0)
  if out is None: return None
  if splits > 1: out = out.reshape(splits, tokens, out_f).sum(0)
  if groups > 1: out = out.reshape(groups, rows, out_f).permute(1, 0, 2)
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
  if (w := _unview_float(weight)).uop.op is Ops.CAST or w.uop.contiguous_view() is None: return None
  ok = (dtypes.float16, dtypes.bfloat16, dtypes.float32)
  if w.uop.axis is not None or x.uop.axis is not None or w.dtype not in ok or x.dtype not in ok: return None
  if tokens >= 16 and w.dtype != dtypes.float16: return None
  if bias is not None and (bias.uop.axis is not None or bias.dtype not in ok): return None
  xp, out_dt = _pad(x), least_upper_dtype(w.dtype, x.dtype)
  w, xi = w.contiguous(), _f32(_unview_float(xp)).reshape(tokens, in_features)
  if tokens >= 16:
    out = _run_kernel("cdna_dense_f16_gemm", (tokens, out_features), w.device, w, xi, M=tokens, N=out_features, K=in_features)
  else:
    vc = 4 if in_features % 128 == 0 else 1
    out = _run_kernel(f"amd_gemv_{w.dtype.name}_f32", (tokens, out_features), w.device, w, xi,
                      tokens=tokens, out_features=out_features, in_blks=in_features // (32 * vc), val_chunk=vc, arch=target[0])
  if out is None: return None
  out = (out if bias is None else out + _unview_float(bias).float()).cast(out_dt).reshape(*xp.shape[:-1], out_features)
  return out.shrink_to(*x.shape[:-1], out_features)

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

def topk_mask(x:Tensor, k:int) -> Tensor|None:
  if not ((tgt := amd_target(x.device)) and x.ndim >= 2 and x.uop.axis is None and x.max_shape[-1] > 16 and k <= 4096): return None
  ms, M = tuple(int(s) for s in x.max_shape), x.shape[-1]
  idx = _run_kernel("amd_indexer_topk", (*ms[:-1], k), x.device, x.pad_to(ms, value=-math.inf).float().contiguous(),
                    M if isinstance(M, UOp) and M.is_bound_var else ms[-1], dtype=dtypes.int32,
                    rows=prod(ms[:-1]), N=ms[-1], k=k, arch=tgt[0])
  if idx is None: return None
  idx = idx.shrink(tuple((0, s) for s in (*x.shape[:-1], k)))
  return x.zeros_like(dtype=dtypes.bool).pad(((0, 0),) * (x.ndim - 1) + ((0, 1),)).scatter(-1, (idx >= 0).where(idx, M), True)[..., :M]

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
  coeffs = _run_kernel("amd_hc_coeffs", (tokens, 24), xs.device, _f32(fn(flat_pad)), _f32(flat_pad), _f32(base), _f32(scale),
                       tokens=tokens, features=features, iters=iters, eps=float(eps), norm_eps=float(norm_eps), arch=target[0])
  if coeffs is None: return None
  coeffs = coeffs.reshape(*flat.max_shape[:-1], -1).shrink_to(*flat.shape[:-1], None)
  return coeffs[..., :count], coeffs[..., count:2*count], coeffs[..., 2*count:].reshape(*flat.shape[:-1], count, count)

def hc_post_mix(xs:Tensor, out:Tensor, post:Tensor, comb:Tensor) -> Tensor|None:
  if amd_target(xs.device) is None: return None
  c, D = int(xs.shape[2]), int(xs.shape[-1])
  if (c != 4 or not 64 <= D <= 65536 or D % 4 != 0 or xs.dtype != dtypes.float32 or out.dtype != dtypes.float32
      or xs.uop.axis is not None or out.uop.axis is not None or post.uop.axis is not None or comb.uop.axis is not None): return None
  xs_pad = _pad(xs)
  tokens = int(prod(xs_pad.shape[:2]))
  if tokens > 65536: return None
  c_uop = post.uop.base
  if not (c_uop is comb.uop.base and c_uop.op is Ops.AFTER and c_uop.shape == (tokens, 24)): return None
  out_pad = out.pad_to((*xs_pad.shape[:2], D)).reshape(tokens, D).contiguous()
  mixed = _run_kernel("amd_hc_post_mix", (tokens, c, D), xs.device, _contig(xs_pad.reshape(tokens, c, D)), out_pad, c_uop, tokens=tokens, D=D)
  return None if mixed is None else mixed.reshape(*xs_pad.shape[:2], c, D).shrink_to(*xs.shape)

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
  if not ((not sw or not causal) and len(start_pos) == 1 and (target := amd_target(q.device)) is not None): return None
  kv, T_real, sp = assigned_kv.transpose(0, 1), q.shape[2], start_pos[0]
  q_in = (q if not isinstance(T_real, UOp) else q.pad_to((*q.shape[:2], q.max_shape[2], q.shape[3]))).half()
  q_shard = tuple(int(d) for d in q_in.uop.max_shard_shape)
  sh_b, sh_h, sh_m, D = q_shard
  _, _, sh_hkv, N_phys, _ = (int(d) for d in kv.uop.max_shard_shape)
  q_axis, valid_kv_offset, attn = q_in.uop.axis, T_real if isinstance(T_real, int) else 0, None
  if (((resolve(T_real == 1, False) and sh_m == 1) if causal else (isinstance(T_real, int) and sh_m <= 256))
      and D % 64 == 0 and 1 <= D <= 512 and 1 <= (group := sh_h // sh_hkv) <= 8 and N_phys % 64 == 0):
    sw_eff = sw + sh_m - 1 if sw and not causal else sw
    c = min(max(1, max(8, 64 // (sh_b * sh_hkv)) // sh_m), 64, ceildiv(sw_eff, 256) if sw_eff and sh_m > 1 else ceildiv(N_phys, 64))
    attn = _run_kernel("amd_flash_decode", q_shard, q_in.device, q_in, kv, sp, axis=q_axis, B=sh_b, H_KV=sh_hkv, G=group, d_blks=D // 64,
                       n_blks=N_phys // 64, C=c, arch=target[0], valid_kv_offset=1 if causal else sh_m, window=sw_eff, T=sh_m,
                       causal=int(causal), ring=int(ring > 0))
  elif causal and target[0] != 9 and D % 64 == 0 and 1 <= D <= 512 and N_phys % 32 == 0 and (q_t := int(q_in.shape[2])) % 32 == 0:
    attn = _run_kernel(f"{'rdna4' if target[0] == 12 else 'rdna3'}_flash_attn", q_shard, q_in.device, q_in, kv, sp,
                       T_real if isinstance(T_real, UOp) else q_t, axis=q_axis, B=sh_b, H=sh_h, H_KV=sh_hkv, m_blks=q_t // 32,
                       d_blks=D // 64, n_blks=N_phys // 32, valid_kv_offset=valid_kv_offset, q_start_from_end=0 if isinstance(T_real, UOp) else 1,
                       window=0, ring=0, extent=0)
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

def moe_topk(logits:Tensor, bias:Tensor|None, *, gating:int, normalize_topk:bool, k:int, scale:float) -> tuple[Tensor, Tensor]|None:
  if (amd_target(logits.device) is None or logits.dtype != dtypes.float32 or logits.uop.axis is not None
      or (bias is not None and bias.uop.axis is not None)): return None
  E = int(logits.shape[-1])
  if E > 512 or k > 16: return None
  lp = _pad(logits)
  tok_r = int(prod(lp.shape[:-1]))
  if tok_r > 65536: return None
  tk = _run_kernel("amd_moe_topk", (2, tok_r, k), logits.device, _contig(lp).reshape(tok_r, E),
                   _f32(bias) if bias is not None else lp.reshape(-1)[:1],
                   dtype=dtypes.int32, tokens=tok_r, E=E, k=k, gating=gating, has_bias=int(bias is not None),
                   norm_topk=int(normalize_topk), scale=float(scale))
  if tk is None: return None
  return (tk[0].bitcast(dtypes.float32).reshape(*lp.shape[:-1], k).shrink_to(*logits.shape[:-1], k),
          tk[1].reshape(*lp.shape[:-1], k).shrink_to(*logits.shape[:-1], k))

def gated_proj(g_packed:Tensor, u_packed:Tensor, inp:Tensor, ggml_type:int, *, shape:tuple[int, ...],
               sel:Tensor|None=None, swiglu_limit:float=0.0) -> Tensor|None:
  if (target := amd_target(inp.device)) is None or target[0] != 9: return None
  num_experts, out_features, in_features = (shape[0], shape[1], shape[2]) if len(shape) == 3 else (0, shape[0], shape[1])
  if (inp.uop.axis is not None or (sel is not None and sel.uop.axis is not None)
      or in_features < 256 or in_features % 256 or out_features % 16 or (num_experts and not 1 <= num_experts <= 512)): return None
  inp_p, sel_p = _pad(inp), None if sel is None else _pad(sel, -1)
  x_rows = int(prod(int(s) for s in inp_p.shape[:-1]))
  tok, x_share = (int(prod(int(s) for s in sel_p.shape)), int(sel_p.shape[-1])) if sel_p is not None else (x_rows, 1)
  if not (1 <= x_share <= 16 and tok <= 65536 and x_rows <= 65536): return None
  lut = _iq_lut(ggml_type, g_packed.device)
  sel_arg = sel_p.cast(dtypes.int32).flatten() if sel_p is not None else lut.bitcast(dtypes.int32)
  if tok <= 15:
    if not isinstance(inp.numel(), int) or x_rows > 16 or ggml_type not in (8, 14, 16, 19) or in_features < 512: return None
    ret = _run_kernel("cdna_qgemv_gu", (tok, out_features), g_packed.device, g_packed, _f32(inp_p).reshape(x_rows, in_features),
                      sel_arg, lut, u_packed, qtype=ggml_type, tokens=tok, x_rows=x_rows, out_features=out_features, in_features=in_features,
                      raw_bytes=int(g_packed.numel()), use_sel=int(sel_p is not None), x_share=x_share, num_experts=num_experts,
                      swiglu_limit=float(swiglu_limit))
  elif sel_p is not None and num_experts > 0 and x_rows >= 16 and ggml_type in (8, 16, 19) and out_features % 64 == 0:
    ret = _run_kernel("cdna_moe_mfma_gu", (tok, out_features), g_packed.device, g_packed, _f32(inp_p).reshape(x_rows, in_features),
                      sel_arg, lut, u_packed, qtype=ggml_type, tokens=tok, x_rows=x_rows, out_features=out_features, in_features=in_features,
                      raw_bytes=int(g_packed.numel()), x_share=x_share, num_experts=num_experts, swiglu_limit=float(swiglu_limit))
  else: return None
  if ret is None: return None
  out_shape = (*(sel.shape if sel is not None else inp.shape[:-1]), out_features)
  return ret.reshape(*(sel_p.shape if sel_p is not None else inp_p.shape[:-1]), out_features).shrink_to(*out_shape)

def idx_to_mask(idx:Tensor, n:int, k:int=0, bs:int=1) -> Tensor:
  m, p = ceildiv(n, bs), idx[..., :k] if k else idx
  out = Tensor.zeros(*((1,) * (idx.ndim - 1)), m + 1, dtype=dtypes.bool, device=idx.device).expand(*idx.shape[:-1], m + 1).scatter(
    -1, (p >= 0).where(p, m), True)[..., :m]
  return out.repeat_interleave(bs, dim=-1)[..., :n] if bs > 1 else out

def qkv_norm_rope_cache(x:Tensor, q_fn:Callable[[Tensor], Tensor], q_nw:Tensor|None, kv_fn:Callable[[Tensor], Tensor], kv_nw:Tensor|None,
                        freqs:Tensor, cache_kv:Tensor, pos:int|UOp, *, rope_dim:int, norm_eps:float, kv_eps:float,
                        ring:int=0) -> tuple[Tensor, Tensor]|None:
  if ((tgt := amd_target(x.device)) is None or tgt[0] != 9 or x.uop.axis is not None or norm_eps != kv_eps
      or q_nw is None or kv_nw is None or q_nw.dtype != dtypes.float16 or kv_nw.dtype != dtypes.float16): return None
  B, T, T_pad, D_q, D_kv = int(x.shape[0]), x.shape[1], int(x.max_shape[1]), int(q_nw.shape[0]), int(kv_nw.shape[0])
  if not (B <= 64 and T_pad <= 1024 and 64 <= D_q <= 65536 and D_q % 64 == 0 and 64 <= D_kv <= 65536 and D_kv % 64 == 0
          and 0 <= rope_dim <= min(D_kv, 256) and rope_dim % 4 == 0 and int(cache_kv.shape[1]) <= (1 << 20)): return None
  q_n = _run_kernel("cdna_qkv_norm_rope_cache", (B, T_pad, D_q), x.device,
                    _f32(_pad(q_fn(x))), _contig(q_nw), _f32(_pad(kv_fn(x))), _contig(kv_nw), _f32(freqs), cache_kv, pos,
                    B=B, T=T_pad, D_q=D_q, D_kv=D_kv, F_len=int(freqs.shape[0]), rope_dim=rope_dim,
                    S_win=int(cache_kv.shape[1]), norm_eps=float(norm_eps), ring=int(ring > 0))
  return None if q_n is None else (q_n if isinstance(T, int) else q_n[:, :T], Tensor(cache_kv.uop.after(q_n.uop)))

def _pack_cdna_mask(picked:Tensor, cand:Tensor) -> Tensor:
  w = max(int(picked.shape[-1]), int(cand.shape[-1]))
  return picked.pad((0, w - int(picked.shape[-1])), value=-1).cat(cand.pad((0, w - int(cand.shape[-1])), value=-1), dim=1).contiguous()

def indexer_topk(iq:Tensor, index_k:Tensor, w_proj:Tensor, pos:int|UOp, *, ratio:int, k_sel:int,
                 prev_mask:Tensor|None=None, cand_top_k:int=0, cand_bs:int=0, produce_cand:bool=False) -> Tensor|None:
  if (tgt := amd_target(iq.device)) is None or tgt[0] != 9 or iq.uop.axis is not None or index_k.uop.axis is not None: return None
  B, T, H, D = int(iq.shape[0]), iq.shape[1], int(iq.shape[2]), int(iq.shape[3])
  T_pad, P_idx = int(iq.max_shape[1]), int(index_k.shape[1])
  if not (B <= 64 and T_pad <= 1024 and 16 < P_idx <= (1 << 20) and 16 <= H <= 128 and H % 16 == 0
          and 16 <= D <= 512 and D % 16 == 0 and 1 <= ratio <= 128 and 1 <= k_sel <= 4096
          and (cand_top_k == 0 or (1 <= cand_top_k <= 4096 and 1 <= cand_bs <= 128))): return None
  if prev_mask is not None and prev_mask.dtype != dtypes.int32: return None
  cand_idx = (prev_mask[:, 1:, :, :cand_top_k] if not produce_cand and cand_top_k > 0 and prev_mask is not None
              and int(prev_mask.shape[1]) == 2 else None)
  ik_in = _contig(index_k) if index_k.dtype == dtypes.half else index_k.half().contiguous()
  uc = int(cand_idx is not None)
  cbs = cand_bs if uc else 1
  c_pad = _contig(_pad(cand_idx.squeeze(1), -1)) if cand_idx is not None else Tensor.zeros(B, T_pad, 1, dtype=dtypes.int32, device=iq.device)
  K_c, N_out = int(c_pad.shape[-1]), (int(c_pad.shape[-1]) * cbs if uc else P_idx)
  sc_k = _run_kernel("cdna_indexer_score", (B, T_pad, N_out), iq.device, iq.pad_to((B, T_pad, H, D)).half().contiguous(),
                     ik_in, w_proj.pad_to((B, T_pad, H)).float().contiguous(), c_pad, pos,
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

def compressed_attn(q_b:Tensor, kw:Tensor, kp:Tensor|None, mask:Tensor|None, sinks:Tensor, freqs:Tensor,
                    pos:int|UOp, *, k_sel:int, sw:int, ratio:int, rope_dim:int) -> Tensor|None:
  if (tgt := amd_target(q_b.device)) is None or tgt[0] != 9 or q_b.uop.axis is not None: return None
  B, T, H, D, T_pad = int(q_b.shape[0]), q_b.shape[1], int(q_b.shape[2]), int(q_b.shape[3]), int(q_b.max_shape[1])
  if not (B <= 64 and T_pad <= 1024 and 16 <= H <= 256 and H % 16 == 0 and 64 <= D <= 1024 and D % 64 == 0
          and 0 <= rope_dim <= min(D, 256) and rope_dim % 4 == 0 and 1 <= sw <= 4096 and 0 <= ratio <= 128
          and int(kw.shape[1]) <= (1 << 20)): return None
  if ratio > 0 and mask is not None and mask.dtype != dtypes.int32: return None
  use_idx = ratio > 0 and mask is not None
  kp_in = kw if kp is None else (_contig(kp) if kp.dtype == dtypes.half else kp.half().contiguous())
  if int(kp_in.shape[1]) > (1 << 20): return None
  if use_idx:
    assert mask is not None
    p_idx = mask[:, 0, :, :k_sel] if k_sel and int(mask.shape[-1]) > k_sel else mask[:, 0]
    p_in = _contig(_pad(p_idx, -1))
  else: p_in = Tensor.zeros(B, T_pad, 1, dtype=dtypes.int32, device=q_b.device)
  if int(p_in.shape[-1]) > 4096: return None
  C = (4 if ratio == 0 else 16) if T_pad == 1 else (4 if T_pad <= 4 else 1)
  o = _run_kernel("cdna_compressed_attn", (B, T_pad, H, D), q_b.device, _f32(_pad(q_b)), kw, kp_in, p_in, _f32(sinks), _f32(freqs), pos,
                  B=B, H=H, T=T_pad, D=D, S=sw, S_win=int(kw.shape[1]), P=int(kp_in.shape[1]), K_sel=int(p_in.shape[-1]),
                  ratio=ratio, use_idx=int(use_idx), C=C, F_len=int(freqs.shape[0]), rope_dim=rope_dim)
  return None if o is None else (o if isinstance(T, int) else o[:, :T, :, :])

def eager_gguf_prep(state_dict:dict[str, Tensor], entries:dict[str, tuple[Tensor, tuple[int, ...], int]], devices:tuple[str, ...]) -> None:
  if not (amd_custom_kernels_supported(devices) and getenv("HALF", 1)): return
  eager_keys = [k for k, v in state_dict.items() if dtypes.is_float(v.dtype) and (
    v.ndim == 1 or (v.ndim == 2 and v.uop.op is Ops.CAST and find_packed(v, int(v.shape[-1])) is None and int(v.numel()) <= 64_000_000))]
  for k in eager_keys:
    v = state_dict[k]
    state_dict[k] = v.clone() if v.ndim == 1 and not v.uop.has_buffer_identity() else v.contiguous()
  if eager_keys: Tensor.realize(*(state_dict[k] for k in eager_keys))
  lut_dev = devices[0] if len(devices) == 1 else devices
  for t_iq in {typ for _, (_, _, typ) in entries.items() if typ in (16, 17, 18, 19, 21, 22)}:
    if (t_iq, lut_dev) not in _IQ_LUTS: _IQ_LUTS[(t_iq, lut_dev)] = Tensor(_iq_lut_uop(t_iq, lut_dev)).contiguous().realize()
