from __future__ import annotations
import functools, math
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg, UOp
from slopkernels.src.amd import LOG2E, _ds_bpermute as _amd_bpermute, _fast_exp2, _fast_fmax, _fast_log2, _lane_xor as _amd_lane_xor, _nat, _reg

FP8_LIMIT = 224.0
LN2 = math.log(2.0)
MFMA_FP8 = ((16, 16, 32), 64)
MFMA_BF16 = ((16, 16, 16), 64)
F0 = UOp.const(0.0, dtypes.float32)
U0 = UOp.const(0, dtypes.uint32)
NINF = UOp.const(-math.inf, dtypes.float32)
PINF = UOp.const(math.inf, dtypes.float32)
_BF2 = (" typedef float f2 __attribute__((ext_vector_type(2)));"
        " auto _bf2 = [](unsigned int u) -> f2 {{"
        "   unsigned int a = u << 16, b = u & 0xffff0000u;"
        "   f2 r; r.x = __builtin_bit_cast(float, a); r.y = __builtin_bit_cast(float, b); return r;"
        " }};")

# ***** Shared UOp Primitives & Builders *****

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _u32(v:int) -> UOp: return UOp.const(v, dtypes.uint32)
def _f32(v:float) -> UOp: return UOp.const(v, dtypes.float32)
def _wi(v:int) -> UOp: return UOp.const(v, dtypes.weakint)
def _i32(v:int) -> UOp: return UOp.const(v, dtypes.int32)

def _v(slot:int, name:str) -> UOp:
  # Redline #8: signed bounds prevent simplifier from folding away >= 0 checks.
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(
    arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None)).unbind_all()[0]

def _kinfo(name:str, *, zero_est:bool=False) -> KernelInfo:
  if zero_est: return KernelInfo(name=name, opts_to_apply=(), estimates=Estimates(0, 0, 0), optimized=True)
  return KernelInfo(name=name, opts_to_apply=())

def _silu(v:UOp) -> UOp: return v / (_f32(1.0) + _fast_exp2(v * _f32(-LOG2E)))
def _lane_xor(v:UOp, m:int) -> UOp: return _amd_lane_xor(v, m, inline=False, dpp=False)
def _ds_bpermute(a:UOp, v:UOp) -> UOp: return _amd_bpermute(a, v, inline=False)
def _fp8_typedef_zero(lane:UOp) -> UOp:
  return (lane.cast(dtypes.uint8) & UOp.const(0x7f, dtypes.uint8)).bitcast(dtypes.fp8e4m3fnuz).float() * F0

def _w_reduce(v:UOp, width:int, lane:UOp|None=None, op=Ops.ADD) -> UOp:
  comb = (lambda a, b: _fast_fmax(a, b)) if op is Ops.MAX else (lambda a, b: a + b)
  for m in (16, 8, 4, 2, 1):
    if m < width: v = comb(v, _lane_xor(v, m))
  if width == 64:
    assert lane is not None
    v = comb(v, _ds_bpermute((lane ^ 32).cast(dtypes.int32) << 2, v))
  return v

def _wg_reduce(v:UOp, wave:UOp, lane:UOp, waves:int=4, op=Ops.ADD) -> UOp:
  wv = _w_reduce(v, 64, lane, op)
  lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  b = lds[wave.valid(lane.eq(0))].store(wv).barrier()
  lr = lds.after(b)
  if op is Ops.MAX:
    acc = lr[0].load()
    for w in range(1, waves): acc = _fast_fmax(acc, lr[w].load())
    return acc
  return sum((lr[w].load() for w in range(waves)), F0)

def _w64_argmax(v:UOp, ix:UOp, lane:UOp) -> tuple[UOp, UOp]:
  for m in (16, 8, 4, 2, 1):
    ov, oi = _lane_xor(v, m), _lane_xor(ix, m)
    take = (ov > v) | (ov.eq(v) & (oi < ix))
    v, ix = take.where(ov, v), take.where(oi, ix)
  p_a = (lane ^ 32).cast(dtypes.int32) << 2
  ov, oi = _ds_bpermute(p_a, v), _ds_bpermute(p_a, ix)
  take = (ov > v) | (ov.eq(v) & (oi < ix))
  return take.where(ov, v), take.where(oi, ix)

def _wg256_argmax(v:UOp, ix:UOp, wave:UOp, lane:UOp, *, after:UOp|None=None) -> tuple[UOp, UOp]:
  wv, wi = _w64_argmax(v, ix, lane)
  lv = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  li = UOp.alloc((4,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  lv_w, li_w = (lv.after(after), li.after(after)) if after is not None else (lv, li)
  b = UOp.group(lv_w[wave.valid(lane.eq(0))].store(wv), li_w[wave.valid(lane.eq(0))].store(wi)).barrier()
  lvr, lir = lv.after(b), li.after(b)
  bv, bi = lvr[0].load(), lir[0].load()
  for w in range(1, 4):
    cv, ci = lvr[w].load(), lir[w].load()
    take = (cv > bv) | (cv.eq(bv) & (ci < bi))
    bv, bi = take.where(cv, bv), take.where(ci, bi)
  return bv, bi

def _u64_to_fp8x8(u:UOp) -> UOp:
  lo, hi = u.cast(dtypes.uint32), (u >> UOp.const(32, dtypes.uint64)).cast(dtypes.uint32)
  return UOp.stack(*(((lo >> (j * 8)) & 0xff).cast(dtypes.uint8).bitcast(dtypes.fp8e4m3fnuz) for j in range(4)),
                   *(((hi >> (j * 8)) & 0xff).cast(dtypes.uint8).bitcast(dtypes.fp8e4m3fnuz) for j in range(4)))

def _u64_to_f32x4(u:UOp) -> list[UOp]:
  lo, hi = u.cast(dtypes.uint32), (u >> UOp.const(32, dtypes.uint64)).cast(dtypes.uint32)
  return [
    (lo & _u32(0xffff)).cast(dtypes.uint16).bitcast(dtypes.bfloat16).float(),
    (lo >> _u32(16)).cast(dtypes.uint16).bitcast(dtypes.bfloat16).float(),
    (hi & _u32(0xffff)).cast(dtypes.uint16).bitcast(dtypes.bfloat16).float(),
    (hi >> _u32(16)).cast(dtypes.uint16).bitcast(dtypes.bfloat16).float(),
  ]

def _f32x4_to_u64(vs:list[UOp]) -> UOp:
  h = [v.cast(dtypes.bfloat16).bitcast(dtypes.uint16).cast(dtypes.uint64) for v in vs]
  return h[0] | (h[1] << UOp.const(16, dtypes.uint64)) | (h[2] << UOp.const(32, dtypes.uint64)) | (h[3] << UOp.const(48, dtypes.uint64))

def _dot8_bf16_fp8(x_u0:UOp, x_u1:UOp, wu:UOp) -> UOp:
  """Packed HW v_cvt_pk_f32_fp8 + v_pk_fma_f32 + 1-op BF16 bitcast unpack for 8 FP8 x BF16 dot product."""
  code = (f"([&](unsigned long long _x0, unsigned long long _x1, unsigned long long _w) -> float {{{{{_BF2}"
          " unsigned int w0 = (unsigned int)_w, w1 = (unsigned int)(_w >> 32);"
          " f2 acc = _bf2((unsigned int)_x0) * __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);"
          " acc += _bf2((unsigned int)(_x0 >> 32)) * __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);"
          " acc += _bf2((unsigned int)_x1) * __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);"
          " acc += _bf2((unsigned int)(_x1 >> 32)) * __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);"
          " return acc.x + acc.y;}})(({0}), ({1}), ({2}))")
  return _nat(code, dtypes.float32, x_u0, x_u1, wu, inline=True)

def _dot8_f32_fp8(x_v:list[UOp], wu:UOp) -> UOp:
  """Packed HW v_cvt_pk_f32_fp8 + v_pk_fma_f32 for 8 FP8 x FP32 dot product."""
  code = ("([&](float _x0, float _x1, float _x2, float _x3, float _x4, float _x5, float _x6, float _x7, unsigned long long _w) -> float {{"
          " typedef float f2 __attribute__((ext_vector_type(2)));"
          " unsigned int w0 = (unsigned int)_w, w1 = (unsigned int)(_w >> 32);"
          " f2 acc = f2{{_x0, _x1}} * __builtin_amdgcn_cvt_pk_f32_fp8(w0, false);"
          " acc += f2{{_x2, _x3}} * __builtin_amdgcn_cvt_pk_f32_fp8(w0, true);"
          " acc += f2{{_x4, _x5}} * __builtin_amdgcn_cvt_pk_f32_fp8(w1, false);"
          " acc += f2{{_x6, _x7}} * __builtin_amdgcn_cvt_pk_f32_fp8(w1, true);"
          " return acc.x + acc.y;}})(({0}), ({1}), ({2}), ({3}), ({4}), ({5}), ({6}), ({7}), ({8}))")
  return _nat(code, dtypes.float32, *x_v, wu, inline=True)

def _dot8_bf16_bf16(x_u0:UOp, x_u1:UOp, w_u0:UOp, w_u1:UOp) -> UOp:
  """Packed v_pk_fma_f32 + 1-op BF16 bitcast unpack for 8 BF16 x BF16 dot product."""
  code = (f"([&](unsigned long long _x0, unsigned long long _x1, unsigned long long _w0, unsigned long long _w1) -> float {{{{{_BF2}"
          " f2 acc = _bf2((unsigned int)_x0) * _bf2((unsigned int)_w0);"
          " acc += _bf2((unsigned int)(_x0 >> 32)) * _bf2((unsigned int)(_w0 >> 32));"
          " acc += _bf2((unsigned int)_x1) * _bf2((unsigned int)_w1);"
          " acc += _bf2((unsigned int)(_x1 >> 32)) * _bf2((unsigned int)(_w1 >> 32));"
          " return acc.x + acc.y;}})(({0}), ({1}), ({2}), ({3}))")
  return _nat(code, dtypes.float32, x_u0, x_u1, w_u0, w_u1, inline=True)

def _u32_uniform(key:UOp) -> UOp:
  h = key ^ (key >> _u32(16))
  h = (h * _u32(0x85ebca6b)) ^ ((h * _u32(0x85ebca6b)) >> _u32(13))
  h = (h * _u32(0xc2b2ae35)) ^ ((h * _u32(0xc2b2ae35)) >> _u32(16))
  # 23-bit exact IEEE-754 mantissa -> strictly in [2^-24, 1 - 2^-24], never rounds to 0.0 or 1.0 (Redline #4)
  return ((h >> _u32(9)).cast(dtypes.float32) + _f32(0.5)) * _f32(1.0 / 8388608.0)

def _u32_gumbel(key:UOp) -> UOp:
  neg_ln_u = (_fast_log2(_u32_uniform(key)) * _f32(-LN2)).maximum(_f32(1e-12))
  return _fast_log2(neg_ln_u) * _f32(-LN2)

def _f32_sort_key(v:UOp) -> tuple[UOp, UOp]:
  u = v.bitcast(dtypes.uint32)
  u = u.eq(_u32(0x80000000)).where(U0, u)
  key = (u >> _u32(31)).ne(U0).where(u ^ _u32(0xffffffff), u | _u32(0x80000000))
  return key, (u & _u32(0x7fffffff)) < _u32(0x7f800000)

def _atomic_inc_u32(ptr:UOp, cond:UOp) -> UOp:
  return _nat("(({1}) ? __atomic_fetch_add(({0}), 1u, __ATOMIC_RELAXED) : 0u)", dtypes.uint32, ptr, cond, inline=False)

def _rope_pair(x0:UOp, x1:UOp, freqs:UOp, f_row:UOp, pair_s:UOp, half_r:int) -> tuple[UOp, UOp]:
  c_v, s_v = freqs[f_row, pair_s].load(), freqs[f_row, half_r + pair_s].load()
  return x0 * c_v - x1 * s_v, x1 * c_v + x0 * s_v

def _quant_fp8_blk(vals:list[UOp]) -> tuple[list[UOp], UOp]:
  amax = F0
  for v in vals: amax = _fast_fmax(amax, v.abs())
  sc = _fast_fmax(_w_reduce(amax, 16, op=Ops.MAX), _f32(1e-10)) * _f32(1.0 / FP8_LIMIT)
  inv_sc, lim_hi, lim_lo = _f32(1.0) / sc, _f32(FP8_LIMIT), _f32(-FP8_LIMIT)
  return [(v * inv_sc).maximum(lim_lo).minimum(lim_hi).cast(dtypes.fp8e4m3fnuz) for v in vals], sc

def _lds_scan256(val:UOp, wave:UOp, lane:UOp, tid:UOp, rid:int, *, b_lds:UOp|None=None, w_lds:UOp|None=None,
                 after:tuple[UOp, ...]=()) -> tuple[UOp, UOp]:
  """4-wave exclusive prefix sum + total across 256 uint32 items in LDS."""
  bl = b_lds if b_lds is not None else UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  wl = w_lds if w_lds is not None else UOp.alloc((4,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  bl_w, wl_w = (bl.after(*after), wl.after(*after)) if after else (bl, wl)
  b1 = bl_w[tid].store(val).barrier()
  br = bl.after(b1)
  ex_r, tot_r = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  e_init = UOp.group((ex_r.after(*after) if after else ex_r)[0].store(U0), (tot_r.after(*after) if after else tot_r)[0].store(U0))
  li = UOp.range(64, rid)
  v_l = br[wave * 64 + li].load()
  l_done = UOp.group(
    ex_r[0].store(ex_r.after(e_init, li)[0].load() + (li < lane).where(v_l, U0)),
    tot_r[0].store(tot_r.after(e_init, li)[0].load() + v_l)).end(li)
  b2 = wl_w[wave.valid(lane.eq(0))].store(tot_r.after(l_done)[0].load()).barrier()
  wr = wl.after(b2)
  w_pre = sum(((_wi(w) < wave).where(wr[w].load(), U0) for w in range(4)), U0)
  return w_pre + ex_r.after(l_done)[0].load(), sum((wr[w].load() for w in range(4)), U0)

def _scan256_desc(my_c:UOp, rem:UOp, wave:UOp, lane:UOp, tid:UOp, rid:int=40, *,
                  b_lds:UOp|None=None, w_lds:UOp|None=None, res_lds:UOp|None=None,
                  after:tuple[UOp, ...]=()) -> tuple[UOp, UOp, UOp, UOp]:
  """4-wave descending threshold search on 256 histogram bins (tid=0 -> bin 255). Returns (win_bin, rem_out, total, found)."""
  ex, w_tot = _lds_scan256(my_c, wave, lane, tid, rid, b_lds=b_lds, w_lds=w_lds, after=after)
  hit = (ex < rem) & ((ex + my_c) >= rem)
  rem_h = (ex + my_c).eq(rem).where(U0, rem - ex)
  win_bin = _u32(255) - tid.cast(dtypes.uint32)
  rl = res_lds if res_lds is not None else UOp.alloc((2,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  rl_w = rl.after(*after) if after else rl
  r_clr = UOp.group(rl_w[_wi(0).valid(tid.eq(0))].store(U0), rl_w[_wi(1).valid(tid.eq(0))].store(U0)).barrier()
  b3 = UOp.group(rl.after(r_clr)[_wi(0).valid(hit)].store(win_bin + _u32(1)),
                 rl.after(r_clr)[_wi(1).valid(hit)].store(rem_h)).barrier()
  rf = rl.after(b3)
  wb1 = rf[0].load()
  found = wb1.ne(U0)
  return found.where(wb1 - _u32(1), U0), found.where(rf[1].load(), U0), w_tot, found

def _mla_splitk_combine(part:UOp, stats:UOp, tok:UOp, h:UOp, C:int, d_indices:list[UOp], rid0:int) -> tuple[list[UOp], UOp]:
  """Online-softmax reduction across C FlashMLA splits -> (normalized acc values, inv_l)."""
  m_max = _reg((1,), -1e30)
  c1 = UOp.range(C, rid0)
  p1 = m_max[0].store(_fast_fmax(m_max.after(c1)[0].load(), stats[c1, tok, h, 0].load())).end(c1)
  gm = m_max.after(p1)[0].load()
  l_tot, acc = _reg((1,), 0.0), _reg((len(d_indices),), 0.0)
  c2 = UOp.range(C, rid0 + 1)
  mc, lc = stats[c2, tok, h, 0].load(), stats[c2, tok, h, 1].load()
  w_c = (lc > F0).where(_fast_exp2(mc - gm), F0)
  upd = [l_tot[0].store(l_tot.after(c2)[0].load() + lc * w_c)]
  for j, d_idx in enumerate(d_indices): upd.append(acc[j].store(acc.after(c2)[j].load() + part[c2, tok, h, d_idx].load() * w_c))
  p2 = UOp.group(*upd).end(c2)
  inv_l = _f32(1.0) / _fast_fmax(l_tot.after(p2)[0].load(), _f32(1e-30))
  acc_f = acc.after(p2)
  return [acc_f[j].load() * inv_l for j in range(len(d_indices))], inv_l

def _u64_rmsnorm_store(buf_r:UOp, ss_val:UOp, w_in:UOp, out_h:UOp, tok:UOp, tid:UOp,
                       u4_per_lane:int, th:int, D:int, eps:float, wave:UOp, lane:UOp, waves:int) -> list[UOp]:
  """Shared BF16 u64 RMSNorm reduction + normalized vectorized store."""
  tot_ss = _wg_reduce(ss_val, wave, lane, waves, Ops.ADD)
  inv = (tot_ss * _f32(1.0 / D) + _f32(eps)).rsqrt()
  st = []
  for q in range(u4_per_lane):
    u_idx = _wi(q * th) + tid
    base = u_idx * 4
    st.append(out_h[tok, u_idx].store(_f32x4_to_u64([buf_r[q, j].load() * inv * w_in[base + j].load().float() for j in range(4)])))
  return st

def _vocab_argmax_block(load_fn, V:int, g_id:UOp, tid:UOp, stride:int, iters:int, wave:UOp, lane:UOp) -> tuple[UOp, UOp]:
  mv, mi = NINF, _i32(0)
  for it in range(iters):
    idx = g_id * 256 + tid + _wi(it * stride)
    ok = idx < V
    raw = ok.where(load_fn(idx.minimum(V - 1)), NINF)
    val = (ok & raw.eq(raw)).where(raw, NINF)
    take = (val > mv) | (val.eq(mv) & (idx.cast(dtypes.int32) < mi))
    mv, mi = take.where(val, mv), take.where(idx.cast(dtypes.int32), mi)
  return _wg256_argmax(mv, mi, wave, lane)

# ***** 1. Embedding, Norm & FP8 Quantization *****

@functools.cache
def cdna_sharded_embed(V_loc:int, D:int, T_pad:int, w_dt:DType, out_dt:DType, has_vtok:bool=True) -> UOp:
  """O(T*D) sharded vocab embedding lookup."""
  assert D % 256 == 0
  out, w, tok, v_off = _p(0, (1, T_pad, D), out_dt), _p(1, (V_loc, D), w_dt), _p(2, (1, T_pad), dtypes.int32), _p(3, (1,), dtypes.int32)
  vtok = _v(4, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  d_blks = D // 256
  wg, wave, lane = UOp.range(T_pad * d_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  t, db = wg // d_blks, wg % d_blks
  d = db * 256 + wave * 64 + lane
  idx = tok[0, t].load() - v_off[0].load()
  ok = (t < vtok) & (idx >= 0) & (idx < V_loc)
  return out[0, t, d].store(ok.where(w[idx.maximum(0).minimum(V_loc - 1), d].load().cast(out_dt), UOp.const(0.0, out_dt))).end(lane, wave, wg).sink(
    arg=_kinfo("cdna_sharded_embed"))

@functools.cache
def cdna_quant_fp8(B:int, T_pad:int, K:int, block_k:int, x_dt:DType, has_vtok:bool=True) -> UOp:
  """Per-block_k dynamic FP8 (fnuz) quantization for arbitrary (B, T_pad, K) activations."""
  assert K % block_k == 0 and block_k in (64, 128)
  n_blks, epl = K // block_k, block_k // 16
  total_blks = B * T_pad * n_blks
  out_q, out_s, x_in = _p(0, (B, T_pad, K), dtypes.fp8e4m3fnuz), _p(1, (B, T_pad, n_blks), dtypes.float32), _p(2, (B, T_pad, K), x_dt)
  vtok = _v(3, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  wg, wave, lane = UOp.range((total_blks + 15) // 16, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  blk_flat, sub = wg * 16 + wave * 4 + lane // 16, lane % 16
  bf_s = blk_flat.minimum(total_blks - 1)
  kb, bt = bf_s % n_blks, bf_s // n_blks
  tok, bi = bt % T_pad, bt // T_pad
  ok = (blk_flat < total_blks) & (tok < vtok)
  base = kb * block_k + sub * epl
  qvals, sc = _quant_fp8_blk([ok.where(x_in[bi, tok, base + j].load().float(), F0) for j in range(epl)])
  st = [out_q[bi, tok, (base + j).valid(ok)].store(qvals[j]) for j in range(epl)]
  st.append(out_s[bi, tok, kb.valid(ok & sub.eq(0))].store(sc))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo("cdna_quant_fp8"))

@functools.cache
def cdna_rmsnorm_quant_fp8(D:int, T_pad:int, block_k:int, eps:float, x_dt:DType, w_dt:DType,
                           has_res:int=0, res_dt:DType|None=None, emit_h:int=0) -> UOp:
  """Fused (optional residual add) + RMSNorm + per-block_k dynamic FP8 (fnuz) quantization (+ optional bf16 h)."""
  assert D % block_k == 0 and block_k in (64, 128) and D % 256 == 0
  n_blks, epl, waves, groups = D // block_k, block_k // 16, 4, 16
  assert n_blks % groups == 0 or groups % n_blks == 0
  g_iters = max(n_blks // groups, 1)

  out_q, out_s, slot = _p(0, (1, T_pad, D), dtypes.fp8e4m3fnuz), _p(1, (1, T_pad, n_blks), dtypes.float32), 2
  out_x = _p(slot, (1, T_pad, D), x_dt) if has_res else None
  if has_res: slot += 1
  out_h = _p(slot, (1, T_pad, D), x_dt) if emit_h else None
  if emit_h: slot += 1
  x_in, slot = _p(slot, (1, T_pad, D), x_dt), slot + 1
  res_in = _p(slot, (1, T_pad, D), res_dt or x_dt) if has_res else None
  if has_res: slot += 1
  w_in = _p(slot, (D,), w_dt)
  vtok = _v(slot + 1, "vtok") if T_pad > 1 else _i32(1)

  tok, wave, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  gid_s, sub, ok_t = wave * 4 + lane // 16, lane % 16, tok < vtok

  buf, ss = UOp.alloc((g_iters, epl), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0)
  gi = UOp.range(g_iters, 2)
  blk = gi * groups + gid_s
  b_ok, base = (blk < n_blks) & ok_t, blk.minimum(n_blks - 1) * block_k + sub * epl
  st_list, s_acc = [], ss.after(gi)[0].load()
  for j in range(epl):
    xv = b_ok.where(x_in[0, tok, base + j].load().float(), F0)
    if has_res:
      assert res_in is not None and out_x is not None
      xv = xv + b_ok.where(res_in[0, tok, base + j].load().float(), F0)
      st_list.append(out_x[0, tok, (base + j).valid(b_ok)].store(xv.cast(x_dt)))
    st_list.append(buf[gi, j].store(xv))
    s_acc = s_acc + xv * xv
  st_list.append(ss[0].store(s_acc))
  p1 = UOp.group(*st_list).end(gi)

  inv = (_wg_reduce(ss.after(p1)[0].load(), wave, lane, waves, Ops.ADD) * _f32(1.0 / D) + _f32(eps)).rsqrt()
  buf_r, gi2 = buf.after(p1), UOp.range(g_iters, 3)
  blk2 = gi2 * groups + gid_s
  b_ok2, blk2_s = (blk2 < n_blks) & ok_t, blk2.minimum(n_blks - 1)
  base2 = blk2_s * block_k + sub * epl
  nvals = [buf_r[gi2, j].load() * inv * w_in[base2 + j].load().float() for j in range(epl)]
  qvals, sc = _quant_fp8_blk(nvals)
  q_st = [out_q[0, tok, (base2 + j).valid(b_ok2)].store(qvals[j]) for j in range(epl)]
  if emit_h:
    assert out_h is not None
    for j in range(epl): q_st.append(out_h[0, tok, (base2 + j).valid(b_ok2)].store(nvals[j].cast(x_dt)))
  q_st.append(out_s[0, tok, blk2_s.valid(b_ok2 & sub.eq(0))].store(sc))
  return UOp.group(*q_st).end(gi2).end(lane, wave, tok).sink(arg=_kinfo(f"cdna_rmsnorm_qfp8_{'r' if has_res else 'n'}{'h' if emit_h else ''}"))

@functools.cache
def cdna_rmsnorm_bf16_dec(D:int, eps:float, w_dt:DType, has_res:int=0, T_v:int=1) -> UOp:
  """Pure BF16 T=1..8 (optional residual add) + RMSNorm via vectorized u64 loads/stores (0 FP8 quant)."""
  waves = 4
  assert 1 <= T_v <= 8 and D % (waves * 256) == 0
  th, u4_per_lane = waves * 64, (D // 4) // (waves * 64)
  out_h = _p(0, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, D // 4))
  slot = 1
  out_x = _p(slot, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, D // 4)) if has_res else None
  if has_res: slot += 1
  x_in, slot = _p(slot, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, D // 4)), slot + 1
  res_in = _p(slot, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, D // 4)) if has_res else None
  if has_res: slot += 1
  w_in = _p(slot, (D,), w_dt)

  tok = UOp.range(T_v, 0, AxisType.GLOBAL) if T_v > 1 else _wi(0)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid = wave * 64 + lane

  buf, ss, st1, s_acc = UOp.alloc((u4_per_lane, 4), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), [], F0
  for q in range(u4_per_lane):
    u_idx = q * th + tid
    xv = _u64_to_f32x4(x_in[tok, u_idx].load())
    if has_res:
      assert res_in is not None and out_x is not None
      rv = _u64_to_f32x4(res_in[tok, u_idx].load())
      xv = [xv[j] + rv[j] for j in range(4)]
      st1.append(out_x[tok, u_idx].store(_f32x4_to_u64(xv)))
    for j in range(4):
      st1.append(buf[q, j].store(xv[j]))
      s_acc = s_acc + xv[j] * xv[j]
  st1.append(ss[0].store(s_acc))
  p1 = UOp.group(*st1)
  st2 = _u64_rmsnorm_store(buf.after(p1), ss.after(p1)[0].load(), w_in, out_h, tok, tid, u4_per_lane, th, D, eps, wave, lane, waves)
  return UOp.group(*st2).end(*((lane, wave, tok) if T_v > 1 else (lane, wave))).sink(
    arg=_kinfo(f"cdna_rmsnorm_bf_{'r' if has_res else 'n'}{'' if T_v == 1 else f'_t{T_v}'}"))

# ***** 2. XGMI P2P AllReduce & Fused Lock-Free AllReduce + RMSNorm *****

@functools.cache
def cdna_p2p_rs(ndev:int, total_n:int, rank:int) -> UOp:
  """Stage 1 of 2-stage XGMI P2P AllReduce (Reduce-Scatter): rank reduces its 1/ndev slice across all peers."""
  assert total_n % (ndev * 1024) == 0
  slice_n, s4 = total_n // ndev, (total_n // ndev) // 4
  out = _p(0, (slice_n,), dtypes.bfloat16).flatten().bitcast(dtypes.uint64)
  peers = [_p(1 + p, (total_n,), dtypes.bfloat16).flatten().bitcast(dtypes.uint64) for p in range(ndev)]
  wg, wave, lane = UOp.range(s4 // 256, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  idx = wg * 256 + wave * 64 + lane
  accs = [F0 for _ in range(4)]
  for p in range(ndev):
    pv = _u64_to_f32x4(peers[p][rank * s4 + idx].load())
    accs = [accs[j] + pv[j] for j in range(4)]
  return out[idx].store(_f32x4_to_u64(accs)).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_p2p_rs_r{rank}"))

@functools.cache
def cdna_p2p_ag(ndev:int, total_n:int) -> UOp:
  """Stage 2 of 2-stage XGMI P2P AllReduce (AllGather): gathers all ndev reduced slices in parallel over XGMI."""
  assert total_n % (ndev * 1024) == 0
  slice_n, s4 = total_n // ndev, (total_n // ndev) // 4
  out = _p(0, (total_n,), dtypes.bfloat16).flatten().bitcast(dtypes.uint64)
  slices = [_p(1 + p, (slice_n,), dtypes.bfloat16).flatten().bitcast(dtypes.uint64) for p in range(ndev)]
  wg, wave, lane = UOp.range(s4 // 256, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  idx = wg * 256 + wave * 64 + lane
  return UOp.group(*(out[p * s4 + idx].store(slices[p][idx].load()) for p in range(ndev))).end(lane, wave, wg).sink(arg=_kinfo("cdna_p2p_ag"))

@functools.cache
def cdna_xgmi_va_ar_rmsnorm_dec(ndev:int, D:int, eps:float, w_dt:DType, has_res:int=1, max_spins:int=0, T_v:int=1) -> UOp:
  """Pipelined 12-wave zero-HCQ-barrier lock-free XGMI AllReduce (T_v parallel WGs, 1 per token!) + Res + BF16 RMSNorm."""
  waves = 12 if D % 3072 == 0 else (8 if D % 2048 == 0 else 4)
  th = waves * 64
  assert 1 <= T_v <= 8 and D % (th * 4) == 0 and ndev <= 64
  u4_tok, u4_per_lane = D // 4, (D // 4) // th

  out_h = _p(0, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, u4_tok))
  out_x = _p(1, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, u4_tok))
  part_in, slot = _p(2, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, u4_tok)), 3
  x_in = _p(slot, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, u4_tok)) if has_res else None
  if has_res: slot += 1
  w_in, ptrs = _p(slot, (D,), w_dt), _p(slot + 1, (2 + 2 * ndev,), dtypes.uint64)

  tok = UOp.range(T_v, 0, AxisType.GLOBAL) if T_v > 1 else _wi(0)
  wave, lane = UOp.range(waves, 1 if T_v > 1 else 0, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, t_off = wave * 64 + lane, tok * _wi(u4_tok)

  # Step 1: system-coherent sc0 sc1 u64 stores + compiler fence + s_waitcnt(0) on ALL waves before s_barrier
  my_buf_va = ptrs[0].load()
  sink_wr = UOp.alloc((u4_per_lane + 1,), dtypes.uint32, addrspace=AddrSpace.REG)
  p_wr = UOp.group(*(sink_wr[q].store(_nat(
    "(__scoped_atomic_store_n(((unsigned long long*)({0})) + ({1}), ({2}), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM), 0u)",
    dtypes.uint32, my_buf_va, t_off + _wi(q * th) + tid, part_in[tok, q * th + tid].load(), inline=False)) for q in range(u4_per_lane)))
  b_wr = sink_wr.after(p_wr)[u4_per_lane].store(_nat(
    "(__atomic_signal_fence(__ATOMIC_SEQ_CST), __builtin_amdgcn_s_waitcnt(0), __atomic_signal_fence(__ATOMIC_SEQ_CST), ({0}) & 0u)",
    dtypes.uint32, sink_wr.after(p_wr)[0].load(), inline=False)).barrier()

  # Step 2: tid == 0 increments my_flg[tok] with system-scope atomic add
  tgt_lds, sink_sp = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  new_ep = _nat(
    "(({1}) ? (__scoped_atomic_fetch_add(((unsigned int*)({0})) + ({2}), 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) + 1u) : 0u)",
    dtypes.uint32, ptrs.after(b_wr)[1].load(), tid.eq(0), tok, inline=False)
  b_ep = tgt_lds[_wi(0).valid(tid.eq(0))].store(new_ep).barrier()
  tgt = tgt_lds.after(b_ep)[0].load()

  # Step 3: vectorized Wave-0 spin (threads 0..ndev-1 poll peer_flgs[tid][tok] in parallel with sc0 sc1 load)
  sp_lim = f" && _c < {max_spins}u" if max_spins > 0 else ""
  sp_code = (f"(({{1}}) ? ([&](){{{{ unsigned int _c = 0; while (__scoped_atomic_load_n(((unsigned int*)({{0}})) + ({{3}}), "
             f"__ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < ({{2}}){sp_lim}) {{{{ __builtin_amdgcn_s_sleep(1); _c++; }}}} "
             f"return _c; }}}}()) : 0u)")
  peer_flg_va = ptrs.after(b_ep)[_wi(2 + ndev) + tid.minimum(_wi(ndev - 1))].load()
  b_sp = sink_sp[0].store(_nat(sp_code, dtypes.uint32, peer_flg_va, tid < _wi(ndev), tgt, tok, inline=False)).barrier()

  # Step 4: system-coherent sc0 sc1 peer loads (inline=False -> single 64-bit load per peer!) + residual add + RMSNorm
  peer_vas = [ptrs.after(b_sp)[2 + p].load() for p in range(ndev)]
  buf, ss, st1, s_acc = UOp.alloc((u4_per_lane, 4), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), [], F0
  for q in range(u4_per_lane):
    u_idx = _wi(q * th) + tid
    p_idx = t_off + u_idx
    if has_res:
      assert x_in is not None
      xv = _u64_to_f32x4(x_in[tok, u_idx].load())
    else:
      xv = [F0 for _ in range(4)]
    raws = [_nat("__scoped_atomic_load_n(((const unsigned long long*)({0})) + ({1}), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM)",
                 dtypes.uint64, peer_vas[p], p_idx, inline=False) for p in range(ndev)]
    for raw_u in raws:
      pv = _u64_to_f32x4(raw_u)
      xv = [xv[j] + pv[j] for j in range(4)]
    st1.append(out_x[tok, u_idx].store(_f32x4_to_u64(xv)))
    for j in range(4):
      st1.append(buf[q, j].store(xv[j]))
      s_acc = s_acc + xv[j] * xv[j]
  st1.append(ss[0].store(s_acc))
  p1 = UOp.group(*st1).after(b_sp)
  st2 = _u64_rmsnorm_store(buf.after(p1), ss.after(p1)[0].load(), w_in, out_h, tok, tid, u4_per_lane, th, D, eps, wave, lane, waves)
  return UOp.group(*st2).end(*((lane, wave, tok) if T_v > 1 else (lane, wave))).sink(
    arg=_kinfo(f"cdna_xgmi_ar_rn{'r' if has_res else 'n'}{'' if T_v == 1 else f'_t{T_v}'}"))

# ***** 3. Linear / FP8 MFMA GEMM & Coalesced HW Decode GEMVs *****

@functools.cache
def cdna_fp8_gemm_mfma(B:int, M_pad:int, N:int, K:int, block_n:int, block_k:int, out_dt:DType) -> UOp:
  """CDNA3 prefill FP8 block-scale GEMM using hardware v_mfma_f32_16x16x32_fp8_fp8 (LDS <= 18 KB)."""
  assert M_pad % 32 == 0 and N % 64 == 0 and K % block_k == 0 and block_k in (64, 128) and block_n in (64, 128)
  BM, BN, BK = (32 if M_pad == 32 else 64), 64, block_k
  wm_tiles, wn_tiles = BM // 32, 2
  k_blks, n_sblks, k_steps = K // BK, math.ceil(N / block_n), BK // 32

  out = _p(0, (B, M_pad, N), out_dt)
  x_q, x_s = _p(1, (B, M_pad, K), dtypes.fp8e4m3fnuz), _p(2, (B, M_pad, k_blks), dtypes.float32)
  w_q, w_s = _p(3, (B, N, K), dtypes.fp8e4m3fnuz), _p(4, (B, n_sblks, k_blks), dtypes.float32)
  vtok = _v(5, "vtok")

  m_tiles, n_tiles = M_pad // BM, N // BN
  wg, wave, lane = UOp.range(B * m_tiles * n_tiles, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  nt, bm = wg % n_tiles, wg // n_tiles
  mt, bi, wm, wn, col, lg, tid = bm % m_tiles, bm // m_tiles, wave // 2, wave % 2, lane % 16, lane // 16, wave * 64 + lane
  m0, n0 = mt * BM, nt * BN

  lds_s = BK + 16
  a_lds = UOp.alloc((BM, lds_s), dtypes.fp8e4m3fnuz, addrspace=AddrSpace.LOCAL)
  b_lds = UOp.alloc((BN, lds_s), dtypes.fp8e4m3fnuz, addrspace=AddrSpace.LOCAL)
  acc, p_acc = _reg((wm_tiles, wn_tiles, 4), 0.0), UOp.alloc((wm_tiles, wn_tiles, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ld_a_iters, ld_b_iters, k8_cols = (BM * BK) // (256 * 8), (BN * BK) // (256 * 8), BK // 8

  kb = UOp.range(k_blks, 2)
  k_off, a_prev, b_prev = kb * BK, a_lds.after(kb), b_lds.after(kb)
  la = UOp.range(ld_a_iters, 3)
  idx_a = tid + la * 256
  ar, ac = idx_a // k8_cols, (idx_a % k8_cols) * 8
  st_a = UOp.group(*(a_prev[ar, ac + j].store(x_q[bi, m0 + ar, k_off + ac + j].load()) for j in range(8))).end(la)
  lb = UOp.range(ld_b_iters, 4)
  idx_b = tid + lb * 256
  br, bc = idx_b // k8_cols, (idx_b % k8_cols) * 8
  st_b = UOp.group(*(b_prev[br, bc + j].store(w_q[bi, n0 + br, k_off + bc + j].load()) for j in range(8))).end(lb)
  b_ld = UOp.group(st_a, st_b).barrier()

  a_r, b_r = a_lds.after(b_ld), b_lds.after(b_ld)
  p_init = UOp.group(*(p_acc.after(b_ld)[im, jn, r].store(F0) for im in range(wm_tiles) for jn in range(wn_tiles) for r in range(4)))
  ks = UOp.range(k_steps, 5)
  k_in = ks * 32 + lg * 8
  a_frags = [UOp.stack(*(a_r[wm * (wm_tiles * 16) + im * 16 + col, k_in + j].load() for j in range(8))) for im in range(wm_tiles)]
  b_frags = [UOp.stack(*(b_r[wn * 32 + jn * 16 + col, k_in + j].load() for j in range(8))) for jn in range(wn_tiles)]
  upd_p = []
  for im in range(wm_tiles):
    for jn in range(wn_tiles):
      c_nxt = UOp.wmma(a_frags[im], b_frags[jn], UOp.stack(*(p_acc.after(p_init, ks)[im, jn, r].load() for r in range(4))), *MFMA_FP8)
      for r in range(4): upd_p.append(p_acc[im, jn, r].store(c_nxt.index(_i32(r))))
  p_fin = p_acc.after(UOp.group(*upd_p).end(ks).barrier())

  acc_upd = []
  for im in range(wm_tiles):
    for r in range(4):
      m_idx = m0 + wm * (wm_tiles * 16) + im * 16 + lg * 4 + r
      xs = x_s[bi, m_idx, kb].load()
      for jn in range(wn_tiles):
        n_idx = n0 + wn * 32 + jn * 16 + col
        acc_upd.append(acc[im, jn, r].store(acc.after(kb)[im, jn, r].load() + p_fin[im, jn, r].load() * (xs * w_s[bi, n_idx // block_n, kb].load())))
  acc_f = acc.after(UOp.group(*acc_upd).end(kb))

  out_st = []
  for im in range(wm_tiles):
    for r in range(4):
      m_idx = m0 + wm * (wm_tiles * 16) + im * 16 + lg * 4 + r
      for jn in range(wn_tiles):
        out_st.append(out[bi, m_idx.valid(m_idx < vtok), n0 + wn * 32 + jn * 16 + col].store(acc_f[im, jn, r].load().cast(out_dt)))
  return UOp.group(*out_st).end(lane, wave, wg).sink(arg=_kinfo("cdna_fp8_gemm_mfma"))

@functools.cache
def cdna_fp8_hw_gemv_dec(N:int, K:int, block_n:int, block_k:int, out_dt:DType, has_add:int=0, add_dt:DType|None=None, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 FP8 GEMV (BF16 x, HW v_cvt_pk_f32_fp8, 16B/lane global_load_dwordx4)."""
  vec_u64 = 2 if K % 1024 == 0 else 1
  b_per_lane, stride_k, waves = vec_u64 * 8, 64 * vec_u64 * 8, 4
  assert 1 <= T_v <= 8 and N % waves == 0 and K % stride_k == 0 and block_k == 128 and block_n in (64, 128)
  k_blks, n_sblks, k_iters = K // block_k, math.ceil(N / block_n), K // stride_k
  lanes_per_blk, blks_per_iter = block_k // b_per_lane, stride_k // block_k

  out = _p(0, (1, T_v, N), out_dt)
  x_in = _p(1, (1, T_v, K), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, K // 4))
  w_q = _p(2, (1, N, K), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((N, K // 8))
  w_s = _p(3, (1, n_sblks, k_blks), dtypes.float32)
  add_in = _p(4, (1, T_v, N), add_dt or out_dt) if has_add else None

  wg, wave, lane = UOp.range(N // waves, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  n_row = wg * waves + wave
  nb, sub_blk = n_row // block_n, lane // lanes_per_blk

  acc, ki = _reg((T_v,), 0.0), UOp.range(k_iters, 2)
  kb, k8 = ki * blks_per_iter + sub_blk, ki * (stride_k // 8) + lane * vec_u64
  wus, ws_v = [w_q[n_row, k8 + q].load() for q in range(vec_u64)], w_s[0, nb, kb].load()
  st_a = []
  for t in range(T_v):
    dot = sum((_dot8_bf16_fp8(x_in[t, (k8 + q) * 2].load(), x_in[t, (k8 + q) * 2 + 1].load(), wus[q]) for q in range(vec_u64)), F0)
    st_a.append(acc[t].store(acc.after(ki)[t].load() + dot * ws_v))
  k_d, td_z, st_o = UOp.group(*st_a).end(ki), _fp8_typedef_zero(lane), []
  for t in range(T_v):
    val = _w_reduce(acc.after(k_d)[t].load(), 64, lane, Ops.ADD) + (td_z if t == 0 else F0)
    if has_add:
      assert add_in is not None
      val = val + add_in[0, t, n_row].load().float()
    st_o.append(out[0, t, n_row.valid(lane.eq(0))].store(val.cast(out_dt)))
  return UOp.group(*st_o).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_hw_gemv_dec{'_a' if has_add else ''}{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_fp8_hw_pair_gemv_dec(N0:int, N1:int, K:int, block_n:int, block_k:int, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 fused pair FP8 GEMV (q_a + kv_a, BF16 x, HW v_cvt_pk_f32_fp8)."""
  waves = 4
  assert 1 <= T_v <= 8 and N0 % waves == 0 and N1 % waves == 0 and K % 1024 == 0 and block_k == 128 and block_n in (64, 128)
  k_blks, n0_s, n1_s, k_iters = K // block_k, math.ceil(N0 / block_n), math.ceil(N1 / block_n), K // 1024
  n0_wgs, n1_wgs = N0 // waves, N1 // waves

  out0, out1 = _p(0, (1, T_v, N0), out_dt), _p(1, (1, T_v, N1), out_dt)
  x_in = _p(2, (1, T_v, K), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, K // 4))
  w0_q, w0_s = _p(3, (1, N0, K), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((N0, K // 8)), _p(4, (1, n0_s, k_blks), dtypes.float32)
  w1_q, w1_s = _p(5, (1, N1, K), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((N1, K // 8)), _p(6, (1, n1_s, k_blks), dtypes.float32)

  wg, wave, lane = UOp.range(n0_wgs + n1_wgs, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  is0 = wg < n0_wgs
  r0, r1 = wg.minimum(n0_wgs - 1) * waves + wave, (wg - n0_wgs).maximum(0).minimum(n1_wgs - 1) * waves + wave
  sub_blk, acc = lane // 8, _reg((T_v,), 0.0)

  def _branch_loop(cond:UOp, row:UOp, wq:UOp, ws:UOp, rid:int, after_deps:tuple[UOp, ...]=()) -> UOp:
    ki = UOp.range(cond.where(_i32(k_iters), _i32(0)), rid)
    kb, k8 = ki * 8 + sub_blk, ki * 128 + lane * 2
    w0, w1, sc = wq[row, k8].load(), wq[row, k8 + 1].load(), ws[0, row // block_n, kb].load()
    return UOp.group(*(acc[t].store(acc.after(*after_deps, ki)[t].load() + (
      _dot8_bf16_fp8(x_in[t, k8 * 2].load(), x_in[t, k8 * 2 + 1].load(), w0) +
      _dot8_bf16_fp8(x_in[t, (k8 + 1) * 2].load(), x_in[t, (k8 + 1) * 2 + 1].load(), w1)) * sc) for t in range(T_v))).end(ki)

  k_d0 = _branch_loop(is0, r0, w0_q, w0_s, 2)
  k_d = _branch_loop(is0.logical_not(), r1, w1_q, w1_s, 3, (k_d0,))
  td_z, st_o = _fp8_typedef_zero(lane), []
  for t in range(T_v):
    val = (_w_reduce(acc.after(k_d)[t].load(), 64, lane, Ops.ADD) + (td_z if t == 0 else F0)).cast(out_dt)
    st_o.append(out0[0, t, r0.valid(is0 & lane.eq(0))].store(val))
    st_o.append(out1[0, t, r1.valid(is0.logical_not() & lane.eq(0))].store(val))
  return UOp.group(*st_o).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_hw_pair_dec{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_fp8_hw_dual_silu_dec(N:int, K:int, block_n:int, block_k:int, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 fused dense gate+up+SiLU FP8 GEMV (BF16 x, HW v_cvt_pk_f32_fp8)."""
  waves = 4
  assert 1 <= T_v <= 8 and N % waves == 0 and K % 1024 == 0 and block_k == 128 and block_n in (64, 128)
  k_blks, n_sblks, k_iters = K // block_k, math.ceil(N / block_n), K // 1024

  out = _p(0, (1, T_v, N), out_dt)
  x_in = _p(1, (1, T_v, K), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, K // 4))
  wg_q, wg_s = _p(2, (1, N, K), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((N, K // 8)), _p(3, (1, n_sblks, k_blks), dtypes.float32)
  wu_q, wu_s = _p(4, (1, N, K), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((N, K // 8)), _p(5, (1, n_sblks, k_blks), dtypes.float32)

  wg, wave, lane = UOp.range(N // waves, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  n_row = wg * waves + wave
  nb, sub_blk = n_row // block_n, lane // 8

  acc_g, acc_u, ki = _reg((T_v,), 0.0), _reg((T_v,), 0.0), UOp.range(k_iters, 2)
  kb, k8 = ki * 8 + sub_blk, ki * 128 + lane * 2
  wgs, wus = [wg_q[n_row, k8 + q].load() for q in (0, 1)], [wu_q[n_row, k8 + q].load() for q in (0, 1)]
  gs, us = wg_s[0, nb, kb].load(), wu_s[0, nb, kb].load()
  st_a: list[UOp] = []
  for t in range(T_v):
    dg, du = F0, F0
    for q in (0, 1):
      x0, x1 = x_in[t, (k8 + q) * 2].load(), x_in[t, (k8 + q) * 2 + 1].load()
      dg, du = dg + _dot8_bf16_fp8(x0, x1, wgs[q]), du + _dot8_bf16_fp8(x0, x1, wus[q])
    st_a.extend((acc_g[t].store(acc_g.after(ki)[t].load() + dg * gs), acc_u[t].store(acc_u.after(ki)[t].load() + du * us)))
  k_d, td_z, st_o = UOp.group(*st_a).end(ki), _fp8_typedef_zero(lane), []
  for t in range(T_v):
    gv = _w_reduce(acc_g.after(k_d)[t].load(), 64, lane, Ops.ADD) + (td_z if t == 0 else F0)
    uv = _w_reduce(acc_u.after(k_d)[t].load(), 64, lane, Ops.ADD)
    st_o.append(out[0, t, n_row.valid(lane.eq(0))].store((_silu(gv) * uv).cast(out_dt)))
  return UOp.group(*st_o).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_hw_dual_silu_dec{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_bf16_hw_gemv_dec(N:int, K:int, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 BF16 GEMV (16B/lane global_load_dwordx4 + packed v_pk_fma_f32)."""
  waves = 4
  split_k_w = N < 256 and K % (waves * 512) == 0
  assert 1 <= T_v <= 8 and K % 512 == 0 and (split_k_w or N % waves == 0)
  out = _p(0, (1, T_v, N), out_dt)
  x_in = _p(1, (1, T_v, K), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, K // 4))
  w_in = _p(2, (N, K), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((N, K // 4))

  wg = UOp.range(N if split_k_w else (N // waves), 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  n_row = wg if split_k_w else (wg * waves + wave)
  k_iters = (K // (waves * 512)) if split_k_w else (K // 512)

  acc, ki = _reg((T_v,), 0.0), UOp.range(k_iters, 2)
  k4 = ((ki * waves + wave) if split_k_w else ki) * 128 + lane * 2
  w0, w1 = w_in[n_row, k4].load(), w_in[n_row, k4 + 1].load()
  k_d = UOp.group(*(acc[t].store(acc.after(ki)[t].load() + _dot8_bf16_bf16(x_in[t, k4].load(), x_in[t, k4 + 1].load(), w0, w1))
                    for t in range(T_v))).end(ki)
  w_sums = [_w_reduce(acc.after(k_d)[t].load(), 64, lane, Ops.ADD) for t in range(T_v)]
  if split_k_w:
    lds = UOp.alloc((T_v, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
    lds_r = lds.after(UOp.group(*(lds[t, wave.valid(lane.eq(0))].store(w_sums[t]) for t in range(T_v))).barrier())
    st = [out[0, t, n_row.valid(wave.eq(0) & lane.eq(0))].store(sum((lds_r[t, w].load() for w in range(waves)), F0).cast(out_dt))
          for t in range(T_v)]
  else:
    st = [out[0, t, n_row.valid(lane.eq(0))].store(w_sums[t].cast(out_dt)) for t in range(T_v)]
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_bf16_hw_gemv{'_s' if split_k_w else ''}{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_bf16_gemv_splitk_dec(N:int, K:int, split_k:int, x_dt:DType, T_v:int=1) -> UOp:
  """Split-K CDNA3 decode/verify BF16 GEMV (MFMA 16x16x16 handles T_v=1..16 tokens for free, saturates 256 WGs for MoE router)."""
  assert 1 <= T_v <= 16 and N % 16 == 0 and K % (split_k * 64) == 0
  k_per, waves = K // split_k, 4
  out, x_in, w_in = _p(0, (split_k, T_v, N), dtypes.float32), _p(1, (1, T_v, K), x_dt), _p(2, (N, K), dtypes.bfloat16)

  n_tiles = N // 16
  wg, wave, lane = UOp.range(split_k * n_tiles, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  sk, nt, col, lg = wg // n_tiles, wg % n_tiles, lane % 16, lane // 16
  n_row, t_s = nt * 16 + col, col.minimum(T_v - 1)

  acc, ki = _reg((4,), 0.0), UOp.range((k_per // 16) // waves, 2)
  k_base = sk * k_per + (ki * waves + wave) * 16 + lg * 4
  a_frag = UOp.stack(*(x_in[0, t_s, k_base + j].load().cast(dtypes.bfloat16) for j in range(4)))
  b_frag = UOp.stack(*(w_in[n_row, k_base + j].load() for j in range(4)))
  c_nxt = UOp.wmma(a_frag, b_frag, UOp.stack(*(acc.after(ki)[r].load() for r in range(4))), *MFMA_BF16)
  k_done = UOp.group(*(acc[r].store(c_nxt.index(_i32(r))) for r in range(4))).end(ki)

  lds = UOp.alloc((waves, T_v, 16), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_r = lds.after(UOp.group(*(lds[wave, (lg * 4 + r).minimum(T_v - 1).valid((lg * 4 + r) < T_v), col].store(acc.after(k_done)[r].load())
                                for r in range(4))).barrier())
  st_o = [out[sk, (lg * 4 + r).minimum(T_v - 1).valid(wave.eq(0) & ((lg * 4 + r) < T_v)), n_row].store(
    sum((lds_r[w, (lg * 4 + r).minimum(T_v - 1), col].load() for w in range(waves)), F0)) for r in range(4)]
  return UOp.group(*st_o).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_bf16_gemv_sk{'' if T_v == 1 else f'_t{T_v}'}"))

# ***** 4. MLA Prep, Projection & Sparse FlashMLA Attention *****

@functools.cache
def cdna_mla_kv_prep(kv_lora:int, rope:int, T_pad:int, N_phys:int, F_len:int, eps:float,
                     kva_dt:DType, w_dt:DType, cache_dt:DType, interleave:bool=True, has_vtok:bool=True, pos_off:int=0) -> UOp:
  """Fused c_kv RMSNorm + k_rope RoPE + in-place store into cache_k (1, 1, N_phys, kv_lora + rope)."""
  assert kv_lora % 64 == 0 and rope % 2 == 0 and rope <= 128
  epl, half_r = kv_lora // 64, rope // 2
  cache_k, kv_a = _p(0, (1, 1, N_phys, kv_lora + rope), cache_dt), _p(1, (1, T_pad, kv_lora + rope), kva_dt)
  w_kv, freqs, start_pos = _p(2, (kv_lora,), w_dt), _p(3, (F_len, rope), dtypes.float32), _v(4, "start_pos")
  vtok = _v(5, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(64, -1, AxisType.WARP)
  pos = start_pos + pos_off + tok
  ok = (tok < vtok) & (start_pos >= 0) & (pos < N_phys)
  pos_s, f_row = pos.maximum(0).minimum(N_phys - 1), pos.maximum(0).minimum(F_len - 1)

  vals = [ok.where(kv_a[0, tok, lane * epl + j].load().float(), F0) for j in range(epl)]
  inv = (_w_reduce(sum((v * v for v in vals), F0), 64, lane, Ops.ADD) * _f32(1.0 / kv_lora) + _f32(eps)).rsqrt()
  st = [cache_k[0, 0, pos_s, (lane * epl + j).valid(ok)].store((vals[j] * inv * w_kv[lane * epl + j].load().float()).cast(cache_dt))
        for j in range(epl)]

  r_ok, p_s = ok & (lane < half_r), lane.minimum(half_r - 1)
  d0, d1 = (p_s * 2, p_s * 2 + 1) if interleave else (p_s, half_r + p_s)
  o0, o1 = _rope_pair(r_ok.where(kv_a[0, tok, kv_lora + d0].load().float(), F0),
                      r_ok.where(kv_a[0, tok, kv_lora + d1].load().float(), F0), freqs, f_row, p_s, half_r)
  st.extend((cache_k[0, 0, pos_s, (kv_lora + d0).valid(r_ok)].store(o0.cast(cache_dt)),
             cache_k[0, 0, pos_s, (kv_lora + d1).valid(r_ok)].store(o1.cast(cache_dt))))
  return UOp.group(*st).end(lane, tok).sink(arg=_kinfo("cdna_mla_kv_prep"))

@functools.cache
def cdna_mla_q_cat_rope(H_loc:int, kv_lora:int, nope:int, rope:int, T_pad:int, F_len:int,
                        qn_dt:DType, q_dt:DType, out_dt:DType, interleave:bool=True, has_vtok:bool=True, pos_off:int=0) -> UOp:
  """Fuses q_nope_lat (1, H_loc, T_pad, kv_lora) + q_raw trailing RoPE -> q_full (1, H_loc, T_pad, kv_lora + rope)."""
  assert kv_lora % 64 == 0 and rope % 2 == 0 and rope <= 128
  epl, half_r, hd = kv_lora // 64, rope // 2, nope + rope
  out, q_lat, q_raw = _p(0, (1, H_loc, T_pad, kv_lora + rope), out_dt), _p(1, (1, H_loc, T_pad, kv_lora), qn_dt), _p(2, (1, T_pad, H_loc * hd), q_dt)
  freqs, start_pos = _p(3, (F_len, rope), dtypes.float32), _v(4, "start_pos")
  vtok = _v(5, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  wg, lane = UOp.range(T_pad * H_loc, 0, AxisType.GLOBAL), UOp.range(64, -1, AxisType.WARP)
  tok, h = wg // H_loc, wg % H_loc
  ok, f_row = (tok < vtok) & (start_pos >= 0), (start_pos + pos_off + tok).maximum(0).minimum(F_len - 1)
  st = [out[0, h, tok, (lane * epl + j).valid(ok)].store(q_lat[0, h, tok, lane * epl + j].load().cast(out_dt)) for j in range(epl)]
  r_ok, p_s = ok & (lane < half_r), lane.minimum(half_r - 1)
  d0, d1 = (p_s * 2, p_s * 2 + 1) if interleave else (p_s, half_r + p_s)
  q_off = h * hd + nope
  o0, o1 = _rope_pair(r_ok.where(q_raw[0, tok, q_off + d0].load().float(), F0),
                      r_ok.where(q_raw[0, tok, q_off + d1].load().float(), F0), freqs, f_row, p_s, half_r)
  st.extend((out[0, h, tok, (kv_lora + d0).valid(r_ok)].store(o0.cast(out_dt)),
             out[0, h, tok, (kv_lora + d1).valid(r_ok)].store(o1.cast(out_dt))))
  return UOp.group(*st).end(lane, wg).sink(arg=_kinfo("cdna_mla_q_cat_rope"))

@functools.cache
def cdna_mla_qa_bf16_kv_prep_dec(q_lora:int, kv_lora:int, rope:int, N_phys:int, frq_len:int, eps:float,
                                 qa_dt:DType, kva_dt:DType, qw_dt:DType, kvw_dt:DType, cache_dt:DType,
                                 interleave:bool, T_v:int=1, pos_off:int=0) -> UOp:
  """Fused 2*T_v-WG parallel decode/verify kernel: even WGs run pure BF16 q_a RMSNorm, odd WGs run kv_a RMSNorm+RoPE+cache write."""
  assert 1 <= T_v <= 8 and q_lora % 256 == 0 and kv_lora % 256 == 0 and rope % 2 == 0 and rope <= 128
  epl_q, epl_kv, r_half = q_lora // 256, kv_lora // 256, rope // 2
  qa_h, cache_k = _p(0, (1, T_v, q_lora), dtypes.bfloat16), _p(1, (1, 1, N_phys, kv_lora + rope), cache_dt)
  qa_in, qw_in = _p(2, (1, T_v, q_lora), qa_dt), _p(3, (q_lora,), qw_dt)
  kva_in, kvw_in = _p(4, (1, T_v, kv_lora + rope), kva_dt), _p(5, (kv_lora,), kvw_dt)
  freqs, start_pos = _p(6, (frq_len, rope), dtypes.float32), _v(7, "start_pos")

  wg, wave, lane = UOp.range(2 * T_v, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, tok, kind = wave * 64 + lane, wg // 2, wg % 2
  is_qa, is_kv = kind.eq(0), kind.eq(1)

  q_vals = [is_qa.where(qa_in[0, tok, tid * epl_q + j].load().float(), F0) for j in range(epl_q)]
  k_vals = [is_kv.where(kva_in[0, tok, tid * epl_kv + j].load().float(), F0) for j in range(epl_kv)]
  tot_ss = _wg_reduce(is_qa.where(sum((v * v for v in q_vals), F0), sum((v * v for v in k_vals), F0)), wave, lane, 4, Ops.ADD)
  inv = (tot_ss * is_qa.where(_f32(1.0 / q_lora), _f32(1.0 / kv_lora)) + _f32(eps)).rsqrt()

  st = [qa_h[0, tok, (tid * epl_q + j).valid(is_qa)].store((q_vals[j] * inv * qw_in[tid * epl_q + j].load().float()).cast(dtypes.bfloat16))
        for j in range(epl_q)]
  pos_t = start_pos + pos_off + tok
  ok_pos, pos_s = is_kv & (start_pos >= 0) & (pos_t < N_phys), pos_t.maximum(0).minimum(N_phys - 1)
  for j in range(epl_kv):
    st.append(cache_k[0, 0, pos_s.valid(ok_pos), tid * epl_kv + j].store((k_vals[j] * inv * kvw_in[tid * epl_kv + j].load().float()).cast(cache_dt)))
  r_ok, r_s, f_pos = ok_pos & (tid < r_half), tid.minimum(r_half - 1), pos_t.maximum(0).minimum(frq_len - 1)
  idx0, idx1 = (r_s * 2, r_s * 2 + 1) if interleave else (r_s, r_s + r_half)
  o0, o1 = _rope_pair(r_ok.where(kva_in[0, tok, kv_lora + idx0].load().float(), F0),
                      r_ok.where(kva_in[0, tok, kv_lora + idx1].load().float(), F0), freqs, f_pos, r_s, r_half)
  st.extend((cache_k[0, 0, pos_s.valid(r_ok), kv_lora + idx0].store(o0.cast(cache_dt)),
             cache_k[0, 0, pos_s.valid(r_ok), kv_lora + idx1].store(o1.cast(cache_dt))))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_qa_bf_kv_prep{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_mla_qb_hw_dec(H_loc:int, q_lora:int, nope:int, rope:int, kv_lora:int, F_len:int,
                       block_n:int, block_k:int, out_dt:DType, interleave:bool=True, T_v:int=1, pos_off:int=0) -> UOp:
  """100% coalesced K-major T=1..8 q_b FP8 GEMV (BF16 q_a_n) -> BF16 q_nope + RoPE into q_full[..., kv_lora:]."""
  waves = 4
  assert 1 <= T_v <= 8 and nope % waves == 0 and rope % waves == 0 and q_lora % 1024 == 0 and block_k == 128 and block_n in (64, 128)
  hd, half_r, nope_wgs, rope_wgs = nope + rope, rope // 2, nope // waves, rope // waves
  wgs_per_h, k_blks, n_sblks, k_iters = nope_wgs + rope_wgs, q_lora // block_k, math.ceil((H_loc * hd) / block_n), q_lora // 1024

  q_nope, q_full = _p(0, (H_loc, T_v, nope), dtypes.bfloat16), _p(1, (1, H_loc, T_v, kv_lora + rope), out_dt)
  x_in = _p(2, (1, T_v, q_lora), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, q_lora // 4))
  w_q = _p(3, (1, H_loc * hd, q_lora), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((H_loc * hd, q_lora // 8))
  w_s, freqs, start_pos = _p(4, (1, n_sblks, k_blks), dtypes.float32), _p(5, (F_len, rope), dtypes.float32), _v(6, "start_pos")

  wg, wave, lane = UOp.range(H_loc * wgs_per_h, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  h, hw = wg // wgs_per_h, wg % wgs_per_h
  is_nope, rw = hw < nope_wgs, (hw - nope_wgs).maximum(0).minimum(rope_wgs - 1)
  r_rope = (nope + rw * 4 + wave) if interleave else (nope + rw * 2 + (wave // 2) + (wave % 2) * half_r)
  r_in_h = is_nope.where(hw.minimum(nope_wgs - 1) * 4 + wave, r_rope)
  n_row = h * hd + r_in_h
  nb, sub_blk = n_row // block_n, lane // 8

  acc, ki = _reg((T_v,), 0.0), UOp.range(k_iters, 2)
  kb, k8 = ki * 8 + sub_blk, ki * 128 + lane * 2
  w0, w1, ws_v = w_q[n_row, k8].load(), w_q[n_row, k8 + 1].load(), w_s[0, nb, kb].load()
  k_d = UOp.group(*(acc[t].store(acc.after(ki)[t].load() + (
    _dot8_bf16_fp8(x_in[t, k8 * 2].load(), x_in[t, k8 * 2 + 1].load(), w0) +
    _dot8_bf16_fp8(x_in[t, (k8 + 1) * 2].load(), x_in[t, (k8 + 1) * 2 + 1].load(), w1)) * ws_v) for t in range(T_v))).end(ki)
  td_z = _fp8_typedef_zero(lane)
  vals = [_w_reduce(acc.after(k_d)[t].load(), 64, lane, Ops.ADD) + (td_z if t == 0 else F0) for t in range(T_v)]
  lds = UOp.alloc((T_v, waves), dtypes.float32, addrspace=AddrSpace.LOCAL)
  lds_r = lds.after(UOp.group(*(lds[t, wave.valid(lane.eq(0))].store(vals[t]) for t in range(T_v))).barrier())

  pair_id, p_base, rope_d = rw * 2 + (wave // 2), (wave // 2) * 2, (r_rope - nope).maximum(0).minimum(rope - 1)
  st_o = []
  for t in range(T_v):
    f_row = (start_pos + pos_off + t).maximum(0).minimum(F_len - 1)
    o0, o1 = _rope_pair(lds_r[t, p_base].load(), lds_r[t, p_base + 1].load(), freqs, f_row, pair_id, half_r)
    st_o.append(q_nope[h, t, r_in_h.minimum(nope - 1).valid(is_nope & lane.eq(0))].store(vals[t].cast(dtypes.bfloat16)))
    st_o.append(q_full[0, h, t, (kv_lora + rope_d).valid(is_nope.logical_not() & lane.eq(0) & (start_pos >= 0))].store(
      (wave % 2).eq(0).where(o0, o1).cast(out_dt)))
  return UOp.group(*st_o).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_mla_qb_hw_dec{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_mla_kb_hw_dec(H_loc:int, kv_lora:int, nope:int, rope:int, block_n:int, block_k:int, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 k_b FP8 GEMV (BF16 q_nope, any nope%64==0) writing q_full[..., :kv_lora] in-place."""
  waves, rows_per_wg = 4, 32
  assert 1 <= T_v <= 8 and nope % 64 == 0 and block_k == 64 and kv_lora % rows_per_wg == 0 and block_n in (64, 128)
  k_blks, n_sblks = nope // block_k, math.ceil(kv_lora / block_n)

  q_full = _p(0, (1, H_loc, T_v, kv_lora + rope), out_dt)
  x_in = _p(1, (H_loc, T_v, nope), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((H_loc, T_v, nope // 4))
  w_q = _p(2, (H_loc, kv_lora, nope), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((H_loc, kv_lora, nope // 8))
  w_s = _p(3, (H_loc, n_sblks, k_blks), dtypes.float32)

  n_wgs = kv_lora // rows_per_wg
  wg, wave, lane = UOp.range(H_loc * n_wgs, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  h, nw, sub_g, sub_l = wg // n_wgs, wg % n_wgs, lane // 8, lane % 8
  n_row = nw * rows_per_wg + wave * 8 + sub_g
  nb, tots = n_row // block_n, [F0 for _ in range(T_v)]
  for kb in range(k_blks):
    k8 = kb * 8 + sub_l
    wu, ws_v = w_q[h, n_row, k8].load(), w_s[h, nb, kb].load()
    for t in range(T_v): tots[t] = tots[t] + _dot8_bf16_fp8(x_in[h, t, k8 * 2].load(), x_in[h, t, k8 * 2 + 1].load(), wu) * ws_v
  td_z = _fp8_typedef_zero(lane)
  return UOp.group(*(q_full[0, h, t, n_row.valid(sub_l.eq(0))].store((_w_reduce(tots[t], 8, op=Ops.ADD) + (td_z if t == 0 else F0)).cast(out_dt))
                     for t in range(T_v))).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_mla_kb_hw_dec{'' if T_v == 1 else f'_t{T_v}'}"))

def _mla_attn_core(q_p:UOp, cache_k:UOp, idx_sel:UOp|None, *, H_loc:int, kv_lora:int, rope:int, N_phys:int, K_sel:int,
                   use_idx:int, attn_scale:float, tok:UOp, hb:UOp, pos_t:UOp, ok_tok:UOp,
                   t_start:UOp, n_ti:UOp, n_kv:UOp, wave:UOp, lane:UOp) -> tuple[UOp, UOp, UOp, UOp]:
  """Shared 4-wave MFMA FlashMLA body: 4 waves split D_k=kv_lora+rope and D_v=kv_lora, share 18KB K_lds."""
  D_k, D_v = kv_lora + rope, kv_lora
  assert D_k % 64 == 0 and D_v % 64 == 0
  dk_w, dv_w = (D_k // 4) // 16, (D_v // 4) // 16
  col, lg, tid = lane % 16, lane // 16, wave * 64 + lane
  h_q = hb * 16 + col
  hq_ok, hq_s = ok_tok & (h_q < H_loc), h_q.minimum(H_loc - 1)

  q_reg, dq = UOp.alloc((dk_w, 4), dtypes.bfloat16, addrspace=AddrSpace.REG), UOp.range(dk_w, 10)
  d_q0 = wave * (dk_w * 16) + dq * 16 + lg * 4
  q_r = q_reg.after(UOp.group(*(q_reg[dq, j].store(
    hq_ok.where(q_p[0, hq_s, tok, d_q0 + j].load().cast(dtypes.bfloat16), UOp.const(0.0, dtypes.bfloat16))) for j in range(4))).end(dq))

  fneg, scale_l2 = _f32(-1e30), _f32(LOG2E * attn_scale)
  m_r, l_r, o_acc = _reg((4,), -1e30), _reg((4,), 0.0), _reg((dv_w, 4), 0.0)
  k_stride, d4_cols = D_k + 8, D_k // 4
  k_lds = UOp.alloc((16, k_stride), dtypes.bfloat16, addrspace=AddrSpace.LOCAL)
  v_lds = UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  s_lds = UOp.alloc((4, 16, 16), dtypes.float32, addrspace=AddrSpace.LOCAL)
  p_lds = UOp.alloc((16, 16), dtypes.bfloat16, addrspace=AddrSpace.LOCAL)

  ti = UOp.range(n_ti, 11)
  tile_base, k_prev, v_prev = (t_start + ti) * 16, k_lds.after(ti), v_lds.after(ti)
  kv_i_t = tile_base + tid
  if use_idx:
    assert idx_sel is not None
    in_b = ok_tok & (tid < 16) & (kv_i_t < n_kv)
    raw_s = in_b.where(idx_sel[0, 0, tok, kv_i_t.maximum(0).minimum(K_sel - 1)].load(), _i32(-1))
    slot_t = (in_b & (raw_s >= 0) & (raw_s <= pos_t) & (raw_s < N_phys)).where(raw_s, _i32(-1))
  else:
    slot_t = (ok_tok & (tid < 16) & (kv_i_t < n_kv) & (kv_i_t <= pos_t) & (kv_i_t < N_phys)).where(kv_i_t, _i32(-1))
  v_cur = v_lds.after(v_prev[tid.valid(tid < 16)].store(slot_t).barrier())

  cache_u64 = cache_k.flatten().bitcast(dtypes.uint64).reshape((N_phys, D_k // 4)) if cache_k.dtype == dtypes.bfloat16 else None
  k_lds_u64 = k_lds.flatten().bitcast(dtypes.uint64).reshape((16, k_stride // 4)) if cache_u64 is not None else None
  li = UOp.range((16 * d4_cols + 255) // 256, 12)
  lidx = tid + li * 256
  kr, d4 = lidx // d4_cols, lidx % d4_cols
  l_in, sl = kr < 16, v_cur[kr.minimum(15)].load()
  l_ok, sl_s = l_in & (sl >= 0), sl.maximum(0).minimum(N_phys - 1)
  if cache_u64 is not None and k_lds_u64 is not None:
    b_k = k_lds_u64.after(ti)[kr.valid(l_in), d4].store(l_ok.where(cache_u64[sl_s, d4].load(), UOp.const(0, dtypes.uint64))).end(li).barrier()
  else:
    b_k = UOp.group(*(k_prev[kr.valid(l_in), d4 * 4 + j].store(
      l_ok.where(cache_k[0, 0, sl_s, d4 * 4 + j].load().cast(dtypes.bfloat16), UOp.const(0.0, dtypes.bfloat16))) for j in range(4))).end(li).barrier()
  k_cur = k_lds.after(b_k)

  s_acc = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  s_init, dk = UOp.group(*(s_acc.after(b_k)[r].store(F0) for r in range(4))), UOp.range(dk_w, 13)
  d_k0 = wave * (dk_w * 16) + dk * 16 + lg * 4
  c_n = UOp.wmma(UOp.stack(*(q_r[dk, j].load() for j in range(4))), UOp.stack(*(k_cur[col, d_k0 + j].load() for j in range(4))),
                 UOp.stack(*(s_acc.after(s_init, dk)[r].load() for r in range(4))), *MFMA_BF16)
  qk_done = UOp.group(*(s_acc[r].store(c_n.index(_i32(r))) for r in range(4))).end(dk)

  s_cur = s_lds.after(UOp.group(*(s_lds.after(ti)[wave, lg * 4 + r, col].store(s_acc.after(qk_done)[r].load()) for r in range(4))).barrier())
  kv_valid = v_cur[col].load() >= 0
  p_prev, m_prev, l_prev, o_prev = p_lds.after(ti), m_r.after(ti), l_r.after(ti), o_acc.after(ti)
  p_st, m_st, l_st, o_scale_st = [], [], [], []
  for r in range(4):
    h_r = lg * 4 + r
    s_v = kv_valid.where(sum((s_cur[w, h_r, col].load() for w in range(4)), F0) * scale_l2, fneg)
    m_old = m_prev[r].load()
    m_new = _fast_fmax(m_old, _w_reduce(s_v, 16, op=Ops.MAX))
    alpha = (m_old > _f32(-1e20)).where(_fast_exp2(m_old - m_new), F0)
    p_v = kv_valid.where(_fast_exp2(s_v - m_new), F0)
    m_st.append(m_r[r].store(m_new))
    l_st.append(l_r[r].store(l_prev[r].load() * alpha + _w_reduce(p_v, 16, op=Ops.ADD)))
    p_st.append(p_prev[h_r.valid(wave.eq(0)), col].store(p_v.cast(dtypes.bfloat16)))
    for dt in range(dv_w): o_scale_st.append(o_acc[dt, r].store(o_prev[dt, r].load() * alpha))
  b_p = UOp.group(*p_st, *m_st, *l_st, *o_scale_st).barrier()
  p_cur, o_mid = p_lds.after(b_p), o_acc.after(b_p)

  pa_f, pv_st = UOp.stack(*(p_cur[col, lg * 4 + j].load() for j in range(4))), []
  for dt in range(dv_w):
    d_v = wave * (dv_w * 16) + dt * 16 + col
    o_c = UOp.wmma(pa_f, UOp.stack(*(k_cur[lg * 4 + j, d_v].load() for j in range(4))),
                   UOp.stack(*(o_mid[dt, r].load() for r in range(4))), *MFMA_BF16)
    for r in range(4): pv_st.append(o_acc[dt, r].store(o_c.index(_i32(r))))
  t_done = UOp.group(*pv_st).barrier().end(ti)
  return o_acc.after(t_done), m_r.after(t_done), l_r.after(t_done), t_done

@functools.cache
def cdna_mla_attn_dec(H_loc:int, kv_lora:int, rope:int, N_phys:int, K_sel:int, use_idx:int, C:int,
                      attn_scale:float, q_dt:DType, cache_dt:DType, T_v:int=1, pos_off:int=0) -> UOp:
  """CDNA3 decode/verify split-KV sparse FlashMLA using v_mfma_f32_16x16x16_bf16."""
  h_blks, dv_w = (H_loc + 15) // 16, (kv_lora // 4) // 16
  part, stats = _p(0, (C, T_v, H_loc, kv_lora), dtypes.float32), _p(1, (C, T_v, H_loc, 2), dtypes.float32)
  q_p, cache_k = _p(2, (1, H_loc, T_v, kv_lora + rope), q_dt), _p(3, (1, 1, N_phys, kv_lora + rope), cache_dt)
  idx_sel = _p(4, (1, 1, T_v, K_sel), dtypes.int32) if use_idx else None
  start_pos = _v(5 if use_idx else 4, "start_pos")

  wg, wave, lane = UOp.range(T_v * C * h_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, rem, col, lg = wg // (C * h_blks), wg % (C * h_blks), lane % 16, lane // 16
  ci, hb = rem % C, rem // C
  ok_tok, pos_t = start_pos >= 0, start_pos.maximum(0) + pos_off + tok
  n_kv = (pos_t + 1).minimum(K_sel if use_idx else N_phys)
  tot_tiles = (n_kv + 15) // 16
  t_per_c = (tot_tiles + C - 1) // C
  t_start = ci * t_per_c
  n_ti = ok_tok.where((tot_tiles - t_start).maximum(0).minimum(t_per_c), _i32(0))

  o_f, m_f, l_f, _ = _mla_attn_core(
    q_p, cache_k, idx_sel, H_loc=H_loc, kv_lora=kv_lora, rope=rope, N_phys=N_phys, K_sel=K_sel,
    use_idx=use_idx, attn_scale=attn_scale, tok=tok, hb=hb, pos_t=pos_t, ok_tok=ok_tok,
    t_start=t_start, n_ti=n_ti, n_kv=n_kv, wave=wave, lane=lane)

  st = []
  for r in range(4):
    h_idx = hb * 16 + lg * 4 + r
    h_ok, h_s = h_idx < H_loc, h_idx.minimum(H_loc - 1)
    for dt in range(dv_w): st.append(part[ci, tok, h_s.valid(h_ok), wave * (dv_w * 16) + dt * 16 + col].store(o_f[dt, r].load()))
    st.append(stats[ci, tok, h_s.valid(h_ok & wave.eq(0) & col.eq(0)), 0].store(m_f[r].load()))
    st.append(stats[ci, tok, h_s.valid(h_ok & wave.eq(0) & col.eq(0)), 1].store(l_f[r].load()))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_mla_attn_dec{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_mla_attn_combine(H_loc:int, kv_lora:int, C:int, out_dt:DType, T_v:int=1) -> UOp:
  """Combines C split-KV FlashMLA decode/verify chunks -> (1, H_loc, T_v, kv_lora)."""
  assert 1 <= T_v <= 8 and kv_lora % 64 == 0
  epl = kv_lora // 64
  out = _p(0, (1, H_loc, T_v, kv_lora), out_dt)
  part, stats = _p(1, (C, T_v, H_loc, kv_lora), dtypes.float32), _p(2, (C, T_v, H_loc, 2), dtypes.float32)
  wg, lane = UOp.range(T_v * H_loc, 0, AxisType.GLOBAL), UOp.range(64, -1, AxisType.WARP)
  tok, h = wg // H_loc, wg % H_loc
  vals, _ = _mla_splitk_combine(part, stats, tok, h, C, [lane * epl + j for j in range(epl)], 1)
  return UOp.group(*(out[0, h, tok, lane * epl + j].store(vals[j].cast(out_dt)) for j in range(epl))).end(lane, wg).sink(
    arg=_kinfo(f"cdna_mla_combine{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_mla_combine_vb_bf16_dec(H_loc:int, kv_lora:int, v_head:int, C:int, bn_v:int, bk_v:int, T_v:int=1) -> UOp:
  """Fused FlashMLA combine (C splits) + coalesced v_b FP8 GEMV -> BF16 (1, T_v, H_loc * v_head) with 0 FP8 quant."""
  assert 1 <= T_v <= 8 and kv_lora == 512 and bk_v == 128 and v_head % 32 == 0 and bn_v in (64, 128)
  n_blks, waves = v_head // 32, 8
  out = _p(0, (1, T_v, H_loc * v_head), dtypes.bfloat16)
  part, stats = _p(1, (C, T_v, H_loc, kv_lora), dtypes.float32), _p(2, (C, T_v, H_loc, 2), dtypes.float32)
  vb_q = _p(3, (H_loc, v_head, kv_lora), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((H_loc, v_head, kv_lora // 8))
  vb_s = _p(4, (H_loc, math.ceil(v_head / bn_v), kv_lora // bk_v), dtypes.float32)

  wg, wave, lane = UOp.range(T_v * H_loc * n_blks, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, rem, tid = wg // (H_loc * n_blks), wg % (H_loc * n_blks), wave * 64 + lane
  h, blk = rem // n_blks, rem % n_blks

  ol_lds = UOp.alloc((kv_lora,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  (ol_val,), _ = _mla_splitk_combine(part, stats, tok, h, C, [tid], 2)
  ol_r = ol_lds.after(ol_lds[tid].store(ol_val).barrier())

  kb, x_v, td_z, st = lane // 16, [ol_r[lane * 8 + j].load() for j in range(8)], _fp8_typedef_zero(lane), []
  for r in range(4):
    n_row = blk * 32 + wave * 4 + r
    val = _w_reduce(_dot8_f32_fp8(x_v, vb_q[h, n_row, lane].load()) * vb_s[h, n_row // bn_v, kb].load(), 64, lane, Ops.ADD) + (td_z if r == 0 else F0)
    st.append(out[0, tok, (h * v_head + n_row).valid(lane.eq(0))].store(val.cast(dtypes.bfloat16)))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_mla_comb_vb_bf{'' if T_v == 1 else f'_t{T_v}'}"))

@functools.cache
def cdna_mla_attn_prefill(H_loc:int, kv_lora:int, rope:int, T_pad:int, N_phys:int, K_sel:int, use_idx:int,
                          attn_scale:float, q_dt:DType, cache_dt:DType, out_dt:DType) -> UOp:
  """CDNA3 prefill sparse FlashMLA using v_mfma_f32_16x16x16_bf16 (O(K_sel) at 32k/64k)."""
  h_blks, dv_w = (H_loc + 15) // 16, (kv_lora // 4) // 16
  out = _p(0, (1, H_loc, T_pad, kv_lora), out_dt)
  q_p, cache_k = _p(1, (1, H_loc, T_pad, kv_lora + rope), q_dt), _p(2, (1, 1, N_phys, kv_lora + rope), cache_dt)
  idx_sel = _p(3, (1, 1, T_pad, K_sel), dtypes.int32) if use_idx else None
  start_pos, vtok = _v(4 if use_idx else 3, "start_pos"), _v(5 if use_idx else 4, "vtok")

  wg, wave, lane = UOp.range(T_pad * h_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, hb, col, lg = wg // h_blks, wg % h_blks, lane % 16, lane // 16
  ok_tok, pos_t = (tok < vtok) & (start_pos >= 0), start_pos.maximum(0) + tok
  n_kv = (pos_t + 1).minimum(K_sel if use_idx else N_phys)
  o_f, _, l_f, _ = _mla_attn_core(
    q_p, cache_k, idx_sel, H_loc=H_loc, kv_lora=kv_lora, rope=rope, N_phys=N_phys, K_sel=K_sel,
    use_idx=use_idx, attn_scale=attn_scale, tok=tok, hb=hb, pos_t=pos_t, ok_tok=ok_tok,
    t_start=_i32(0), n_ti=ok_tok.where((n_kv + 15) // 16, _i32(0)), n_kv=n_kv, wave=wave, lane=lane)

  st = []
  for r in range(4):
    h_idx = hb * 16 + lg * 4 + r
    h_ok, h_s, inv_l = ok_tok & (h_idx < H_loc), h_idx.minimum(H_loc - 1), _f32(1.0) / _fast_fmax(l_f[r].load(), _f32(1e-30))
    for dt in range(dv_w): st.append(out[0, h_s.valid(h_ok), tok, wave * (dv_w * 16) + dt * 16 + col].store((o_f[dt, r].load() * inv_l).cast(out_dt)))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo("cdna_mla_attn_pf", zero_est=True))

# ***** 5. Sparse Indexer & Histogram Radix TopK *****

@functools.cache
def cdna_indexer_k_prep(idx_d:int, rope:int, T_pad:int, N_phys:int, F_len:int, eps:float,
                        ik_dt:DType, w_dt:DType, b_dt:DType, cache_dt:DType, interleave:bool=True,
                        has_vtok:bool=True, pos_off:int=0) -> UOp:
  """Fused LayerNorm + leading RoPE + in-place store into cache_kg (1, N_phys, idx_d)."""
  assert idx_d == 128 and rope % 2 == 0 and rope <= idx_d and interleave
  half_r = rope // 2
  cache_kg, ik_in = _p(0, (1, N_phys, idx_d), cache_dt), _p(1, (1, T_pad, idx_d), ik_dt)
  w_ln, b_ln, freqs, start_pos = _p(2, (idx_d,), w_dt), _p(3, (idx_d,), b_dt), _p(4, (F_len, rope), dtypes.float32), _v(5, "start_pos")
  vtok = _v(6, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  tok, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(64, -1, AxisType.WARP)
  pos = start_pos + pos_off + tok
  ok = (tok < vtok) & (start_pos >= 0) & (pos < N_phys)
  pos_s, f_row = pos.maximum(0).minimum(N_phys - 1), pos.maximum(0).minimum(F_len - 1)

  v0, v1 = ok.where(ik_in[0, tok, lane * 2].load().float(), F0), ok.where(ik_in[0, tok, lane * 2 + 1].load().float(), F0)
  mean = _w_reduce(v0 + v1, 64, lane, Ops.ADD) * _f32(1.0 / idx_d)
  d0, d1 = v0 - mean, v1 - mean
  inv = (_w_reduce(d0 * d0 + d1 * d1, 64, lane, Ops.ADD) * _f32(1.0 / idx_d) + _f32(eps)).rsqrt()
  y0 = d0 * inv * w_ln[lane * 2].load().float() + b_ln[lane * 2].load().float()
  y1 = d1 * inv * w_ln[lane * 2 + 1].load().float() + b_ln[lane * 2 + 1].load().float()
  r0, r1 = _rope_pair(y0, y1, freqs, f_row, lane.minimum(half_r - 1), half_r)
  in_r = lane < half_r
  return UOp.group(
    cache_kg[0, pos_s, (lane * 2).valid(ok)].store(in_r.where(r0, y0).cast(cache_dt)),
    cache_kg[0, pos_s, (lane * 2 + 1).valid(ok)].store(in_r.where(r1, y1).cast(cache_dt))).end(lane, tok).sink(arg=_kinfo("cdna_indexer_k_prep"))

@functools.cache
def cdna_indexer_q_rope(H_idx:int, idx_d:int, rope:int, T_pad:int, F_len:int, iq_dt:DType) -> UOp:
  """Pre-apply leading interleaved RoPE to indexer Q into head-major coalesced (1, H_idx, T_pad, idx_d) bf16."""
  assert idx_d % 2 == 0 and rope % 2 == 0 and rope <= idx_d
  half_r, d_pairs = rope // 2, idx_d // 2
  out, iq_in, freqs = _p(0, (1, H_idx, T_pad, idx_d), dtypes.bfloat16), _p(1, (1, T_pad, H_idx * idx_d), iq_dt), _p(2, (F_len, rope), dtypes.float32)
  start_pos, vtok = _v(3, "start_pos"), _v(4, "vtok")

  wg, lane, pi = UOp.range(T_pad * H_idx, 0, AxisType.GLOBAL), UOp.range(64, -1, AxisType.WARP), UOp.range((d_pairs + 63) // 64, 1)
  tok, ih = wg // H_idx, wg % H_idx
  dp = pi * 64 + lane
  p_ok, dp_s, f_row = (tok < vtok) & (start_pos >= 0) & (dp < d_pairs), dp.minimum(d_pairs - 1), (start_pos + tok).maximum(0).minimum(F_len - 1)
  x0 = p_ok.where(iq_in[0, tok, ih * idx_d + dp_s * 2].load().float(), F0)
  x1 = p_ok.where(iq_in[0, tok, ih * idx_d + dp_s * 2 + 1].load().float(), F0)
  r0, r1 = _rope_pair(x0, x1, freqs, f_row, dp_s.minimum(half_r - 1), half_r)
  in_r = dp_s < half_r
  return UOp.group(
    out[0, ih, tok, (dp_s * 2).valid(p_ok)].store(in_r.where(r0, x0).cast(dtypes.bfloat16)),
    out[0, ih, tok, (dp_s * 2 + 1).valid(p_ok)].store(in_r.where(r1, x1).cast(dtypes.bfloat16))).end(pi, lane, wg).sink(arg=_kinfo("cdna_idx_q_rope"))

@functools.cache
def cdna_indexer_q_rope_scores(H_idx:int, idx_d:int, rope:int, T_pad:int, N_phys:int, F_len:int,
                               iq_dt:DType, proj_dt:DType, cache_dt:DType, has_vtok:bool=True, pos_off:int=0) -> UOp:
  """Fused indexer Q leading interleaved RoPE + v_mfma_f32_16x16x16_bf16 (iq @ kg.T) + relu*proj head sum (128 keys/WG)."""
  assert H_idx % 16 == 0 and idx_d % 16 == 0 and N_phys % 64 == 0 and rope % 2 == 0 and rope <= idx_d
  h_tiles, k_tiles, half_r = H_idx // 16, idx_d // 16, rope // 2
  n_kt_wg = 2 if (N_phys % 128 == 0 and N_phys >= 256) else 1
  k_per_wg, scale = 64 * n_kt_wg, (H_idx * idx_d) ** -0.5

  scores = _p(0, (1, 1, T_pad, N_phys), dtypes.float32)
  iq_raw, cache_kg, proj = _p(1, (1, T_pad, H_idx * idx_d), iq_dt), _p(2, (1, N_phys, idx_d), cache_dt), _p(3, (1, T_pad, H_idx), proj_dt)
  freqs, start_pos = _p(4, (F_len, rope), dtypes.float32), _v(5, "start_pos")
  vtok = _v(6, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  s_blks = N_phys // k_per_wg
  wg, wave, lane = UOp.range(T_pad * s_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, sb, col, lg, tid = wg // s_blks, wg % s_blks, lane % 16, lane // 16, wave * 64 + lane
  pos_t, s0 = start_pos + pos_off + tok, sb * k_per_wg
  blk_active, f_row = (tok < vtok) & (start_pos >= 0) & (s0 <= pos_t), pos_t.maximum(0).minimum(F_len - 1)

  iq_lds, n_pairs = UOp.alloc((H_idx, idx_d), dtypes.bfloat16, addrspace=AddrSpace.LOCAL), (H_idx * idx_d) // 2
  p_iters = (n_pairs + 255) // 256
  pi = UOp.range(blk_active.where(_i32(p_iters), _i32(0)) if s_blks > 1 else p_iters, 2)
  pidx = tid + pi * 256
  p_ok, p_s = (pidx < n_pairs) if s_blks > 1 else (blk_active & (pidx < n_pairs)), pidx.minimum(n_pairs - 1)
  ih, d_pair = p_s // (idx_d // 2), p_s % (idx_d // 2)
  x0 = p_ok.where(iq_raw[0, tok, ih * idx_d + d_pair * 2].load().float(), F0)
  x1 = p_ok.where(iq_raw[0, tok, ih * idx_d + d_pair * 2 + 1].load().float(), F0)
  r0, r1 = _rope_pair(x0, x1, freqs, f_row, d_pair.minimum(half_r - 1), half_r)
  in_r = d_pair < half_r
  iq_r = iq_lds.after(UOp.group(
    iq_lds[ih.valid(p_ok), d_pair * 2].store(in_r.where(r0, x0).cast(dtypes.bfloat16)),
    iq_lds[ih.valid(p_ok), d_pair * 2 + 1].store(in_r.where(r1, x1).cast(dtypes.bfloat16))).end(pi).barrier())

  s_cols = [s0 + kn * 64 + wave * 16 + col for kn in range(n_kt_wg)]
  sum_r = _reg((n_kt_wg,), 0.0)
  ht = UOp.range(blk_active.where(_i32(h_tiles), _i32(0)) if s_blks > 1 else h_tiles, 3)
  h0 = ht * 16
  acc = UOp.alloc((n_kt_wg, 4), dtypes.float32, addrspace=AddrSpace.REG)
  a_init, kt = UOp.group(*(acc.after(ht)[kn, r].store(F0) for kn in range(n_kt_wg) for r in range(4))), UOp.range(k_tiles, 4)
  k0 = kt * 16 + lg * 4
  a_frag, st_k = UOp.stack(*(iq_r[h0 + col, k0 + j].load() for j in range(4))), []
  for kn in range(n_kt_wg):
    b_frag = UOp.stack(*(cache_kg[0, s_cols[kn], k0 + j].load().cast(dtypes.bfloat16) for j in range(4)))
    c_nxt = UOp.wmma(a_frag, b_frag, UOp.stack(*(acc.after(a_init, kt)[kn, r].load() for r in range(4))), *MFMA_BF16)
    for r in range(4): st_k.append(acc[kn, r].store(c_nxt.index(_i32(r))))
  acc_f = acc.after(UOp.group(*st_k).end(kt))
  wps = [proj[0, tok, h0 + lg * 4 + r].load().float() * _f32(scale) for r in range(4)]
  h_done = UOp.group(*(sum_r[kn].store(sum_r.after(ht)[kn].load() + sum((_fast_fmax(acc_f[kn, r].load(), F0) * wps[r] for r in range(4)), F0))
                       for kn in range(n_kt_wg))).end(ht)

  st_out = []
  for kn in range(n_kt_wg):
    v = sum_r.after(h_done)[kn].load()
    v = v + _lane_xor(v, 16)
    v = v + _ds_bpermute((lane ^ 32).cast(dtypes.int32) << 2, v)
    st_out.append(scores[0, 0, tok, s_cols[kn].valid(lg.eq(0))].store((blk_active & (s_cols[kn] <= pos_t)).where(v, NINF)))
  return UOp.group(*st_out).end(lane, wave, wg).sink(arg=_kinfo("cdna_idx_scores", zero_est=True))

@functools.cache
def cdna_indexer_scores_pf(H_idx:int, idx_d:int, T_pad:int, N_phys:int, proj_dt:DType, cache_dt:DType) -> UOp:
  """Tiled BM=64 (or 32), BN=64 prefill indexer MFMA scorer: coalesced head-major Q + LDS Q/K reuse (2x2 MFMA/wave)."""
  assert T_pad % 32 == 0 and N_phys % 64 == 0 and idx_d % 16 == 0
  BM, BN, k_tiles = (32 if T_pad == 32 else 64), 64, idx_d // 16
  wm_tiles, wn_tiles, scale = BM // 32, 2, (H_idx * idx_d) ** -0.5

  scores, iq_r = _p(0, (1, 1, T_pad, N_phys), dtypes.float32), _p(1, (1, H_idx, T_pad, idx_d), dtypes.bfloat16)
  cache_kg, proj = _p(2, (1, N_phys, idx_d), cache_dt), _p(3, (1, T_pad, H_idx), proj_dt)
  start_pos, vtok = _v(4, "start_pos"), _v(5, "vtok")

  m_tiles, s_blks = T_pad // BM, N_phys // BN
  wg, wave, lane = UOp.range(m_tiles * s_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  mt, sb, wm, wn, col, lg, tid = wg // s_blks, wg % s_blks, wave // 2, wave % 2, lane % 16, lane // 16, wave * 64 + lane
  t0, s0 = mt * BM, sb * BN
  blk_active = (t0 < vtok) & (start_pos >= 0) & (s0 <= start_pos + (t0 + BM).minimum(vtok) - 1)

  lds_s, d4_cols = idx_d + 8, idx_d // 4
  kg_lds = UOp.alloc((BN, lds_s), dtypes.bfloat16, addrspace=AddrSpace.LOCAL)
  q_lds = UOp.alloc((BM, lds_s), dtypes.bfloat16, addrspace=AddrSpace.LOCAL)
  li = UOp.range(blk_active.where(_i32((BN * d4_cols) // 256), _i32(0)), 2)
  kr, d4 = (tid + li * 256) // d4_cols, (tid + li * 256) % d4_cols
  kg_cur = kg_lds.after(UOp.group(*(kg_lds[kr, d4 * 4 + j].store(cache_kg[0, s0 + kr, d4 * 4 + j].load().cast(dtypes.bfloat16))
                                    for j in range(4))).end(li).barrier())

  tot, p_acc = _reg((wm_tiles, wn_tiles, 4), 0.0), UOp.alloc((wm_tiles, wn_tiles, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ih = UOp.range(blk_active.where(_i32(H_idx), _i32(0)), 3)
  lq = UOp.range((BM * d4_cols) // 256, 4)
  qr, qd4 = (tid + lq * 256) // d4_cols, (tid + lq * 256) % d4_cols
  b_q = UOp.group(*(q_lds.after(ih)[qr, qd4 * 4 + j].store(iq_r[0, ih, t0 + qr, qd4 * 4 + j].load()) for j in range(4))).end(lq).barrier()
  q_cur = q_lds.after(b_q)

  p_init = UOp.group(*(p_acc.after(b_q)[im, jn, r].store(F0) for im in range(wm_tiles) for jn in range(wn_tiles) for r in range(4)))
  kt = UOp.range(k_tiles, 5)
  k0 = kt * 16 + lg * 4
  a_frags = [UOp.stack(*(q_cur[wm * (wm_tiles * 16) + im * 16 + col, k0 + j].load() for j in range(4))) for im in range(wm_tiles)]
  b_frags = [UOp.stack(*(kg_cur[wn * 32 + jn * 16 + col, k0 + j].load() for j in range(4))) for jn in range(wn_tiles)]
  upd_p = []
  for im in range(wm_tiles):
    for jn in range(wn_tiles):
      c_nxt = UOp.wmma(a_frags[im], b_frags[jn], UOp.stack(*(p_acc.after(p_init, kt)[im, jn, r].load() for r in range(4))), *MFMA_BF16)
      for r in range(4): upd_p.append(p_acc[im, jn, r].store(c_nxt.index(_i32(r))))
  pf = p_acc.after(UOp.group(*upd_p).end(kt).barrier())

  upd = []
  for im in range(wm_tiles):
    for r in range(4):
      tm = t0 + wm * (wm_tiles * 16) + im * 16 + lg * 4 + r
      wp = proj[0, tm, ih].load().float() * _f32(scale)
      for jn in range(wn_tiles): upd.append(tot[im, jn, r].store(tot.after(ih)[im, jn, r].load() + _fast_fmax(pf[im, jn, r].load(), F0) * wp))
  tot_f, st = tot.after(UOp.group(*upd).end(ih)), []
  for im in range(wm_tiles):
    for r in range(4):
      tm = t0 + wm * (wm_tiles * 16) + im * 16 + lg * 4 + r
      for jn in range(wn_tiles):
        s_col = s0 + wn * 32 + jn * 16 + col
        st.append(scores[0, 0, tm, s_col].store((blk_active & (tm < vtok) & (s_col <= start_pos + tm)).where(tot_f[im, jn, r].load(), NINF)))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo("cdna_idx_scores_pf", zero_est=True))

@functools.cache
def cdna_idx_topk_dec_p1(N_phys:int, G:int=64, T_v:int=1, pos_off:int=0) -> UOp:
  """Multi-WG CDNA3 decode/verify indexer TopK Pass 1: T_v*G WGs count 256-bin top-8-bit histograms (0 global atomics)."""
  assert 1 <= T_v <= 8 and N_phys % (G * 256) == 0 and G >= 2
  chunk, c_iters = N_phys // G, (N_phys // G) // 256
  wg_hist, scores, start_pos = _p(0, (T_v, G, 256), dtypes.uint32), _p(1, (1, 1, T_v, N_phys), dtypes.float32), _v(2, "start_pos")

  wg_all, wave, lane = UOp.range(T_v * G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, wg, tid = wg_all // G, wg_all % G, wave * 64 + lane
  pos_t, c0 = start_pos + pos_off + tok, wg * chunk
  active = (start_pos >= 0) & (c0 <= pos_t)

  h_lds, sink_r = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  b_clr = h_lds[tid].store(U0).barrier()
  ci = UOp.range(active.where(_i32(c_iters), _i32(0)), 2)
  col = c0 + ci * 256 + tid
  in_b = col <= pos_t
  key, fin = _f32_sort_key(in_b.where(scores[0, 0, tok, col].load(), NINF))
  b_acc = sink_r[0].store(_atomic_inc_u32(h_lds.after(b_clr, ci)[(key >> _u32(24)).cast(dtypes.weakint)], in_b & fin)).end(ci).barrier()
  return wg_hist[tok, wg, tid].store(h_lds.after(b_acc)[tid].load()).end(lane, wave, wg_all).sink(
    arg=_kinfo(f"cdna_idx_tk_d1{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_idx_topk_dec_p2(N_phys:int, K_sel:int, G:int=64, T_v:int=1, pos_off:int=0) -> UOp:
  """Multi-WG CDNA3 decode/verify indexer TopK Pass 2: finds byte-0 threshold, counts byte-1 histograms + per-WG gt0."""
  assert 1 <= T_v <= 8 and N_phys % (G * 256) == 0 and G >= 2
  chunk, c_iters = N_phys // G, (N_phys // G) // 256
  wg_hist2, wg_gt0, meta = _p(0, (T_v, G, 256), dtypes.uint32), _p(1, (T_v, G), dtypes.uint32), _p(2, (T_v, 2), dtypes.uint32)
  wg_hist, scores, start_pos = _p(3, (T_v, G, 256), dtypes.uint32), _p(4, (1, 1, T_v, N_phys), dtypes.float32), _v(5, "start_pos")

  wg_all, wave, lane = UOp.range(T_v * G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, wg, tid = wg_all // G, wg_all % G, wave * 64 + lane
  pos_t = start_pos + pos_off + tok
  tot_c, gi = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(G, 2)
  t_done = tot_c[0].store(tot_c.after(tot_c[0].store(U0), gi)[0].load() + wg_hist[tok, gi, 255 - tid].load()).end(gi)
  b0_th, rem0, _, _ = _scan256_desc(tot_c.after(t_done)[0].load(), _u32(K_sel), wave, lane, tid)

  c0 = wg * chunk
  active = ((pos_t + 1) > K_sel) & (start_pos >= 0) & (c0 <= pos_t)
  h2_lds, gt_lds = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  b_clr = UOp.group(h2_lds[tid].store(U0), gt_lds[_wi(0).valid(tid.eq(0))].store(U0)).barrier()
  sink_r, ci = UOp.alloc((2,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(active.where(_i32(c_iters), _i32(0)), 3)
  col = c0 + ci * 256 + tid
  in_b = col <= pos_t
  key, fin = _f32_sort_key(in_b.where(scores[0, 0, tok, col].load(), NINF))
  ok, kb0 = in_b & fin, key >> _u32(24)
  b1 = ((key >> _u32(16)) & _u32(255)).cast(dtypes.weakint)
  b_acc = UOp.group(
    sink_r[0].store(_atomic_inc_u32(h2_lds.after(b_clr, ci)[b1], ok & kb0.eq(b0_th))),
    sink_r[1].store(_atomic_inc_u32(gt_lds.after(b_clr, ci)[0], ok & (kb0 > b0_th)))).end(ci).barrier()
  return UOp.group(
    wg_hist2[tok, wg, tid].store(h2_lds.after(b_acc)[tid].load()),
    wg_gt0[tok, wg.valid(tid.eq(0))].store(gt_lds.after(b_acc)[0].load()),
    meta[tok, _wi(0).valid(wg.eq(0) & tid.eq(0))].store(b0_th),
    meta[tok, _wi(1).valid(wg.eq(0) & tid.eq(0))].store(rem0)).end(lane, wave, wg_all).sink(
    arg=_kinfo(f"cdna_idx_tk_d2{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_idx_topk_dec_emit(N_phys:int, K_sel:int, G:int=64, T_v:int=1, pos_off:int=0) -> UOp:
  """Multi-WG CDNA3 decode/verify indexer TopK Pass 3: exact byte-1 threshold + zero-atomic parallel emit."""
  assert 1 <= T_v <= 8 and N_phys % (G * 256) == 0 and K_sel % 256 == 0 and G >= 2 and G * 256 >= K_sel
  chunk, c_iters = N_phys // G, (N_phys // G) // 256
  out_idx = _p(0, (1, 1, T_v, K_sel), dtypes.int32)
  wg_hist2, wg_gt0, meta = _p(1, (T_v, G, 256), dtypes.uint32), _p(2, (T_v, G), dtypes.uint32), _p(3, (T_v, 2), dtypes.uint32)
  scores, start_pos = _p(4, (1, 1, T_v, N_phys), dtypes.float32), _v(5, "start_pos")

  wg_all, wave, lane = UOp.range(T_v * G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tok, wg, tid, k_u = wg_all // G, wg_all % G, wave * 64 + lane, _u32(K_sel)
  pos_t = start_pos + pos_off + tok
  need_sort = (pos_t + 1) > K_sel

  b0_th, rem0 = meta[tok, 0].load(), meta[tok, 1].load()
  tot_c, gi = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(G, 2)
  t_done = tot_c[0].store(tot_c.after(tot_c[0].store(U0), gi)[0].load() + wg_hist2[tok, gi, 255 - tid].load()).end(gi)
  b1_th, rem1, _, _ = _scan256_desc(tot_c.after(t_done)[0].load(), rem0.eq(U0).where(_u32(1), rem0), wave, lane, tid)
  th16, rem_fin = rem0.eq(U0).where(b0_th << _u32(8), (b0_th << _u32(8)) | b1_th), rem0.eq(U0).where(U0, rem1)

  w_gt_lds, w_eq_lds = UOp.alloc((G,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((G,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  wg_gt_r, bi, w_idx = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(256, 3), tid.minimum(G - 1)
  b_u = bi.cast(dtypes.uint32)
  wg_gt_d = wg_gt_r[0].store(wg_gt_r.after(wg_gt_r[0].store(U0), bi)[0].load() +
                             (rem0.eq(U0) | rem_fin.eq(U0).where(b_u >= b1_th, b_u > b1_th)).where(wg_hist2[tok, w_idx, bi].load(), U0)).end(bi)
  b_wg = UOp.group(
    w_gt_lds[w_idx.valid(tid < G)].store(wg_gt0[tok, w_idx].load() + wg_gt_r.after(wg_gt_d)[0].load()),
    w_eq_lds[w_idx.valid(tid < G)].store(rem_fin.ne(U0).where(wg_hist2[tok, w_idx, b1_th.cast(dtypes.weakint)].load(), U0))).barrier()
  wgr, wer = w_gt_lds.after(b_wg), w_eq_lds.after(b_wg)
  bg_r, be_r, tg_r, te_r = (UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG) for _ in range(4))
  bp_i, wi = UOp.group(bg_r[0].store(U0), be_r[0].store(U0), tg_r[0].store(U0), te_r[0].store(U0)), UOp.range(G, 4)
  wv_g, wv_e = wgr[wi].load(), wer[wi].load()
  bp_d = UOp.group(bg_r[0].store(bg_r.after(bp_i, wi)[0].load() + (wi < wg).where(wv_g, U0)),
                   be_r[0].store(be_r.after(bp_i, wi)[0].load() + (wi < wg).where(wv_e, U0)),
                   tg_r[0].store(tg_r.after(bp_i, wi)[0].load() + wv_g),
                   te_r[0].store(te_r.after(bp_i, wi)[0].load() + wv_e)).end(wi)
  base_gt, base_eq = bg_r.after(bp_d)[0].load(), be_r.after(bp_d)[0].load()
  tot_w = (tg_r.after(bp_d)[0].load() + te_r.after(bp_d)[0].load().minimum(rem_fin)).cast(dtypes.weakint)

  c0 = wg * chunk
  active = need_sort & (start_pos >= 0) & (c0 <= pos_t)
  loc_cnt = UOp.alloc((2,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  b_lc = UOp.group(loc_cnt[_wi(0).valid(tid.eq(0))].store(U0), loc_cnt[_wi(1).valid(tid.eq(0))].store(U0)).barrier()
  ci = UOp.range(active.where(_i32(c_iters), _i32(0)), 5)
  col = c0 + ci * 256 + tid
  in_b = col <= pos_t
  key, fin = _f32_sort_key(in_b.where(scores[0, 0, tok, col].load(), NINF))
  ok, k16 = in_b & fin, key >> _u32(16)
  is_gt, is_eq = ok & rem_fin.eq(U0).where(k16 >= th16, k16 > th16), ok & rem_fin.ne(U0) & k16.eq(th16)
  p_gt = base_gt + _atomic_inc_u32(loc_cnt.after(b_lc, ci)[0], is_gt)
  p_eq = base_eq + _atomic_inc_u32(loc_cnt.after(b_lc, ci)[1], is_eq)
  e_pos = is_gt.where(p_gt, k_u - rem_fin + p_eq).cast(dtypes.weakint)
  em_sort = out_idx[0, 0, tok, e_pos.valid((is_gt & (p_gt < k_u)) | (is_eq & (p_eq < rem_fin)))].store(col.cast(dtypes.int32)).end(ci)

  fast_idx = wg * 256 + tid
  f_fast, f_pad = need_sort.logical_not() & (fast_idx < K_sel), need_sort & (fast_idx < K_sel) & (fast_idx >= tot_w)
  fast_v = (f_fast & (start_pos >= 0) & (fast_idx <= pos_t)).where(fast_idx.cast(dtypes.int32), _i32(-1))
  return out_idx.after(em_sort)[0, 0, tok, fast_idx.minimum(K_sel - 1).valid(f_fast | f_pad)].store(fast_v).end(lane, wave, wg_all).sink(
    arg=_kinfo(f"cdna_idx_tk_de{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_idx_topk_pf(T_pad:int, N_phys:int, K_sel:int, has_vtok:bool=True, pos_off:int=0) -> UOp:
  """Fast 2-pass (16-bit BF16-exact) CDNA3 wave64 prefill/verify indexer TopK: stops at start_pos+pos_off+tok+1, 0 emit atomics."""
  assert N_phys % 256 == 0 and K_sel % 256 == 0
  out_idx, scores, start_pos = _p(0, (1, 1, T_pad, K_sel), dtypes.int32), _p(1, (1, 1, T_pad, N_phys), dtypes.float32), _v(2, "start_pos")
  vtok = _v(3, "vtok") if has_vtok else _i32(T_pad)

  tok, wave, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, k_u = wave * 64 + lane, _u32(K_sel)
  pos_t = start_pos + pos_off + tok
  tok_ok = (tok < vtok) & (start_pos >= 0)
  vc = (pos_t + 1).maximum(0).minimum(N_phys)
  need_sort, n_steps = tok_ok & (vc > K_sel), tok_ok.where((vc + 255) // 256, _wi(0))

  hist, btot = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  wsum, res_lds = UOp.alloc((4,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.alloc((2,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  sink_r, st, cnt_r = (UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG) for n in (1, 2, 2))

  prev = UOp.group(st[0].store(need_sort.where(U0, _u32(0x00800000))), st[1].store(need_sort.where(k_u, U0)))
  p = UOp.range(2, 5)
  shift = ((3 - p) * 8).cast(dtypes.uint32)
  pref_mask = _u32(0xffffffff) ^ (_u32(0xffffffff) >> (p * 8).cast(dtypes.uint32))
  pref, rem_now = st.after(prev, p)[0].load(), st.after(prev, p)[1].load()
  r_act = UOp.range(rem_now.ne(U0).cast(dtypes.weakint), 7)
  h_clr = hist.after(prev, p, r_act)[tid].store(U0).barrier()
  ci = UOp.range(n_steps, 10)
  col = ci * 256 + tid
  in_b = col < vc
  key, fin = _f32_sort_key(in_b.where(scores[0, 0, tok, col.minimum(N_phys - 1)].load(), NINF))
  b_idx = ((key >> shift) & _u32(255)).cast(dtypes.weakint)
  h_acc = sink_r.after(h_clr, ci)[0].store(_atomic_inc_u32(hist.after(h_clr, ci)[b_idx], in_b & fin & (key & pref_mask).eq(pref))).end(ci).barrier()
  wb, ro, _, found = _scan256_desc(hist.after(h_acc)[255 - tid].load(), rem_now, wave, lane, tid, 12,
                                   b_lds=btot, w_lds=wsum, res_lds=res_lds, after=(prev, p, r_act))
  p_done = UOp.group(st[0].store(found.where(pref | (wb << shift), _u32(0x00800000))),
                     st[1].store(found.where(ro, U0))).barrier().end(r_act).end(p)

  c_init = UOp.group(cnt_r.after(p_done)[0].store(U0), cnt_r.after(p_done)[1].store(U0))
  thresh, rem_fin = st.after(p_done)[0].load(), st.after(p_done)[1].load()
  ce = UOp.range(n_steps, 14)
  col_e = ce * 256 + tid
  in_e = col_e < vc
  key_e, fin_e = _f32_sort_key(in_e.where(scores[0, 0, tok, col_e.minimum(N_phys - 1)].load(), NINF))
  ok_e, k16 = in_e & fin_e, key_e & _u32(0xffff0000)
  is_gt, is_eq = ok_e & rem_fin.eq(U0).where(k16 >= thresh, k16 > thresh), ok_e & rem_fin.ne(U0) & k16.eq(thresh)
  pre, w_tot = _lds_scan256(is_gt.cast(dtypes.uint32) | (is_eq.cast(dtypes.uint32) << _u32(16)),
                            wave, lane, tid, 15, b_lds=hist, w_lds=wsum, after=(p_done, ce))
  cur_gt, cur_eq = cnt_r.after(c_init, ce)[0].load(), cnt_r.after(c_init, ce)[1].load()
  p_gt, p_eq = cur_gt + (pre & _u32(0xffff)), cur_eq + (pre >> _u32(16))
  e_pos = is_gt.where(p_gt, k_u - rem_fin + p_eq).cast(dtypes.weakint)
  em_done = UOp.group(out_idx[0, 0, tok, e_pos.valid((is_gt & (p_gt < k_u)) | (is_eq & (p_eq < rem_fin)))].store(col_e.cast(dtypes.int32)),
                      cnt_r[0].store(cur_gt + (w_tot & _u32(0xffff))),
                      cnt_r[1].store(cur_eq + (w_tot >> _u32(16)))).barrier().end(ce)

  cnt = (cnt_r.after(em_done)[0].load() + cnt_r.after(em_done)[1].load().minimum(rem_fin)).cast(dtypes.weakint)
  ck = UOp.range(K_sel // 256, 16)
  j = ck * 256 + tid
  return out_idx.after(em_done)[0, 0, tok, j.valid(tok_ok & (j >= cnt))].store(_i32(-1)).end(ck, lane, wave, tok).sink(
    arg=_kinfo("cdna_idx_tk_pf", zero_est=True))

# ***** 6. MoE Routing, Prefill Bucketing & Decode/Prefill Experts *****

@functools.cache
def cdna_moe_topk(E:int, K_e:int, T_pad:int, scale:float, lg_dt:DType, b_dt:DType,
                  has_bias:int=1, norm_topk:int=1, use_sigmoid:int=1, split_k:int=1, has_vtok:bool=True) -> UOp:
  """Fused MoE router: (optional split-K reduce) + sigmoid/softmax + bias + top-K (-inf sentinel) + norm + scale."""
  assert 1 <= K_e <= E <= 256
  out_sel, out_pr, lg_in = _p(0, (1, T_pad, K_e), dtypes.int32), _p(1, (1, T_pad, K_e), dtypes.float32), _p(2, (split_k, T_pad, E), lg_dt)
  slot = 3
  b_in = _p(slot, (E,), b_dt) if has_bias else None
  if has_bias: slot += 1
  vtok = _v(slot, "vtok") if (T_pad > 1 and has_vtok) else _i32(T_pad)

  tok, wave, lane = UOp.range(T_pad, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid = wave * 64 + lane
  e_ok, tok_ok, e_s = tid < E, tok < vtok, tid.minimum(E - 1)
  raw_l = (e_ok & tok_ok).where(
    sum((lg_in[s, tok, e_s].load().float() for s in range(split_k)), F0) if split_k > 1 else lg_in[0, tok, e_s].load().float(), NINF)
  if use_sigmoid:
    sc_v = e_ok.where(_f32(1.0) / (_f32(1.0) + _fast_exp2(raw_l * _f32(-LOG2E))), F0)
  else:
    l_fin = e_ok & tok_ok & raw_l.eq(raw_l) & (raw_l > NINF) & (raw_l < PINF)
    lv = l_fin.where(raw_l, NINF)
    gmax = _wg_reduce(lv, wave, lane, 4, Ops.MAX)
    ex = l_fin.where(_fast_exp2((lv - gmax) * _f32(LOG2E)), F0)
    gsum = _wg_reduce(ex, wave, lane, 4, Ops.ADD)
    sc_v = (gsum > F0).where(ex / gsum, F0)

  bv = (e_ok & tok_ok).where(b_in[e_s].load().float(), F0) if (has_bias and b_in is not None) else F0
  rt0 = sc_v + bv
  rt_fin = e_ok & tok_ok & raw_l.eq(raw_l) & (raw_l > NINF) & (raw_l < PINF) & rt0.eq(rt0) & (rt0 > NINF) & (rt0 < PINF)
  rt_r = _reg((1,), -math.inf)
  r_init = rt_r[0].store(rt_fin.where(rt0, NINF))
  sc_lds = UOp.alloc((256,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  sc_r = sc_lds.after(sc_lds[tid].store(rt_fin.where(sc_v, F0)).barrier())

  sel_lds = UOp.alloc((K_e,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  pr_lds = UOp.alloc((K_e,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ki = UOp.range(K_e, 2)
  best_v, best_i = _wg256_argmax(rt_r.after(r_init, ki)[0].load(), tid.cast(dtypes.int32), wave, lane, after=ki)
  valid_win = best_v > NINF
  k_done = UOp.group(
    rt_r[0].store((valid_win & tid.eq(best_i)).where(NINF, rt_r.after(r_init, ki)[0].load())),
    sel_lds[ki.valid(tid.eq(0))].store(valid_win.where(best_i, _i32(-1))),
    pr_lds[ki.valid(tid.eq(0))].store(valid_win.where(sc_r[best_i.maximum(0).minimum(255)].load(), F0))).barrier().end(ki)

  sel_f, pr_f = sel_lds.after(k_done), pr_lds.after(k_done)
  denom = sum((pr_f[k].load() for k in range(K_e)), F0) if norm_topk else _f32(1.0)
  inv_d = (denom > F0).where(_f32(scale) / denom, F0) if norm_topk else _f32(scale)
  k_ok, k_s = tok_ok & (tid < K_e), tid.minimum(K_e - 1)
  return UOp.group(out_sel[0, tok, k_s.valid(k_ok)].store(sel_f[k_s].load()),
                   out_pr[0, tok, k_s.valid(k_ok)].store(pr_f[k_s].load() * inv_d)).end(lane, wave, tok).sink(arg=_kinfo("cdna_moe_topk"))

@functools.cache
def cdna_moe_bucket(T_pad:int, E:int, K_e:int, max_tiles:int, p_dt:DType) -> UOp:
  """Deterministic zero-atomic expert bucketing into 16-token tiles for MoE prefill."""
  assert E <= 256 and max_tiles >= E + (T_pad * K_e) // 16
  tile_e, tile_tok = _p(0, (max_tiles,), dtypes.int32), _p(1, (max_tiles, 16), dtypes.int32)
  tile_k, tile_prob = _p(2, (max_tiles, 16), dtypes.int32), _p(3, (max_tiles, 16), dtypes.float32)
  sel, probs, vtok = _p(4, (1, T_pad, K_e), dtypes.int32), _p(5, (1, T_pad, K_e), p_dt), _v(6, "vtok")

  wave, lane = UOp.range(4, 0, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, e_ok = wave * 64 + lane, (wave * 64 + lane) < E

  cnt, t1, k1 = _reg((1,), 0.0), UOp.range(T_pad, 1), UOp.range(K_e, 2)
  hit1 = e_ok & (t1 < vtok) & sel[0, t1, k1].load().eq(tid)
  p1 = cnt[0].store(cnt.after(t1, k1)[0].load() + hit1.where(_f32(1.0), F0)).end(k1, t1)
  nt_e = (cnt.after(p1)[0].load().cast(dtypes.int32) + 15) // 16

  t_off_u, _ = _lds_scan256(nt_e.cast(dtypes.uint32), wave, lane, tid, 3)
  t_off = t_off_u.cast(dtypes.int32)

  mi = UOp.range((max_tiles + 255) // 256, 5)
  mti = mi * 256 + tid
  m_ok, mti_s = mti < max_tiles, mti.minimum(max_tiles - 1)
  init_st = [tile_e[mti_s.valid(m_ok)].store(_i32(-1))]
  for s in range(16):
    init_st.extend((tile_tok[mti_s.valid(m_ok), s].store(_i32(-1)), tile_k[mti_s.valid(m_ok), s].store(_i32(0)),
                    tile_prob[mti_s.valid(m_ok), s].store(F0)))
  b_init = UOp.group(*init_st).end(mi).barrier()

  pos_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  pos_init, t2, k2 = pos_r[0].store(_i32(0)), UOp.range(T_pad, 6), UOp.range(K_e, 7)
  hit2 = e_ok & (t2 < vtok) & sel[0, t2, k2].load().eq(tid)
  p_cur = pos_r.after(b_init, pos_init, t2, k2)[0].load()
  dst_ti, dst_sl, w_ok = (t_off + p_cur // 16).minimum(max_tiles - 1), p_cur % 16, hit2 & (t_off + p_cur // 16 < max_tiles)
  p2 = UOp.group(
    tile_e[dst_ti.valid(w_ok & dst_sl.eq(0))].store(tid),
    tile_tok[dst_ti.valid(w_ok), dst_sl].store(t2),
    tile_k[dst_ti.valid(w_ok), dst_sl].store(k2),
    tile_prob[dst_ti.valid(w_ok), dst_sl].store(probs[0, t2, k2].load().float()),
    pos_r[0].store(p_cur + hit2.where(_i32(1), _i32(0)))).end(k2, t2)
  return p2.end(lane, wave).sink(arg=_kinfo("cdna_moe_bucket"))

@functools.cache
def cdna_fp8_moe_gate_up_prefill(E:int, H_loc:int, D:int, T_pad:int, max_tiles:int, block_n:int, block_k:int, out_dt:DType) -> UOp:
  """Expert-grouped FP8 MFMA MoE gate+up+SiLU prefill: 16 tokens share each expert weight load."""
  assert H_loc % 64 == 0 and D % block_k == 0 and block_k in (64, 128) and block_n in (64, 128)
  k_blks, n_sblks, k_steps, BN, BK = D // block_k, math.ceil(H_loc / block_n), block_k // 32, 64, block_k

  out = _p(0, (max_tiles, 16, H_loc), out_dt)
  x_q = _p(1, (1, T_pad, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((1, T_pad, D // 8))
  x_s, tile_e, tile_tok = _p(2, (1, T_pad, k_blks), dtypes.float32), _p(3, (max_tiles,), dtypes.int32), _p(4, (max_tiles, 16), dtypes.int32)
  wg_q = _p(5, (E, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((E, H_loc, D // 8))
  wg_s = _p(6, (E, n_sblks, k_blks), dtypes.float32)
  wu_q = _p(7, (E, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((E, H_loc, D // 8))
  wu_s = _p(8, (E, n_sblks, k_blks), dtypes.float32)

  n_tiles = H_loc // BN
  wg, wave, lane = UOp.range(max_tiles * n_tiles, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  ti, nt, col, lg, tid = wg // n_tiles, wg % n_tiles, lane % 16, lane // 16, wave * 64 + lane
  n_col = nt * BN + wave * 16 + col
  nb, e_raw = n_col // block_n, tile_e[ti].load()
  e_ok, e_s = (e_raw >= 0) & (e_raw < E), e_raw.maximum(0).minimum(E - 1)

  k8_cols = BK // 8
  a_lds, tok_lds = UOp.alloc((16, k8_cols + 2), dtypes.uint64, addrspace=AddrSpace.LOCAL), UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok_r = tok_lds.after(tok_lds[tid.valid(tid < 16)].store(tile_tok[ti, tid.minimum(15)].load()).barrier())
  acc_g, acc_u = _reg((4,), 0.0), _reg((4,), 0.0)
  pg, pu = UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)

  kb = UOp.range(e_ok.where(_i32(k_blks), _i32(0)), 2)
  k8_off, ar, ac = kb * k8_cols, tid // k8_cols, tid % k8_cols
  a_in, t_a = ar < 16, tok_r[ar.minimum(15)].load()
  b_ld = a_lds.after(kb)[ar.valid(a_in), ac].store(
    (a_in & (t_a >= 0) & (t_a < T_pad)).where(x_q[0, t_a.maximum(0).minimum(T_pad - 1), k8_off + ac].load(), UOp.const(0, dtypes.uint64))).barrier()
  a_r = a_lds.after(b_ld)
  p_init = UOp.group(*(pg.after(b_ld)[r].store(F0) for r in range(4)), *(pu.after(b_ld)[r].store(F0) for r in range(4)))
  ks = UOp.range(k_steps, 3)
  k8_in = ks * 4 + lg
  a_frag = _u64_to_fp8x8(a_r[col, k8_in].load())
  cg_nxt = UOp.wmma(a_frag, _u64_to_fp8x8(wg_q[e_s, n_col, k8_off + k8_in].load()),
                    UOp.stack(*(pg.after(p_init, ks)[r].load() for r in range(4))), *MFMA_FP8)
  cu_nxt = UOp.wmma(a_frag, _u64_to_fp8x8(wu_q[e_s, n_col, k8_off + k8_in].load()),
                    UOp.stack(*(pu.after(p_init, ks)[r].load() for r in range(4))), *MFMA_FP8)
  b_end = UOp.group(*(pg[r].store(cg_nxt.index(_i32(r))) for r in range(4)),
                    *(pu[r].store(cu_nxt.index(_i32(r))) for r in range(4))).end(ks).barrier()
  pg_f, pu_f, sg_w, su_w = pg.after(b_end), pu.after(b_end), wg_s[e_s, nb, kb].load(), wu_s[e_s, nb, kb].load()
  upd: list[UOp] = []
  for r in range(4):
    tm = tok_r[lg * 4 + r].load()
    xs_v = ((tm >= 0) & (tm < T_pad)).where(x_s[0, tm.maximum(0).minimum(T_pad - 1), kb].load(), F0)
    upd.extend((acc_g[r].store(acc_g.after(kb)[r].load() + pg_f[r].load() * (xs_v * sg_w)),
                acc_u[r].store(acc_u.after(kb)[r].load() + pu_f[r].load() * (xs_v * su_w))))
  kb_done = UOp.group(*upd).end(kb)

  ag_f, au_f, st = acc_g.after(kb_done), acc_u.after(kb_done), []
  for r in range(4):
    m = lg * 4 + r
    tm = tok_r[m].load()
    st.append(out[ti, m, n_col.valid(e_ok & (tm >= 0) & (tm < T_pad))].store((_silu(ag_f[r].load()) * au_f[r].load()).cast(out_dt)))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo("cdna_fp8_moe_gu_pf", zero_est=True))

@functools.cache
def cdna_fp8_moe_down_prefill(E:int, K_e:int, D:int, H_loc:int, T_pad:int, max_tiles:int, block_n:int, block_k:int, out_dt:DType) -> UOp:
  """Expert-grouped FP8 MFMA MoE down prefill: scatters prob-weighted output to (1, T_pad, K_e, D) with zero atomics."""
  assert D % 64 == 0 and H_loc % block_k == 0 and block_k in (64, 128) and block_n in (64, 128)
  k_blks, n_sblks, k_steps, BN, BK = H_loc // block_k, math.ceil(D / block_n), block_k // 32, 64, block_k

  out = _p(0, (1, T_pad, K_e, D), out_dt)
  act_q = _p(1, (max_tiles, 16, H_loc), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((max_tiles, 16, H_loc // 8))
  act_s, tile_e = _p(2, (max_tiles, 16, k_blks), dtypes.float32), _p(3, (max_tiles,), dtypes.int32)
  tile_tok, tile_k, tile_prob = _p(4, (max_tiles, 16), dtypes.int32), _p(5, (max_tiles, 16), dtypes.int32), _p(6, (max_tiles, 16), dtypes.float32)
  wd_q = _p(7, (E, D, H_loc), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64).reshape((E, D, H_loc // 8))
  wd_s = _p(8, (E, n_sblks, k_blks), dtypes.float32)

  n_tiles = D // BN
  wg, wave, lane = UOp.range(max_tiles * n_tiles, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  ti, nt, col, lg, tid = wg // n_tiles, wg % n_tiles, lane % 16, lane // 16, wave * 64 + lane
  n_col = nt * BN + wave * 16 + col
  nb, e_raw = n_col // block_n, tile_e[ti].load()
  e_ok, e_s = (e_raw >= 0) & (e_raw < E), e_raw.maximum(0).minimum(E - 1)

  k8_cols = BK // 8
  a_lds = UOp.alloc((16, k8_cols + 2), dtypes.uint64, addrspace=AddrSpace.LOCAL)
  acc, p_acc = _reg((4,), 0.0), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  kb = UOp.range(e_ok.where(_i32(k_blks), _i32(0)), 2)
  k8_off, ar, ac = kb * k8_cols, tid // k8_cols, tid % k8_cols
  b_ld = a_lds.after(kb)[ar.valid(ar < 16), ac].store(act_q[ti, ar.minimum(15), k8_off + ac].load()).barrier()
  a_r, p_init, ks = a_lds.after(b_ld), UOp.group(*(p_acc.after(b_ld)[r].store(F0) for r in range(4))), UOp.range(k_steps, 3)
  k8_in = ks * 4 + lg
  c_nxt = UOp.wmma(_u64_to_fp8x8(a_r[col, k8_in].load()), _u64_to_fp8x8(wd_q[e_s, n_col, k8_off + k8_in].load()),
                   UOp.stack(*(p_acc.after(p_init, ks)[r].load() for r in range(4))), *MFMA_FP8)
  p_f, sw = p_acc.after(UOp.group(*(p_acc[r].store(c_nxt.index(_i32(r))) for r in range(4))).end(ks).barrier()), wd_s[e_s, nb, kb].load()
  kb_done = UOp.group(*(acc[r].store(acc.after(kb)[r].load() + p_f[r].load() * (act_s[ti, lg * 4 + r, kb].load() * sw)) for r in range(4))).end(kb)

  acc_f, st = acc.after(kb_done), []
  for r in range(4):
    m = lg * 4 + r
    tm, km, pr = tile_tok[ti, m].load(), tile_k[ti, m].load(), tile_prob[ti, m].load()
    ok = e_ok & (tm >= 0) & (tm < T_pad) & (km >= 0) & (km < K_e)
    st.append(out[0, tm.maximum(0).minimum(T_pad - 1), km.maximum(0).minimum(K_e - 1), n_col.valid(ok)].store((acc_f[r].load() * pr).cast(out_dt)))
  return UOp.group(*st).end(lane, wave, wg).sink(arg=_kinfo("cdna_fp8_moe_down_pf", zero_est=True))

@functools.cache
def cdna_fp8_hw_moe_shexp_gu_dec(E:int, K_e:int, H_loc:int, D:int, block_n:int, block_k:int, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 fused MoE (K_e routed + 1 shared) gate+up+SiLU FP8 GEMV (BF16 x)."""
  waves = 4
  assert 1 <= T_v <= 8 and H_loc % waves == 0 and D % 1024 == 0 and block_k == 128 and block_n in (64, 128)
  n_slots, k_blks, n_sblks, k_iters, d8 = K_e + 1, D // block_k, math.ceil(H_loc / block_n), D // 1024, D // 8

  out = _p(0, (1, T_v, n_slots, H_loc), out_dt)
  x_in = _p(1, (1, T_v, D), dtypes.bfloat16).flatten().bitcast(dtypes.uint64).reshape((T_v, D // 4))
  sel = _p(2, (1, T_v, K_e), dtypes.int32)
  wg_q, wg_s = _p(3, (E, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(4, (E, n_sblks, k_blks), dtypes.float32).flatten()
  wu_q, wu_s = _p(5, (E, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(6, (E, n_sblks, k_blks), dtypes.float32).flatten()
  shg_q, shg_s = _p(7, (1, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(8, (1, n_sblks, k_blks), dtypes.float32).flatten()
  shu_q, shu_s = _p(9, (1, H_loc, D), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(10, (1, n_sblks, k_blks), dtypes.float32).flatten()

  n_blks = H_loc // waves
  wgs_tok = n_slots * n_blks
  wg, wave, lane = UOp.range(T_v * wgs_tok, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  t_id, rem = ((wg // wgs_tok, wg % wgs_tok) if T_v > 1 else (_wi(0), wg))
  k_slot, n_blk = rem // n_blks, rem % n_blks
  n_row = n_blk * waves + wave
  nb, sub_blk, is_sh = n_row // block_n, lane // 8, k_slot.eq(K_e)
  e_raw = is_sh.where(_i32(0), sel[0, t_id, k_slot.minimum(K_e - 1)].load())
  e_ok, e_s = is_sh | ((e_raw >= 0) & (e_raw < E)), e_raw.maximum(0).minimum(E - 1).cast(dtypes.weakint)
  row_off, s_off = n_row * d8, nb * k_blks
  acc_g, acc_u = _reg((1,), 0.0), _reg((1,), 0.0)

  def _gu_loop(cond:UOp, gq:UOp, gs:UOp, uq:UOp, us:UOp, w_off:UOp, sc_off:UOp, rid:int, after_deps:tuple[UOp, ...]=()) -> UOp:
    ki = UOp.range(cond.where(_i32(k_iters), _i32(0)), rid)
    kb, k8 = ki * 8 + sub_blk, ki * 128 + lane * 2
    dg, du = F0, F0
    for q in (0, 1):
      x0, x1 = x_in[t_id, (k8 + q) * 2].load(), x_in[t_id, (k8 + q) * 2 + 1].load()
      dg, du = dg + _dot8_bf16_fp8(x0, x1, gq[w_off + k8 + q].load()), du + _dot8_bf16_fp8(x0, x1, uq[w_off + k8 + q].load())
    return UOp.group(acc_g[0].store(acc_g.after(*after_deps, ki)[0].load() + dg * gs[sc_off + kb].load()),
                     acc_u[0].store(acc_u.after(*after_deps, ki)[0].load() + du * us[sc_off + kb].load())).end(ki)

  k_dr = _gu_loop(is_sh.logical_not(), wg_q, wg_s, wu_q, wu_s, e_s * (H_loc * d8) + row_off, e_s * (n_sblks * k_blks) + s_off, 2)
  k_d = _gu_loop(is_sh, shg_q, shg_s, shu_q, shu_s, row_off, s_off, 3, (k_dr,))
  gv = e_ok.where(_w_reduce(acc_g.after(k_d)[0].load(), 64, lane, Ops.ADD), F0) + _fp8_typedef_zero(lane)
  uv = e_ok.where(_w_reduce(acc_u.after(k_d)[0].load(), 64, lane, Ops.ADD), F0)
  return out[0, t_id, k_slot, n_row.valid(lane.eq(0))].store((_silu(gv) * uv).cast(out_dt)).end(lane, wave, wg).sink(
    arg=_kinfo(f"cdna_hw_moe_sh_gu_dec{'' if T_v == 1 else f'_t{T_v}'}", zero_est=True))

@functools.cache
def cdna_fp8_hw_moe_shexp_down_dec(E:int, K_e:int, D:int, H_loc:int, block_n:int, block_k:int,
                                   p_dt:DType, act_dt:DType, out_dt:DType, T_v:int=1) -> UOp:
  """100% coalesced K-major T=1..8 MoE (K_e routed + 1 shared) down FP8 GEMV: 0 LDS quant, separate routed & shared passes."""
  waves, rows_per_wg = 4, 16
  assert 1 <= T_v <= 8 and D % rows_per_wg == 0 and H_loc % 256 == 0 and block_k == 128 and block_n in (64, 128) and act_dt == dtypes.bfloat16
  n_slots, k_blks, n_sblks, k_iters, h8 = K_e + 1, H_loc // block_k, math.ceil(D / block_n), H_loc // 256, H_loc // 8

  out = _p(0, (1, T_v, D), out_dt)
  act_all = _p(1, (1, T_v, n_slots, H_loc), act_dt).flatten().bitcast(dtypes.uint64).reshape((T_v, n_slots, H_loc // 4))
  sel, probs = _p(2, (1, T_v, K_e), dtypes.int32), _p(3, (1, T_v, K_e), p_dt)
  wd_q, wd_s = _p(4, (E, D, H_loc), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(5, (E, n_sblks, k_blks), dtypes.float32).flatten()
  shd_q, shd_s = _p(6, (1, D, H_loc), dtypes.fp8e4m3fnuz).flatten().bitcast(dtypes.uint64), _p(7, (1, n_sblks, k_blks), dtypes.float32).flatten()

  n_wgs = D // rows_per_wg
  wg, wave, lane = UOp.range(T_v * n_wgs, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  t_id, wg_n = ((wg // n_wgs, wg % n_wgs) if T_v > 1 else (_wi(0), wg))
  sub_g, sub_l = lane // 16, lane % 16
  n_row = wg_n * rows_per_wg + wave * 4 + sub_g
  wd_row, ws_row = n_row * h8, (n_row // block_n) * k_blks

  acc, unr_e = _reg((1,), 0.0), (2 if (K_e % 2 == 0 and k_iters == 1) else 1)
  si, ki = UOp.range(K_e // unr_e, 2), UOp.range(k_iters, 3)
  kb, k8_b, tot_r = ki * 2 + sub_l // 8, ki * 32 + sub_l * 2, F0
  for du in range(unr_e):
    s_idx = si * unr_e + du
    e_raw = sel[0, t_id, s_idx].load()
    e_ok, e_s = (e_raw >= 0) & (e_raw < E), e_raw.maximum(0).minimum(E - 1).cast(dtypes.weakint)
    pr = e_ok.where(probs[0, t_id, s_idx].load().float(), F0)
    dot_r = sum((_dot8_bf16_fp8(act_all[t_id, s_idx, (k8_b + q) * 2].load(),
                                act_all[t_id, s_idx, (k8_b + q) * 2 + 1].load(), wd_q[e_s * (D * h8) + wd_row + k8_b + q].load())
                 for q in (0, 1)), F0)
    tot_r = tot_r + e_ok.where(dot_r * (pr * wd_s[e_s * (n_sblks * k_blks) + ws_row + kb].load()), F0)
  p1 = acc[0].store(acc.after(si, ki)[0].load() + tot_r).end(ki, si)

  ki2 = UOp.range(k_iters, 4)
  k8_s = ki2 * 32 + sub_l * 2
  dot_s = sum((_dot8_bf16_fp8(act_all[t_id, K_e, (k8_s + q) * 2].load(),
                              act_all[t_id, K_e, (k8_s + q) * 2 + 1].load(), shd_q[wd_row + k8_s + q].load()) for q in (0, 1)), F0)
  p2 = acc[0].store(acc.after(p1, ki2)[0].load() + dot_s * shd_s[ws_row + ki2 * 2 + sub_l // 8].load()).end(ki2)
  val = _w_reduce(acc.after(p2)[0].load(), 16, op=Ops.ADD) + _fp8_typedef_zero(lane)
  return out[0, t_id, n_row.valid(sub_l.eq(0))].store(val.cast(out_dt)).end(lane, wave, wg).sink(
    arg=_kinfo(f"cdna_hw_moe_sh_dn_dec{'' if T_v == 1 else f'_t{T_v}'}"))

# ***** 7. MTP Input Prep & Lossless Speculative Sampling *****

@functools.cache
def cdna_mtp_eh_norm_cat(D:int, eps:float, e_dt:DType, h_dt:DType, ew_dt:DType, hw_dt:DType, k_loc:int=0) -> UOp:
  """Fused 2-WG MTP input prep: wg=0 computes enorm(e), wg=1 computes hnorm(h), writes full 2D or sharded [k_off:k_off+k_loc]."""
  waves, out_k = 4, (k_loc if k_loc > 0 else 2 * D)
  assert D % (waves * 256) == 0 and out_k % 4 == 0 and e_dt == dtypes.bfloat16 and h_dt == dtypes.bfloat16
  u4_per_lane, out_u4 = (D // 4) // (waves * 64), out_k // 4
  out = _p(0, (1, 1, out_k), dtypes.bfloat16).flatten().bitcast(dtypes.uint64)
  e_in, h_in = _p(1, (1, 1, D), e_dt).flatten().bitcast(dtypes.uint64), _p(2, (1, 1, D), h_dt).flatten().bitcast(dtypes.uint64)
  ew_in, hw_in = _p(3, (D,), ew_dt), _p(4, (D,), hw_dt)
  k_off = _p(5, (1,), dtypes.int32) if k_loc > 0 else None

  wg, wave, lane = UOp.range(2, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, is_e = wave * 64 + lane, wg.eq(0)

  buf, ss, st1, s_acc = UOp.alloc((u4_per_lane, 4), dtypes.float32, addrspace=AddrSpace.REG), _reg((1,), 0.0), [], F0
  for q in range(u4_per_lane):
    xv = _u64_to_f32x4(is_e.where(e_in[q * 256 + tid].load(), h_in[q * 256 + tid].load()))
    for j in range(4):
      st1.append(buf[q, j].store(xv[j]))
      s_acc = s_acc + xv[j] * xv[j]
  st1.append(ss[0].store(s_acc))
  p1 = UOp.group(*st1)
  inv = (_wg_reduce(ss.after(p1)[0].load(), wave, lane, waves, Ops.ADD) * _f32(1.0 / D) + _f32(eps)).rsqrt()

  buf_r, u4_off = buf.after(p1), is_e.where(_wi(0), _wi(D // 4))
  ko_u4 = (k_off[0].load() // 4) if k_off is not None else _i32(0)
  st2 = []
  for q in range(u4_per_lane):
    u_idx = q * 256 + tid
    base = u_idx * 4
    nvs = [buf_r[q, j].load() * inv * is_e.where(ew_in[base + j].load().float(), hw_in[base + j].load().float()) for j in range(4)]
    g_u4 = u4_off + u_idx
    if k_off is not None:
      rel = g_u4.cast(dtypes.int32) - ko_u4
      st2.append(out[rel.maximum(0).minimum(out_u4 - 1).valid((rel >= 0) & (rel < out_u4))].store(_f32x4_to_u64(nvs)))
    else:
      st2.append(out[g_u4].store(_f32x4_to_u64(nvs)))
  return UOp.group(*st2).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_mtp_eh_norm{'_s' if k_loc > 0 else ''}"))

@functools.cache
def cdna_draft_sample_p1(V:int, G:int=256, salt:int=0) -> UOp:
  """Fast vocab argmax (temp==0: 0 exp/log/PRNG) + exact softmax/Gumbel stats (temp>0) across G WGs."""
  stride, iters = G * 256, math.ceil(V / (G * 256))
  g_max, g_idx, g_sum = _p(0, (G,), dtypes.float32), _p(1, (G,), dtypes.int32), _p(2, (G,), dtypes.float32)
  g_gv, g_gi = _p(3, (G,), dtypes.float32), _p(4, (G,), dtypes.int32)
  lg, temp_in, rng_ctr = _p(5, (1, V), dtypes.float32), _p(6, (1,), dtypes.float32), _p(7, (1,), dtypes.uint32)

  wg, wave, lane = UOp.range(G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, t_val = wave * 64 + lane, temp_in[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))
  seed_base = (rng_ctr[0].load() * _u32(0x9e3779b9)) ^ _u32((salt * 0x85ebca6b) & 0xffffffff)

  bmv, bmi = _vocab_argmax_block(lambda i: lg[0, i].load(), V, wg, tid, stride, iters, wave, lane)
  st1 = UOp.group(g_max[wg.valid(tid.eq(0))].store(bmv), g_idx[wg.valid(tid.eq(0))].store(bmi))

  se_r, gv_r, gi_r = _reg((1,), 0.0), _reg((1,), -math.inf), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  r_init, s_it = gi_r[0].store(_i32(0)), UOp.range(is_samp.where(_i32(iters), _i32(0)), 2)
  idx2 = wg * 256 + tid + s_it * _wi(stride)
  ok2 = idx2 < V
  raw2 = ok2.where(lg[0, idx2.minimum(V - 1)].load(), NINF)
  fin2 = ok2 & raw2.eq(raw2) & (bmv > NINF)
  diff = fin2.where((raw2 - bmv) * inv_t, NINF)
  g_cand = fin2.where(diff + _u32_gumbel(seed_base ^ idx2.cast(dtypes.uint32)), NINF)
  ogv, ogi = gv_r.after(s_it)[0].load(), gi_r.after(r_init, s_it)[0].load()
  take2 = (g_cand > ogv) | (g_cand.eq(ogv) & (idx2.cast(dtypes.int32) < ogi))
  p2 = UOp.group(se_r[0].store(se_r.after(s_it)[0].load() + fin2.where(_fast_exp2(diff * _f32(LOG2E)), F0)),
                 gv_r[0].store(take2.where(g_cand, ogv)), gi_r[0].store(take2.where(idx2.cast(dtypes.int32), ogi))).end(s_it)
  tot_se = _wg_reduce(se_r.after(p2)[0].load(), wave, lane, 4, Ops.ADD)
  bgv, bgi = _wg256_argmax(gv_r.after(p2)[0].load(), gi_r.after(p2)[0].load(), wave, lane)
  st2 = UOp.group(g_sum[wg.valid(tid.eq(0))].store(tot_se), g_gv[wg.valid(tid.eq(0))].store(bgv), g_gi[wg.valid(tid.eq(0))].store(bgi))
  return UOp.group(st1, st2).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_draft_samp_p1_s{salt}", zero_est=True))

@functools.cache
def cdna_draft_sample_p2(G:int=256) -> UOp:
  """1-WG reduction of cdna_draft_sample_p1 -> out_tok (1,1) + stats (1,2)."""
  assert G == 256
  out_tok, out_st = _p(0, (1, 1), dtypes.int32), _p(1, (1, 2), dtypes.float32)
  g_max, g_idx, g_sum = _p(2, (G,), dtypes.float32), _p(3, (G,), dtypes.int32), _p(4, (G,), dtypes.float32)
  g_gv, g_gi, temp_in = _p(5, (G,), dtypes.float32), _p(6, (G,), dtypes.int32), _p(7, (1,), dtypes.float32)

  wave, lane = UOp.range(4, 0, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, t_val = wave * 64 + lane, temp_in[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))

  gm = g_max[tid].load()
  bmv, bmi = _wg256_argmax(gm, g_idx[tid].load(), wave, lane)
  ok_g = (gm > NINF) & (bmv > NINF)
  shift = ok_g.where((gm - bmv) * inv_t, NINF)
  tot_se = _wg_reduce(ok_g.where(g_sum[tid].load() * _fast_exp2(shift * _f32(LOG2E)), F0), wave, lane, 4, Ops.ADD)
  _, bgi = _wg256_argmax(ok_g.where(g_gv[tid].load() + shift, NINF), g_gi[tid].load(), wave, lane)
  return UOp.group(
    out_tok[0, _wi(0).valid(tid.eq(0))].store(is_samp.where(bgi, bmi)),
    out_st[0, _wi(0).valid(tid.eq(0))].store(bmv),
    out_st[0, _wi(1).valid(tid.eq(0))].store(is_samp.where(tot_se, _f32(1.0)))).end(lane, wave).sink(arg=_kinfo("cdna_draft_samp_p2"))

@functools.cache
def cdna_verify_draft_p1(V_tok:int, V:int, G:int=256) -> UOp:
  """Parallel argmax (+ softmax sum when temp>0) over V_tok target logit rows."""
  stride, iters = G * 256, math.ceil(V / (G * 256))
  g_max, g_idx, g_sum = _p(0, (V_tok, G), dtypes.float32), _p(1, (V_tok, G), dtypes.int32), _p(2, (V_tok, G), dtypes.float32)
  lg_v, temp_in = _p(3, (1, V_tok, V), dtypes.float32), _p(4, (1,), dtypes.float32)

  wg, wave, lane = UOp.range(V_tok * G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  t_id, g_id, tid, t_val = wg // G, wg % G, wave * 64 + lane, temp_in[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))

  bmv, bmi = _vocab_argmax_block(lambda i: lg_v[0, t_id, i].load(), V, g_id, tid, stride, iters, wave, lane)
  st1 = UOp.group(g_max[t_id, g_id.valid(tid.eq(0))].store(bmv), g_idx[t_id, g_id.valid(tid.eq(0))].store(bmi))

  se_r, s_it = _reg((1,), 0.0), UOp.range(is_samp.where(_i32(iters), _i32(0)), 2)
  idx2 = g_id * 256 + tid + s_it * _wi(stride)
  ok2 = idx2 < V
  raw2 = ok2.where(lg_v[0, t_id, idx2.minimum(V - 1)].load(), NINF)
  fin2 = ok2 & raw2.eq(raw2) & (bmv > NINF)
  p2 = se_r[0].store(se_r.after(s_it)[0].load() + fin2.where(_fast_exp2((raw2 - bmv) * inv_t * _f32(LOG2E)), F0)).end(s_it)
  st2 = g_sum[t_id, g_id.valid(tid.eq(0))].store(_wg_reduce(se_r.after(p2)[0].load(), wave, lane, 4, Ops.ADD))
  return UOp.group(st1, st2).end(lane, wave, wg).sink(arg=_kinfo(f"cdna_ver_p1_t{V_tok}", zero_est=True))

@functools.cache
def cdna_verify_draft_p2(V_tok:int, G:int=256) -> UOp:
  """V_tok-WG reduction -> per-token argmax + (max, sum_exp) stats."""
  assert G == 256
  t_st, t_arg = _p(0, (V_tok, 2), dtypes.float32), _p(1, (V_tok,), dtypes.int32)
  g_max, g_idx = _p(2, (V_tok, G), dtypes.float32), _p(3, (V_tok, G), dtypes.int32)
  g_sum, temp_in = _p(4, (V_tok, G), dtypes.float32), _p(5, (1,), dtypes.float32)

  t_id, wave, lane = UOp.range(V_tok, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, t_val = wave * 64 + lane, temp_in[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))

  gm = g_max[t_id, tid].load()
  bmv, bmi = _wg256_argmax(gm, g_idx[t_id, tid].load(), wave, lane)
  ok_g = (gm > NINF) & (bmv > NINF)
  tot_se = _wg_reduce(ok_g.where(g_sum[t_id, tid].load() * _fast_exp2((gm - bmv) * inv_t * _f32(LOG2E)), F0), wave, lane, 4, Ops.ADD)
  return UOp.group(
    t_st[t_id.valid(tid.eq(0)), _wi(0)].store(bmv),
    t_st[t_id.valid(tid.eq(0)), _wi(1)].store(is_samp.where(tot_se, _f32(1.0))),
    t_arg[t_id.valid(tid.eq(0))].store(bmi)).end(lane, wave, t_id).sink(arg=_kinfo(f"cdna_ver_p2_t{V_tok}"))

@functools.cache
def cdna_verify_draft_res_p1(V_tok:int, V:int, G:int=256) -> UOp:
  """Residual distribution Gumbel-max (0-iteration instant return when temp==0)."""
  stride, iters = G * 256, math.ceil(V / (G * 256))
  rg_val, rg_idx = _p(0, (V_tok, G), dtypes.float32), _p(1, (V_tok, G), dtypes.int32)
  lg_v, lg_d = _p(2, (1, V_tok, V), dtypes.float32), _p(3, (1, V_tok - 1, V), dtypes.float32)
  t_st, d_st = _p(4, (V_tok, 2), dtypes.float32), _p(5, (1, V_tok - 1, 2), dtypes.float32)
  temp_in, rng_ctr = _p(6, (1,), dtypes.float32), _p(7, (1,), dtypes.uint32)

  wg, wave, lane = UOp.range(V_tok * G, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  t_id, g_id, tid, t_val = wg // G, wg % G, wave * 64 + lane, temp_in[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))
  tm, ts = t_st[t_id, 0].load(), t_st[t_id, 1].load().maximum(_f32(1e-30))
  has_d, td_s = t_id < (V_tok - 1), t_id.minimum(V_tok - 2)
  dm, ds = has_d.where(d_st[0, td_s, 0].load(), F0), has_d.where(d_st[0, td_s, 1].load().maximum(_f32(1e-30)), _f32(1.0))
  seed_base = (rng_ctr[0].load() * _u32(0x9e3779b9)) ^ ((t_id.cast(dtypes.uint32) + _u32(101)) * _u32(0x85ebca6b))

  gv_r, gi_r = _reg((1,), -math.inf), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  r_init, s_it = gi_r[0].store(_i32(0)), UOp.range(is_samp.where(_i32(iters), _i32(0)), 2)
  idx = g_id * 256 + tid + s_it * _wi(stride)
  ok, idx_s = idx < V, idx.minimum(V - 1)
  rv_raw, rd_raw = ok.where(lg_v[0, t_id, idx_s].load(), NINF), (ok & has_d).where(lg_d[0, td_s, idx_s].load(), NINF)
  ok_v, ok_d = ok & rv_raw.eq(rv_raw) & (tm > NINF), ok & has_d & rd_raw.eq(rd_raw) & (dm > NINF)
  tp = ok_v.where(_fast_exp2((rv_raw - tm) * inv_t * _f32(LOG2E)) / ts, F0)
  dp = ok_d.where(_fast_exp2((rd_raw - dm) * inv_t * _f32(LOG2E)) / ds, F0)
  rp = (tp - dp).maximum(F0) + tp * _f32(1e-20)
  cand = ok_v.where(_fast_log2(rp.maximum(_f32(1e-38))) * _f32(LN2) + _u32_gumbel(seed_base ^ idx.cast(dtypes.uint32)), NINF)
  ogv, ogi = gv_r.after(s_it)[0].load(), gi_r.after(r_init, s_it)[0].load()
  take = (cand > ogv) | (cand.eq(ogv) & (idx.cast(dtypes.int32) < ogi))
  p2 = UOp.group(gv_r[0].store(take.where(cand, ogv)), gi_r[0].store(take.where(idx.cast(dtypes.int32), ogi))).end(s_it)
  bgv, bgi = _wg256_argmax(gv_r.after(p2)[0].load(), gi_r.after(p2)[0].load(), wave, lane)
  return UOp.group(rg_val[t_id, g_id.valid(tid.eq(0))].store(bgv), rg_idx[t_id, g_id.valid(tid.eq(0))].store(bgi)).end(lane, wave, wg).sink(
    arg=_kinfo(f"cdna_ver_res_p1_t{V_tok}", zero_est=True))

@functools.cache
def cdna_verify_draft_p3(V_tok:int, V:int, G:int=256) -> UOp:
  """1-WG final lossless verification -> out_res (1, V_tok + 1) + rng_ctr increment."""
  assert G == 256
  out_res, rng_ctr, t_arg = _p(0, (1, V_tok + 1), dtypes.int32), _p(1, (1,), dtypes.uint32), _p(2, (V_tok,), dtypes.int32)
  t_st, d_st = _p(3, (V_tok, 2), dtypes.float32), _p(4, (1, V_tok - 1, 2), dtypes.float32)
  rg_val, rg_idx = _p(5, (V_tok, G), dtypes.float32), _p(6, (V_tok, G), dtypes.int32)
  lg_v, lg_d = _p(7, (1, V_tok, V), dtypes.float32), _p(8, (1, V_tok - 1, V), dtypes.float32)
  toks_v, temp_in = _p(9, (1, V_tok), dtypes.int32), _p(10, (1,), dtypes.float32)

  wave, lane = UOp.range(4, 0, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, t_val, ctr_v = wave * 64 + lane, temp_in[0].load(), rng_ctr[0].load()
  is_samp, inv_t = t_val > F0, _f32(1.0) / t_val.maximum(_f32(1e-12))

  samps = [is_samp.where(_wg256_argmax(rg_val[t, tid].load(), rg_idx[t, tid].load(), wave, lane)[1], t_arg[t].load()) for t in range(V_tok)]
  st_out, all_ok, n_acc = [], UOp.const(True, dtypes.bool), _i32(0)
  for t in range(V_tok - 1):
    dtok = toks_v[0, t + 1].load()
    dtok_ok, dtok_s, s_t = (dtok >= 0) & (dtok < V), dtok.maximum(0).minimum(V - 1), samps[t]
    tp_k = _fast_exp2((lg_v[0, t, dtok_s].load() - t_st[t, 0].load()) * inv_t * _f32(LOG2E)) / t_st[t, 1].load().maximum(_f32(1e-30))
    dp_k = _fast_exp2((lg_d[0, t, dtok_s].load() - d_st[0, t, 0].load()) * inv_t * _f32(LOG2E)) / d_st[0, t, 1].load().maximum(_f32(1e-30))
    u_a = _u32_uniform((ctr_v * _u32(0x9e3779b9)) ^ _u32(((t + 503) * 0x85ebca6b) & 0xffffffff))
    acc_t = dtok_ok & is_samp.where((u_a * dp_k) < tp_k, s_t.eq(dtok))
    all_ok = all_ok & acc_t
    n_acc = n_acc + all_ok.cast(dtypes.int32)
    st_out.append(out_res[0, _wi(t).valid(tid.eq(0))].store(acc_t.where(dtok, s_t)))
  st_out.extend((out_res[0, _wi(V_tok - 1).valid(tid.eq(0))].store(samps[V_tok - 1]),
                 out_res[0, _wi(V_tok).valid(tid.eq(0))].store(n_acc),
                 rng_ctr[_wi(0).valid(tid.eq(0))].store(ctr_v + _u32(1))))
  return UOp.group(*st_out).end(lane, wave).sink(arg=_kinfo(f"cdna_ver_p3_t{V_tok}"))
