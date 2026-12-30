from __future__ import annotations
import functools, math
from tinygrad import UOp
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from slopkernels.src.amd import (LOG2E, WARP_SIZE, _amd_load, _fast_exp2,
                                 _lane_xor, _nat, _reg, _unbind, warp_reduce)
from slopkernels.src.amd_gguf import (IQ1_S, IQ3_XXS, Q2_K, Q4_K, Q5_K, QUANT_SIZES, _gemv_base,
                                      _load_grid_lds, _pack4_s8, _pin_f32, _qraw, _quant_q8_1_kernel, _sdot4_group_dot, _sudot4)

_GRID_LEN = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}
_SDOT4_QUANTS = set(QUANT_SIZES)
_SDOT4_XS_QUANTS = {Q4_K, Q5_K, Q2_K, IQ1_S}

def _quant_q8_1(rows:int, D:int) -> UOp:
  tv, iv = UOp.template("t", (1, 1 << 20), dtype=dtypes.weakint), UOp.template("i", (32, 1 << 20), dtype=dtypes.weakint)
  return _quant_q8_1_kernel(
    UOp.param(0, dtypes.uint32, (tv, iv // 32, 8)), UOp.param(1, dtypes.float32, (tv, iv // 32, 3)),
    UOp.param(2, dtypes.float32, (tv, iv)), tv, iv).specialize(t=rows, i=D)

def _p(slot:int, shape:tuple[int, ...], dt:DType) -> UOp: return UOp.param(slot, dt, shape)
def _sv(slot:int, name:str) -> UOp:
  # Signed ParamArg so negative start_pos guards are never folded away (Redline #8).
  return UOp.variable(name, -(1 << 20), 1 << 20).replace(arg=ParamArg(slot, dtypes.weakint, (-(1 << 20), 1 << 20), name, AddrSpace.ALU, None))

def _wred_sum(v:UOp) -> UOp:
  # dpp=False for m==16 prevents LLVM from sinking v_permlanex16 under narrow EXEC (Redline #7).
  return warp_reduce(v + _lane_xor(v, 16, dpp=False), masks=(8, 4, 2, 1), dpp=True)

def _wred_argmax(v:UOp, i:UOp, masks:tuple[int, ...]=(16, 8, 4, 2, 1)) -> tuple[UOp, UOp]:
  for m in masks:
    ov, oi = _lane_xor(v, m, dpp=(m != 16)), _lane_xor(i, m, dpp=(m != 16))
    tk = (ov > v) | (ov.eq(v) & (oi < i))
    v, i = tk.where(ov, v), tk.where(oi, i)
  return v, i

def _wred_lse(m:UOp, l:UOp, masks:tuple[int, ...]=(16, 8, 4, 2, 1)) -> tuple[UOp, UOp]:
  for step in masks:
    om, ol = _lane_xor(m, step, dpp=(step != 16)), _lane_xor(l, step, dpp=(step != 16))
    nm = (om > m).where(om, m)
    has_n = nm > UOp.const(-math.inf, dtypes.float32)
    l = has_n.where(l * _fast_exp2((m - nm) * LOG2E) + ol * _fast_exp2((om - nm) * LOG2E), UOp.const(0.0, dtypes.float32))
    m = nm
  return m, l

def _pcg_u24(idx:UOp, seed_u:UOp) -> UOp:
  h = ((idx.cast(dtypes.uint32) ^ (seed_u * UOp.const(0x9e3779b9, dtypes.uint32))) * UOp.const(747796405, dtypes.uint32)
       + UOp.const(2891336453, dtypes.uint32))
  h = ((h >> ((h >> 28) + UOp.const(4, dtypes.uint32))) ^ h) * UOp.const(277803737, dtypes.uint32)
  h = (h >> 22) ^ h
  # Strictly in (0, 1): 0 -> 1e-12, 0xffffff -> 16777215/16777216 < 1.0 (Redline #4).
  return ((h >> 8).cast(dtypes.float32) * UOp.const(1.0 / 16777216.0, dtypes.float32)).maximum(UOp.const(1e-12, dtypes.float32))

def _gumbel_from_u(u:UOp) -> UOp:
  ln2, eps = UOp.const(1.0 / LOG2E, dtypes.float32), UOp.const(1e-12, dtypes.float32)
  return -((-u.log2() * ln2).maximum(eps).log2() * ln2)

def _tanh_fast(x:UOp) -> UOp:
  e = _fast_exp2(x.abs() * UOp.const(-2.0 * LOG2E, dtypes.float32))
  return (x < 0.0).where(-1.0, 1.0) * (1.0 - e) * (1.0 + e).reciprocal()

def _finalize_scalar(v:UOp, scale:float, softcap:float) -> UOp:
  if scale != 1.0: v = v * UOp.const(scale, dtypes.float32)
  return _tanh_fast(v * UOp.const(1.0 / softcap, dtypes.float32)) * UOp.const(softcap, dtypes.float32) if softcap > 0.0 else v

def _wg_red_argmax_lse(wv:UOp, wi:UOp, wave:UOp, lane:UOp, waves:int,
                       wm:UOp|None=None, wl:UOp|None=None) -> tuple[UOp, UOp, UOp|None, UOp|None]:
  if waves == 1: return wv, wi, wm, wl
  z, ninf, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  lds_v, lds_i = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sts = [lds_v[wave.valid(lane.eq(0))].store(wv), lds_i[wave.valid(lane.eq(0))].store(wi)]
  lds_m = lds_l = None
  if wm is not None and wl is not None:
    lds_m, lds_l = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL), UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    sts.extend((lds_m[wave.valid(lane.eq(0))].store(wm), lds_l[wave.valid(lane.eq(0))].store(wl)))
  b = UOp.group(*sts).barrier()
  ok_w, lw = lane < waves, lane.minimum(waves - 1)
  red_ms = tuple(m for m in (16, 8, 4, 2, 1) if m < waves)
  fv, fi = _wred_argmax(ok_w.where(lds_v.after(b)[lw].load(), ninf), ok_w.where(lds_i.after(b)[lw].load(), inf_i), red_ms)
  fm, fl = ((_wred_lse(ok_w.where(lds_m.after(b)[lw].load(), ninf), ok_w.where(lds_l.after(b)[lw].load(), z), red_ms))
            if lds_m is not None and lds_l is not None else (None, None))
  return fv, fi, fm, fl

# ******** 1. Fused MoE Router + TopK + Unique-Expert Routing (parallel warp-per-token TopK + parallel scan) ********

@functools.cache
def moe_route_topk(T:int, E:int, K:int, routed_scale:float, has_bias:bool, *, scores_dt:DType, bias_dt:DType) -> UOp:
  assert 1 <= T <= 16 and E >= K >= 1 and E <= 512, f"invalid moe_route_topk dims T={T} E={E} K={K}"
  max_tiles = min(T * K, E)
  e_waves = max(1, (E + 31) // 32)
  waves = max(T, e_waves)
  assert waves <= 16, f"moe_route_topk waves={waves} > 16"
  threads = waves * 32
  e_per_lane = (E + 31) // 32
  p_probs = _p(0, (T * K,), dtypes.float32)
  p_tidx = _p(1, (T * K,), dtypes.int32)
  p_texp = _p(2, (max_tiles,), dtypes.int32)
  p_toff = _p(3, (max_tiles,), dtypes.int32)
  p_tcnt = _p(4, (max_tiles,), dtypes.int32)
  p_ttot = _p(5, (1,), dtypes.int32)
  p_r = _p(6, (1, T, E), scores_dt)
  p_b = _p(7, (E if has_bias else 1,), bias_dt)

  blk = UOp.range(1, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  z_f, z_i = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  ninf, inf_i = UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  one_f, eps_f = UOp.const(1.0, dtypes.float32), UOp.const(1e-30, dtypes.float32)

  cnt_lds = UOp.alloc((E,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  cur_lds = UOp.alloc((E,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  sel_lds = UOp.alloc((T * K,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  wsum_c = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  wsum_h = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL)

  # Phase 1: Zero cnt_lds in parallel (threads = waves*32 >= e_waves*32 >= E)
  c0 = cnt_lds[tid.minimum(E - 1).valid(tid < E)].store(z_i).barrier()

  # Phase 2: All T tokens do register-resident Top-K in parallel (1 wave per token, 0 workgroup barriers!)
  is_tok_w = wave < T
  t_safe = wave.minimum(T - 1)
  sc_reg = UOp.alloc((e_per_lane,), dtypes.float32, addrspace=AddrSpace.REG)
  rt_reg = UOp.alloc((e_per_lane,), dtypes.float32, addrspace=AddrSpace.REG)
  prb_reg = UOp.alloc((K,), dtypes.float32, addrspace=AddrSpace.REG)
  il = UOp.range(e_per_lane, 11)
  el = il * 32 + lane
  ok_e, el_s = is_tok_w & (el < E), el.minimum(E - 1)
  rv = ok_e.where(p_r[0, t_safe, el_s].load().float(), z_f)
  rv_ok = ok_e & rv.eq(rv)
  sv = rv_ok.where((one_f + _fast_exp2(-rv * LOG2E)).reciprocal(), z_f)
  bv = (ok_e & UOp.const(has_bias, dtypes.bool)).where(p_b[el_s if has_bias else UOp.const(0, dtypes.weakint)].load().float(), z_f)
  rt_raw = sv + bv
  rt_v = (rv_ok & rt_raw.eq(rt_raw)).where(rt_raw, ninf)
  st_reg = UOp.group(sc_reg.after(c0)[il].store(sv), rt_reg.after(c0)[il].store(rt_v)).end(il)

  psum_r = _reg((1,), 0.0, st_reg)
  sink_a = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  ki = UOp.range(K, 12)
  # Thread-local max across e_per_lane registers
  bm_v = _reg((1,), -math.inf, st_reg, ki)
  bm_i = (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0.after(st_reg, ki)[0].store(inf_i))
  im = UOp.range(e_per_lane, 13)
  em = im * 32 + lane
  ok_m = is_tok_w & (em < E)
  cv, ci = bm_v.after(im)[0].load(), bm_i.after(im)[0].load()
  xv = ok_m.where(rt_reg.after(st_reg, ki)[im].load(), ninf)
  xi = em.cast(dtypes.int32)
  tk = ok_m & ((xv > cv) | (xv.eq(cv) & (xi < ci)))
  m_done = UOp.group(bm_v[0].store(tk.where(xv, cv)), bm_i[0].store(tk.where(xi, ci))).end(im)
  wv, wi = _wred_argmax(bm_v.after(m_done)[0].load(), bm_i.after(m_done)[0].load())
  valid_w = is_tok_w & (wv > ninf) & (wi >= 0) & (wi < E)
  wi_s = wi.cast(dtypes.weakint).maximum(0).minimum(E - 1)
  # Extract winning score and mask out winner in registers (0 LDS!)
  win_sc_acc = _reg((1,), 0.0, m_done)
  im2 = UOp.range(e_per_lane, 14)
  em2 = im2 * 32 + lane
  hit_w = valid_w & em2.cast(dtypes.int32).eq(wi)
  mask_done = UOp.group(
    win_sc_acc[0].store(win_sc_acc.after(im2)[0].load() + hit_w.where(sc_reg.after(st_reg)[im2].load(), z_f)),
    rt_reg.after(m_done)[im2.valid(hit_w)].store(ninf),
  ).end(im2)
  win_sc = _wred_sum(win_sc_acc.after(mask_done)[0].load())
  is_l0 = is_tok_w & lane.eq(0)
  at_ok = is_l0 & valid_w
  upd_k = UOp.group(
    sel_lds.after(c0, ki)[(t_safe * K + ki).valid(is_l0)].store(valid_w.where(wi, UOp.const(-1, dtypes.int32))),
    prb_reg.after(c0, ki)[ki].store(win_sc),
    psum_r[0].store(psum_r.after(ki)[0].load() + win_sc),
    sink_a[0].store(_nat("(({1}) ? __atomic_fetch_add(({0}), 1, __ATOMIC_RELAXED) : 0)", dtypes.int32,
                         cnt_lds.after(c0, ki)[wi_s], at_ok, inline=False)),
  ).end(ki)
  ps_tot = psum_r.after(upd_k)[0].load()
  inv_s = (ps_tot > eps_f).where(UOp.const(routed_scale, dtypes.float32) * ps_tot.reciprocal(), z_f)
  kp = UOp.range(K, 15)
  st_p = p_probs[(t_safe * K + kp).valid(is_l0)].store(prb_reg.after(upd_k)[kp].load() * inv_s).end(kp).barrier()

  # Phase 3: Parallel warp-scan prefix sum over E (1 barrier!)
  cnt_f = cnt_lds.after(st_p)
  ok_t = tid < E
  c_val = ok_t.where(cnt_f[tid.minimum(E - 1)].load(), z_i)
  h_val = (c_val > z_i).cast(dtypes.int32)
  lc = lane.cast(dtypes.int32)
  def _wscan(v:UOp) -> UOp:
    for d in (1, 2, 4, 8, 16):
      p = _nat("__builtin_amdgcn_ds_bpermute({0}, {1})", dtypes.int32, (lc - d).maximum(0) << 2, v, inline=False)
      v = (lc >= d).where(v + p, v)
    return v
  cs, hs = _wscan(c_val), _wscan(h_val)
  b_ws = UOp.group(wsum_c[wave.valid(lane.eq(31))].store(cs), wsum_h[wave.valid(lane.eq(31))].store(hs)).barrier()
  # Sum wave totals for preceding waves (tiny scalar loop <= 16, 0 extra barriers!)
  wc_off = (wo0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(wo0.after(b_ws)[0].store(z_i))
  wh_off = (wh0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(wh0.after(b_ws)[0].store(z_i))
  wi_r = UOp.range(waves, 16)
  lt_w = wi_r < wave
  wo_done = UOp.group(
    wc_off[0].store(wc_off.after(wi_r)[0].load() + lt_w.where(wsum_c.after(b_ws)[wi_r].load(), z_i)),
    wh_off[0].store(wh_off.after(wi_r)[0].load() + lt_w.where(wsum_h.after(b_ws)[wi_r].load(), z_i)),
  ).end(wi_r)
  exc_c = wc_off.after(wo_done)[0].load() + cs - c_val
  exc_h = wh_off.after(wo_done)[0].load() + hs - h_val
  has_c = ok_t & (c_val > z_i) & (exc_h < max_tiles)
  eh_s = exc_h.cast(dtypes.weakint).maximum(0).minimum(max_tiles - 1)
  st_meta = UOp.group(
    cur_lds[tid.minimum(E - 1).valid(ok_t)].store(exc_c),
    p_texp[eh_s.valid(has_c)].store(tid.cast(dtypes.int32)),
    p_toff[eh_s.valid(has_c)].store(exc_c),
    p_tcnt[eh_s.valid(has_c)].store(c_val),
    p_ttot[UOp.const(0, dtypes.weakint).valid(tid.eq(E - 1))].store((exc_h + h_val).minimum(UOp.const(max_tiles, dtypes.int32))),
  ).barrier()

  # Phase 4: Parallel scatter of T*K slot indices into tok_idx via LDS atomic_fetch_add
  cur_r, sel_r = cur_lds.after(st_meta), sel_lds.after(st_p)
  sc_steps = (T * K + threads - 1) // threads
  si = UOp.range(sc_steps, 17)
  s_idx = tid + si * threads
  ok_s = s_idx < T * K
  se = ok_s.where(sel_r[s_idx.minimum(T * K - 1)].load(), UOp.const(-1, dtypes.int32))
  se_ok = ok_s & (se >= z_i) & (se < E)
  se_s = se.cast(dtypes.weakint).maximum(0).minimum(E - 1)
  z_idx = UOp.const(0, dtypes.weakint)
  st_sc = sink_a.after(st_meta, si)[0].store(_nat(
    "({{ if ({3}) {{ int _p = __atomic_fetch_add(({0}) + (int)({2}), 1, __ATOMIC_RELAXED); "
    "if (_p >= 0 && _p < {5}) ({1})[_p] = (int)({4}); }} 0; }})", dtypes.int32,
    cur_r.after(si)[z_idx], p_tidx[z_idx], se_s, se_ok, s_idx, UOp.const(T * K, dtypes.int32), inline=False)).end(si)

  return st_sc.end(lane, wave, blk).sink(arg=KernelInfo(name="moe_route_topk", opts_to_apply=()))

# ******** 2 & 3. Zero-LDS Routed sdot4 MoE (Gate+Up+SiTU & Down+Weighted, 0 K-loop barriers) ********

def _moe_routed_sdot4(raw_bytes:int, qt:int, E:int, out_dim:int, in_dim:int, T:int, K:int, has_scale:bool, *,
                      scale_dt:DType, n_r:int, gate_up:bool, w_rows:int, stream_w:bool):
  max_tiles, G_cnt, threads = min(T * K, E), in_dim // 32, w_rows * 32
  row_blks = out_dim // (w_rows * (1 if gate_up else n_r))
  steps, x_rows, total_out = (G_cnt + 31) // 32, T if gate_up else T * K, (2 * out_dim) if gate_up else out_dim
  p_out = _p(0, (T * K, out_dim), dtypes.float32)
  p_raw = _p(1, (raw_bytes,), dtypes.uint8)
  p_xq = _p(2, (x_rows, G_cnt, 8), dtypes.uint32)
  p_xds = _p(3, (x_rows, G_cnt, 3), dtypes.float32)
  off = 0 if gate_up else 1
  p_probs = None if gate_up else _p(4, (T * K,), dtypes.float32)
  p_scale = _p(4 + off, (E if has_scale else 1,), scale_dt)
  p_grid = _p(5 + off, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  p_tidx, p_texp = _p(6 + off, (T * K,), dtypes.int32), _p(7 + off, (max_tiles,), dtypes.int32)
  p_toff, p_tcnt, p_ttot = _p(8 + off, (max_tiles,), dtypes.int32), _p(9 + off, (max_tiles,), dtypes.int32), _p(10 + off, (1,), dtypes.int32)

  gid = UOp.range(max_tiles * row_blks, 0, AxisType.GLOBAL)
  block_m, rblk = gid // row_blks, gid % row_blks
  w_row, lane = UOp.range(w_rows, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, row_base = w_row * 32 + lane, (rblk * w_rows + w_row) * (1 if gate_up else n_r)

  guard = _nat("({{ if ((int)({0}) >= (int)({1})) return; 0; }})", dtypes.int32, block_m, p_ttot[0].load(), inline=False)
  exp_raw = p_texp.after(guard)[block_m].load().cast(dtypes.weakint)
  exp_ok, exp_id = (exp_raw >= 0) & (exp_raw < E), exp_raw.maximum(0).minimum(E - 1)
  off_m = p_toff.after(guard)[block_m].load().cast(dtypes.weakint).maximum(0).minimum(T * K - 1)
  cnt_m = p_tcnt.after(guard)[block_m].load().cast(dtypes.weakint).maximum(0).minimum(T)
  raw_g, xq_g, xds_g, out_g = p_raw.after(guard), p_xq.after(guard), p_xds.after(guard), p_out.after(guard)
  grid_use = _load_grid_lds(p_grid.after(guard), qt, tid, threads, expand_iq3x=False) if qt == IQ3_XXS else p_grid.after(guard)

  tok_lds = UOp.alloc((T,), dtypes.weakint, addrspace=AddrSpace.LOCAL)
  tid_m = tid.minimum(T - 1)
  ok_t = (tid < T) & (tid_m < cnt_m)
  t_raw = ok_t.where(p_tidx.after(guard)[(off_m + tid_m).minimum(T * K - 1).valid(ok_t)].load(), UOp.const(0, dtypes.int32))
  t_val = t_raw.cast(dtypes.weakint).maximum(0).minimum(T * K - 1)
  if gate_up:
    src_lds = UOp.alloc((T,), dtypes.weakint, addrspace=AddrSpace.LOCAL)
    tl_done = UOp.group(tok_lds.after(guard)[tid_m.valid(tid < T)].store(t_val),
                        src_lds.after(guard)[tid_m.valid(tid < T)].store((t_val // K).maximum(0).minimum(T - 1))).barrier()
    tok_r, src_r = tok_lds.after(tl_done), src_lds.after(tl_done)
  else:
    tl_done = tok_lds.after(guard)[tid_m.valid(tid < T)].store(t_val).barrier()
    tok_r = src_r = tok_lds.after(tl_done)

  need_xs = qt in _SDOT4_XS_QUANTS
  z, z32i = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  acc = _reg((n_r, T), 0.0, guard, tl_done)
  wr, sc_r = UOp.alloc((n_r, 8), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((n_r, 4), dtypes.float32, addrspace=AddrSpace.REG)
  wr_1, sc_1 = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  xqb = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG)
  s0r, s1r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)

  rq = _qraw(raw_g, qt)
  e_off = exp_id * (total_out * in_dim * (QUANT_SIZES[qt] // rq.dtype.itemsize) // 256)

  s = UOp.range(steps, 5)
  grp_raw = lane + s * 32
  valid_g, grp = grp_raw < G_cnt, grp_raw.minimum(G_cnt - 1)
  r_w = UOp.range(n_r, 26)
  w_row_i = (row_base + r_w * out_dim) if gate_up else (row_base + r_w)
  base = e_off + _gemv_base(qt, rq.dtype.itemsize, w_row_i, grp, UOp.const(total_out, dtypes.weakint),
                            UOp.const(in_dim, dtypes.weakint), UOp.const(0, dtypes.weakint), None)
  w1d = _sdot4_group_dot(rq, base, grp % 8, qt, grid_use, wr_1, sc_1, stream_w=stream_w, lane=lane, deps=(guard, tl_done, s, r_w))
  jc, cc = UOp.range(8, 24), UOp.range(4, 25)
  wd = UOp.group(wr.after(s, r_w)[r_w, jc].store(wr_1.after(w1d)[jc].load()).end(jc),
                 sc_r.after(s, r_w)[r_w, cc].store(sc_1.after(w1d)[cc].load()).end(cc)).end(r_w)
  wr_r, sc_v = wr.after(wd), sc_r.after(wd)

  ti = UOp.range(T, 40)
  brk = _nat("({{ if ((int)({0}) >= (int)({1})) break; 0; }})", dtypes.int32, ti, cnt_m, inline=False)
  sr_i = src_r.after(brk)[ti].load()
  v0, v1 = _amd_load(xq_g.after(brk)[sr_i, grp, 0], 4), _amd_load(xq_g.after(brk)[sr_i, grp, 4], 4)
  xqr = xqb.after(xqb.after(guard, tl_done, s, wd, ti, brk).store(v0.cat(v1)))
  xd = xds_g.after(brk)[sr_i, grp, 0].load()
  xs0 = xds_g.after(brk)[sr_i, grp, 1].load() if need_xs else z
  xs1 = xds_g.after(brk)[sr_i, grp, 2].load() if need_xs else z
  rd = UOp.range(n_r, 41)
  s0i = s0r.after(s0r.after(guard, tl_done, s, wd, ti, brk, rd)[0].store(z32i))
  s1i = s1r.after(s1r.after(guard, tl_done, s, wd, ti, brk, rd)[0].store(z32i))
  jd = UOp.range(4, 42)
  du = UOp.group(s0r[0].store(_sudot4(wr_r[rd, jd].load(), xqr[jd].load(), s0i.after(jd)[0].load())),
                 s1r[0].store(_sudot4(wr_r[rd, jd + 4].load(), xqr[jd + 4].load(), s1i.after(jd)[0].load()))).end(jd)
  dv = (s0r.after(du)[0].load().float() * sc_v[rd, 0].load() + s1r.after(du)[0].load().float() * sc_v[rd, 1].load()) * xd
  if need_xs: dv = dv + sc_v[rd, 2].load() * xs0 + sc_v[rd, 3].load() * xs1
  delta = valid_g.where(dv, z)
  upd = UOp.group(*(acc[rd, k].store(acc.after(guard, tl_done, s, wd, ti, brk)[rd, k].load() + ti.eq(k).where(delta, z))
                    for k in range(T))).end(rd, ti, s)
  sc_e = exp_ok.where(p_scale.after(guard)[exp_id].load().float(), z) if has_scale else exp_ok.where(UOp.const(1.0, dtypes.float32), z)
  return acc.after(upd), guard, tok_r, cnt_m, out_g, p_probs, sc_e, row_base, w_row, lane, gid

@functools.cache
def moe_gate_up_situ(raw_bytes:int, qt:int, E:int, H_ffn:int, D:int, T:int, K:int, situ_beta:float, situ_linear_beta:float,
                     has_scale:bool, *, scale_dt:DType, w_rows:int=4, stream_w:bool=True) -> UOp:
  assert qt in _SDOT4_QUANTS and D % 32 == 0 and H_ffn % w_rows == 0 and 2 <= T <= 16
  acc_f, _, tok_r, cnt_m, out_g, _, sc_e, row, w_row, lane, gid = _moe_routed_sdot4(
    raw_bytes, qt, E, H_ffn, D, T, K, has_scale, scale_dt=scale_dt, n_r=2, gate_up=True, w_rows=w_rows, stream_w=stream_w)
  inv_b, b_f = UOp.const(1.0 / situ_beta, dtypes.float32), UOp.const(situ_beta, dtypes.float32)
  inv_lb, lb_f = UOp.const(1.0 / situ_linear_beta, dtypes.float32), UOp.const(situ_linear_beta, dtypes.float32)
  one_f = UOp.const(1.0, dtypes.float32)
  t_ep = UOp.range(T, 60)
  vg, vu = acc_f[0, 0].load(), acc_f[1, 0].load()
  for k in range(1, T):
    vg, vu = t_ep.eq(k).where(acc_f[0, k].load(), vg), t_ep.eq(k).where(acc_f[1, k].load(), vu)
  g_tot, u_tot = _wred_sum(vg) * sc_e, _wred_sum(vu) * sc_e
  act = _tanh_fast(g_tot * inv_b) * b_f * (one_f + _fast_exp2(-g_tot * LOG2E)).reciprocal() * _tanh_fast(u_tot * inv_lb) * lb_f
  ep = out_g[tok_r[t_ep].load().valid(lane.eq(0) & (t_ep < cnt_m)), row].store(act).end(t_ep)
  return ep.end(lane, w_row, gid).sink(arg=KernelInfo(name="moe_gate_up_situ", opts_to_apply=()))

def _moe_down_weighted_body(raw_bytes:int, qt:int, E:int, D:int, H_ffn:int, T:int, K:int, has_scale:bool, *,
                            scale_dt:DType, w_rows:int=4, rpw:int=2, stream_w:bool=True) -> UOp:
  acc_f, guard, tok_r, cnt_m, out_g, p_probs, sc_e, row_base, w_row, lane, gid = _moe_routed_sdot4(
    raw_bytes, qt, E, D, H_ffn, T, K, has_scale, scale_dt=scale_dt, n_r=rpw, gate_up=False, w_rows=w_rows, stream_w=stream_w)
  assert p_probs is not None
  t_ep, r_ep = UOp.range(T, 60), UOp.range(rpw, 61)
  v_sel = UOp.const(0.0, dtypes.float32)
  for k in range(T):
    vk = acc_f[0, k].load()
    for ri in range(1, rpw): vk = r_ep.eq(ri).where(acc_f[ri, k].load(), vk)
    v_sel = t_ep.eq(k).where(vk, v_sel)
  slot_ep = tok_r[t_ep].load()
  wt = sc_e * p_probs.after(guard)[slot_ep].load()
  ep = out_g[slot_ep.valid(lane.eq(0) & (t_ep < cnt_m)), row_base + r_ep].store(_wred_sum(v_sel) * wt).end(r_ep, t_ep)
  return ep.end(lane, w_row, gid).sink(arg=KernelInfo(name="moe_down_weighted", opts_to_apply=()))

@functools.cache
def moe_down_weighted(raw_bytes:int, qt:int, E:int, D:int, H_ffn:int, T:int, K:int, has_scale:bool, *,
                      x_dt:DType, scale_dt:DType, w_rows:int=4, rpw:int=2, stream_w:bool=True) -> UOp:
  assert qt in _SDOT4_QUANTS and H_ffn % 32 == 0 and D % (w_rows * rpw) == 0 and 2 <= T <= 16 and x_dt == dtypes.float32
  max_tiles, G_cnt = min(T * K, E), H_ffn // 32
  p_out = _p(0, (T * K, D), dtypes.float32)
  p_raw = _p(1, (raw_bytes,), dtypes.uint8)
  p_x = _p(2, (T * K, H_ffn), x_dt)
  p_probs = _p(3, (T * K,), dtypes.float32)
  p_scale = _p(4, (E if has_scale else 1,), scale_dt)
  p_grid = _p(5, (_GRID_LEN.get(qt, 1),), dtypes.uint32)
  p_tidx, p_texp = _p(6, (T * K,), dtypes.int32), _p(7, (max_tiles,), dtypes.int32)
  p_toff, p_tcnt, p_ttot = _p(8, (max_tiles,), dtypes.int32), _p(9, (max_tiles,), dtypes.int32), _p(10, (1,), dtypes.int32)
  xq, xds = UOp.alloc((T * K, G_cnt, 8), dtypes.uint32, slot=0), UOp.alloc((T * K, G_cnt, 3), dtypes.float32, slot=1)
  kq = _quant_q8_1(T * K, H_ffn)
  kb = _moe_down_weighted_body(raw_bytes, qt, E, D, H_ffn, T, K, has_scale,
                               scale_dt=scale_dt, w_rows=w_rows, rpw=rpw, stream_w=stream_w)
  cq = kq.call(xq, xds, p_x)
  return UOp.sink(kb.call(p_out, p_raw, xq.after(cq), xds.after(cq), p_probs, p_scale, p_grid, p_tidx, p_texp, p_toff, p_tcnt, p_ttot))

# ******** 4. Fused ShortConv Ring Update + Optional K-Sum + Residual ********

@functools.cache
def post_conv_res(T:int, D:int, K_conv:int, R_conv:int, K_reduce:int, n_res:int, append_blk:bool, *,
                  x_dt:DType, w_dt:DType, st_dt:DType, res_dt:DType) -> UOp:
  assert 1 <= T <= 8 and D % 32 == 0 and K_conv >= 1 and R_conv > K_conv + T and n_res >= 1, f"invalid post_conv_res T={T} D={D}"
  n_out, n_keep = n_res + (1 if append_blk else 0), n_res if append_blk else n_res - 1
  waves = min(8, max(1, (D + 31) // 32))
  threads = waves * 32
  blks = (D + threads - 1) // threads
  p_out = _p(0, (1, T, n_out, D), dtypes.float32)
  p_st = _p(1, (1, R_conv, D), st_dt)
  p_x = _p(2, (T * K_reduce, D), x_dt)
  p_w = _p(3, (D, K_conv), w_dt)
  p_res = _p(4, (1, T, n_res, D), res_dt)
  sp = _unbind(_sv(5, "start_pos"))
  p_probs = _p(6, (T * K_reduce,), dtypes.float32) if K_reduce > 1 else None

  blk, wave, lane = UOp.range(blks, 0, AxisType.GLOBAL), UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  c = blk * threads + wave * 32 + lane
  ok_c, c_s = c < D, c.minimum(D - 1)
  sp_ok = sp >= 0
  sp_s = sp.maximum(0)
  hist = K_conv - 1
  z = UOp.const(0.0, dtypes.float32)
  inv_norm = UOp.const(1.0 / math.sqrt(K_conv + 1), dtypes.float32)

  # Load K_conv-1 history slots + T current (summed across K_reduce) into registers FIRST (WAR safety, Redline #8)
  buf = UOp.alloc((hist + T,), dtypes.float32, addrspace=AddrSpace.REG)
  h_i = UOp.range(hist, 10)
  pos_h = sp_s - hist + h_i
  h_ok = ok_c & sp_ok & (pos_h >= 0)
  h_val = h_ok.where(p_st[0, (pos_h.maximum(0)) % R_conv, c_s].load().float(), z)
  b1 = buf[h_i].store(h_val).end(h_i)

  t_i = UOp.range(T, 11)
  if K_reduce == 1:
    xv = ok_c.where(p_x[t_i, c_s].load().float(), z)
  else:
    assert p_probs is not None
    s_reg = _reg((1,), 0.0, b1, t_i)
    kr = UOp.range(K_reduce, 12)
    sl = t_i * K_reduce + kr
    pr = p_probs[sl].load()
    ok_s = ok_c & pr.ne(z) & pr.eq(pr)
    su = s_reg[0].store(s_reg.after(kr)[0].load() + ok_s.where(p_x[sl.valid(ok_s), c_s].load().float(), z)).end(kr)
    xv = s_reg.after(su)[0].load()
  b2 = buf.after(b1)[hist + t_i].store(xv).end(t_i)
  buf_r = buf.after(b2)

  # Load conv weights (K_conv scalars per channel)
  wv = [ok_c.where(p_w[c_s, j].load().float(), z) for j in range(K_conv)]

  # Store T new state slots (AFTER history reads b1 -> explicit WAR edge!) + update residual stream directly
  t_o = UOp.range(T, 13)
  acc_c = z
  for j in range(K_conv):
    acc_c = acc_c + buf_r[t_o + j].load() * wv[j]
  y_val = (buf_r[hist + t_o].load() + acc_c) * inv_norm
  if not append_blk: y_val = y_val + ok_c.where(p_res[0, t_o, n_res - 1, c_s].load().float(), z)
  st_pos = (sp_s + t_o) % R_conv
  sts = [
    p_st.after(b1)[0, st_pos.valid(ok_c & sp_ok), c_s].store(buf_r[hist + t_o].load().cast(st_dt)),
    p_out[0, t_o, n_out - 1, c_s.valid(ok_c)].store(y_val),
  ]
  if n_keep > 0:
    k_r = UOp.range(n_keep, 14)
    sts.append(p_out[0, t_o, k_r, c_s.valid(ok_c)].store(p_res[0, t_o, k_r, c_s].load().float()).end(k_r))
  st_all = UOp.group(*sts).end(t_o)
  return st_all.end(lane, wave, blk).sink(arg=KernelInfo(name="post_conv_res", opts_to_apply=()))

# ******** 5. Fused K/V ShortConv + ClipNorm(K)/RMSNorm(V) + KV Cache Write ********

@functools.cache
def kv_conv_norm_cache(T:int, n_kv_heads:int, head_dim:int, K_conv:int, R_conv:int, N_kv:int, ring_kv:int, has_taps:bool,
                       qk_clip:float, eps:float, *, xk_dt:DType, xv_dt:DType, tk_dt:DType, tv_dt:DType,
                       wk_dt:DType, wv_dt:DType, kst_dt:DType, vst_dt:DType, kv_dt:DType) -> UOp:
  assert 1 <= T <= 16 and head_dim % 32 == 0 and head_dim <= 256 and K_conv >= 1 and R_conv >= K_conv - 1 + T, (
    f"invalid kv_conv_norm_cache head_dim={head_dim} T={T} R_conv={R_conv} K_conv={K_conv}")
  C = n_kv_heads * head_dim
  waves = head_dim // 32
  p_kv = _p(0, (2, 1, n_kv_heads, N_kv, head_dim), kv_dt)
  p_kst = _p(1, (1, R_conv, C), kst_dt)
  p_vst = _p(2, (1, R_conv, C), vst_dt)
  p_xk = _p(3, (1, T, C), xk_dt)
  p_xv = _p(4, (1, T, C), xv_dt)
  p_wk = _p(5, (C, K_conv), wk_dt)
  p_wv = _p(6, (C, K_conv), wv_dt)
  p_tk = _p(7, (1, T, n_kv_heads * K_conv) if has_taps else (1,), tk_dt)
  p_tv = _p(8, (1, T, n_kv_heads * K_conv) if has_taps else (1,), tv_dt)
  sp = _unbind(_sv(9, "start_pos"))

  # 2 * n_kv_heads WGs: [0..n_kv_heads-1] = K (clip_norm), [n_kv_heads..2*n_kv_heads-1] = V (rmsnorm)
  blk = UOp.range(2 * n_kv_heads, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  is_v = blk >= n_kv_heads
  h_idx = blk % n_kv_heads
  d_idx = wave * 32 + lane
  c_idx = h_idx * head_dim + d_idx
  sp_ok, sp_s = sp >= 0, sp.maximum(0)
  hist, z = K_conv - 1, UOp.const(0.0, dtypes.float32)
  inv_norm = UOp.const(1.0 / math.sqrt((2 if has_taps else 1) * K_conv + 1), dtypes.float32)

  # Load history + T inputs (WAR safety: read state before writing!)
  buf = UOp.alloc((hist + T,), dtypes.float32, addrspace=AddrSpace.REG)
  h_i = UOp.range(hist, 10)
  pos_h = sp_s - hist + h_i
  h_ok = sp_ok & (pos_h >= 0)
  h_pos = pos_h.maximum(0) % R_conv
  h_val = h_ok.where(is_v.where(p_vst[0, h_pos, c_idx].load().float(), p_kst[0, h_pos, c_idx].load().float()), z)
  b1 = buf[h_i].store(h_val).end(h_i)

  t_i = UOp.range(T, 11)
  x_val = is_v.where(p_xv[0, t_i, c_idx].load().float(), p_xk[0, t_i, c_idx].load().float())
  b2 = buf.after(b1)[hist + t_i].store(x_val).end(t_i)
  buf_r = buf.after(b2)

  # Write T new slots into k_st / v_st AFTER history loads b1
  t_st = UOp.range(T, 12)
  st_pos = (sp_s + t_st) % R_conv
  st_upd = UOp.group(
    p_kst.after(b1)[0, st_pos.valid(sp_ok & is_v.logical_not()), c_idx].store(buf_r[hist + t_st].load().cast(kst_dt)),
    p_vst.after(b1)[0, st_pos.valid(sp_ok & is_v), c_idx].store(buf_r[hist + t_st].load().cast(vst_dt)),
  ).end(t_st)

  # Base conv weights
  w_base = [is_v.where(p_wv[c_idx, j].load().float(), p_wk[c_idx, j].load().float()) for j in range(K_conv)]
  lds_ss = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None

  # For each t in 0..T-1: compute conv output, reduce sum-of-squares across head_dim, normalize, write kv_c
  t_o = UOp.range(T, 13)
  acc_c = z
  for j in range(K_conv):
    wj = w_base[j]
    if has_taps:
      # taps is flipped along K_conv (see _conv: .flip(-1))
      tj_idx = h_idx * K_conv + (K_conv - 1 - j)
      wj = wj + is_v.where(p_tv[0, t_o, tj_idx].load().float(), p_tk[0, t_o, tj_idx].load().float())
    acc_c = acc_c + buf_r[t_o + j].load() * wj
  yv = (buf_r[hist + t_o].load() + acc_c) * inv_norm
  ws = _wred_sum(yv * yv)
  if lds_ss is not None:
    b_ss = lds_ss.after(t_o)[wave.valid(lane.eq(0))].store(ws).barrier()
    wi = UOp.range(waves, 14)
    ss = lds_ss.after(b_ss)[wi].load().reduce(wi, arg=(Ops.ADD, 0))
  else:
    ss = ws
  k_scale = UOp.const(qk_clip, dtypes.float32) * ss.sqrt().maximum(UOp.const(qk_clip, dtypes.float32)).reciprocal()
  v_scale = (ss * UOp.const(1.0 / head_dim, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  out_v = (yv * is_v.where(v_scale, k_scale)).cast(kv_dt)
  kv_raw = sp_s + t_o
  kv_pos = (kv_raw % ring_kv) if ring_kv > 0 else kv_raw
  kv_ok = sp_ok & (kv_pos >= 0) & (kv_pos < N_kv)
  kv_p = kv_pos.maximum(0).minimum(N_kv - 1).valid(kv_ok)
  st_one = p_kv.after(st_upd)[is_v.cast(dtypes.weakint), 0, h_idx, kv_p, d_idx].store(out_v)
  st_kv = (st_one.barrier() if lds_ss is not None else st_one).end(t_o)
  return st_kv.end(lane, wave, blk).sink(arg=KernelInfo(name="kv_conv_norm_cache", opts_to_apply=()))

# ******** 6. Fused DFlash Markov W2 + Bias + Finalize + Online Softmax + Sample ********

def _dflash_markov_part(padded_vocab:int, vocab_size:int, d_rank:int, *, scale:float, softcap:float, chunks:int, waves:int,
                        w_dt:DType, b_dt:DType, m_dt:DType, l_dt:DType) -> UOp:
  assert d_rank % 32 == 0, f"dflash_markov_head requires d_rank % 32 == 0, got {d_rank}"
  p_col = _p(0, (vocab_size,), dtypes.float32)
  p_cv = _p(1, (1, chunks), dtypes.float32)
  p_ci = _p(2, (1, chunks), dtypes.int32)
  p_cm = _p(3, (1, chunks), dtypes.float32)
  p_cl = _p(4, (1, chunks), dtypes.float32)
  p_w = _p(5, (vocab_size, d_rank), w_dt)
  p_b = _p(6, (vocab_size,), b_dt)
  p_m = _p(7, (1, d_rank), m_dt)
  p_lg = _p(8, (1, padded_vocab), l_dt)
  p_temp = _p(9, (1,), dtypes.float32)
  p_seed = _p(10, (2,), dtypes.uint32)
  p_cnt = _p(11, (2,), dtypes.uint32)

  threads = waves * 32
  k_vec = 8 if d_rank % 256 == 0 else (4 if d_rank % 128 == 0 else 1)
  k_steps = d_rank // (32 * k_vec)
  rows_per_step = chunks * waves
  n_it = (vocab_size + rows_per_step - 1) // rows_per_step
  z, ninf, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)

  c = UOp.range(chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane

  # Load markov_in (d_rank floats, 1 KB) into LDS once per WG
  m_lds = UOp.alloc((d_rank,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ml_steps = (d_rank + threads - 1) // threads
  ml = UOp.range(ml_steps, 2)
  mi = tid + ml * threads
  b_m = m_lds[mi.minimum(d_rank - 1).valid(mi < d_rank)].store(p_m[0, mi.minimum(d_rank - 1)].load().float()).end(ml).barrier()
  m_r = m_lds.after(b_m)

  tv = p_temp[0].load()
  use_temp = tv > z
  inv_t = tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal()
  sd = p_seed[0].load() ^ p_seed[1].load() ^ p_cnt[0].load() ^ p_cnt[1].load()

  bv, bi = _reg((1,), -math.inf, b_m), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0.after(b_m)[0].store(inf_i))
  bm, bl = _reg((1,), -math.inf, b_m), _reg((1,), 0.0, b_m)

  it = UOp.range(n_it, 3)
  row = (it * chunks + c) * waves + wave
  ok_r, row_s = row < vocab_size, row.minimum(vocab_size - 1)

  # Wave-cooperative dot product over d_rank (coalesced 16B/lane nontemporal load for BF16 d_rank=256)
  dot_r = _reg((1,), 0.0, b_m, it)
  ks = UOp.range(k_steps, 4)
  k0 = (ks * 32 + lane) * k_vec
  if k_vec > 1:
    wv = _amd_load(p_w[row_s, k0], k_vec, stream=True)
    acc_k = dot_r.after(ks)[0].load()
    for j in range(k_vec): acc_k = acc_k + wv[j].float() * m_r[k0 + j].load()
  else:
    acc_k = dot_r.after(ks)[0].load() + p_w[row_s, k0].load(arg="nontemporal").float() * m_r[k0].load()
  d_done = dot_r[0].store(acc_k).end(ks)
  dot_v = _wred_sum(dot_r.after(d_done)[0].load())

  # Lane 0 owns the row scalar finalize + optional col store + online lse + argmax
  raw_v = p_lg[0, row_s].load().float() + dot_v + p_b[row_s].load().float()
  fin_v = _finalize_scalar(raw_v, scale, softcap)
  col_v = use_temp.where(fin_v * inv_t, fin_v)
  st_col = p_col[row_s.valid(ok_r & lane.eq(0) & use_temp)].store(col_v)

  # Online softmax stats (only when use_temp)
  cm_v, cl_v = bm.after(it)[0].load(), bl.after(it)[0].load()
  nm_v = (col_v > cm_v).where(col_v, cm_v)
  nl_v = (nm_v > ninf).where(cl_v * _fast_exp2((cm_v - nm_v) * LOG2E) + _fast_exp2((col_v - nm_v) * LOG2E), z)
  do_lse = ok_r & lane.eq(0) & use_temp

  # Greedy or Gumbel score
  g_v = use_temp.where(col_v + _gumbel_from_u(_pcg_u24(row_s, sd)), col_v)
  ri = row_s.cast(dtypes.int32)
  cv, ci = bv.after(it)[0].load(), bi.after(it)[0].load()
  tk = ok_r & lane.eq(0) & ((g_v > cv) | (g_v.eq(cv) & (ri < ci)))
  loop_done = UOp.group(
    st_col,
    bm[0].store(do_lse.where(nm_v, cm_v)),
    bl[0].store(do_lse.where(nl_v, cl_v)),
    bv[0].store(tk.where(g_v, cv)),
    bi[0].store(tk.where(ri, ci)),
  ).end(it)

  fv, fi, fm, fl = _wg_red_argmax_lse(bv.after(loop_done)[0].load(), bi.after(loop_done)[0].load(), wave, lane, waves,
                                      bm.after(loop_done)[0].load(), bl.after(loop_done)[0].load())
  assert fm is not None and fl is not None
  w0 = wave.eq(0) & lane.eq(0)
  return UOp.group(
    p_cv[0, c.valid(w0)].store(fv), p_ci[0, c.valid(w0)].store(fi),
    p_cm[0, c.valid(w0)].store(fm), p_cl[0, c.valid(w0)].store(fl),
  ).end(lane, wave, c).sink(arg=KernelInfo(name="dflash_markov_part", opts_to_apply=()))

def _vocab_comb(n_rows:int, chunks:int, vocab_size:int, name:str) -> UOp:
  waves = max(1, chunks // 32)
  assert chunks == waves * 32 and waves <= 16
  p_tok, p_lse = _p(0, (n_rows,), dtypes.int32), _p(1, (n_rows,), dtypes.float32)
  p_cv, p_ci = _p(2, (n_rows, chunks), dtypes.float32), _p(3, (n_rows, chunks), dtypes.int32)
  p_cm, p_cl = _p(4, (n_rows, chunks), dtypes.float32), _p(5, (n_rows, chunks), dtypes.float32)
  p_temp = _p(6, (1,), dtypes.float32)

  row = UOp.range(n_rows, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  z, ninf, ln2 = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(1.0 / LOG2E, dtypes.float32)
  wv, wi = _wred_argmax(p_cv[row, tid].load(), p_ci[row, tid].load())
  wm, wl = _wred_lse(p_cm[row, tid].load(), p_cl[row, tid].load())
  _, fi, fm, fl = _wg_red_argmax_lse(wv, wi, wave, lane, waves, wm, wl)
  assert fm is not None and fl is not None
  fi = ((fi >= 0) & (fi < vocab_size)).where(fi, UOp.const(0, dtypes.int32))
  lse = ((p_temp[0].load() > z) & (fm > ninf)).where(fm + fl.maximum(UOp.const(1e-30, dtypes.float32)).log2() * ln2, z)
  w0 = wave.eq(0) & lane.eq(0)
  return UOp.group(p_tok[row.valid(w0)].store(fi), p_lse[row.valid(w0)].store(lse)).end(lane, wave, row).sink(
    arg=KernelInfo(name=name, opts_to_apply=()))

@functools.cache
def dflash_markov_head(padded_vocab:int, vocab_size:int, d_rank:int, *, scale:float, softcap:float,
                       w_dt:DType, b_dt:DType, m_dt:DType, l_dt:DType) -> UOp:
  chunks = 256 if vocab_size >= 4096 else 32
  p_tok = _p(0, (1,), dtypes.int32)
  p_col = _p(1, (vocab_size,), dtypes.float32)
  p_lse = _p(2, (1,), dtypes.float32)
  p_w = _p(3, (vocab_size, d_rank), w_dt)
  p_b = _p(4, (vocab_size,), b_dt)
  p_m = _p(5, (1, d_rank), m_dt)
  p_lg = _p(6, (1, padded_vocab), l_dt)
  p_temp = _p(7, (1,), dtypes.float32)
  p_seed = _p(8, (2,), dtypes.uint32)
  p_cnt = _p(9, (2,), dtypes.uint32)
  cv, ci = UOp.alloc((1, chunks), dtypes.float32, slot=0), UOp.alloc((1, chunks), dtypes.int32, slot=1)
  cm, cl = UOp.alloc((1, chunks), dtypes.float32, slot=2), UOp.alloc((1, chunks), dtypes.float32, slot=3)
  kp = _dflash_markov_part(padded_vocab, vocab_size, d_rank, scale=scale, softcap=softcap, chunks=chunks, waves=8,
                           w_dt=w_dt, b_dt=b_dt, m_dt=m_dt, l_dt=l_dt)
  kc = _vocab_comb(1, chunks, vocab_size, "dflash_markov_comb")
  cp = kp.call(p_col, cv, ci, cm, cl, p_w, p_b, p_m, p_lg, p_temp, p_seed, p_cnt)
  return UOp.sink(kc.call(p_tok, p_lse, cv.after(cp), ci.after(cp), cm.after(cp), cl.after(cp), p_temp))

# ******** 7. Fused Lossless Speculative Verification (fast 1-pass greedy + exact temp>0) ********

def _verify_p1(n_rows:int, padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, chunks:int, waves:int, l_dt:DType) -> UOp:
  p_cv = _p(0, (n_rows, chunks), dtypes.float32)
  p_ci = _p(1, (n_rows, chunks), dtypes.int32)
  p_cm = _p(2, (n_rows, chunks), dtypes.float32)
  p_cl = _p(3, (n_rows, chunks), dtypes.float32)
  p_lg = _p(4, (1, n_rows, padded_vocab), l_dt)
  p_temp = _p(5, (1,), dtypes.float32)

  nt = waves * 32
  n_it = (vocab_size + chunks * nt - 1) // (chunks * nt)
  z, ninf, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)

  gid = UOp.range(n_rows * chunks, 0, AxisType.GLOBAL)
  row, c = gid // chunks, gid % chunks
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  tv = p_temp[0].load()
  use_temp = tv > z
  inv_t = tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal()

  bv, bi = _reg((1,), -math.inf), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0[0].store(inf_i))
  bm, bl = _reg((1,), -math.inf), _reg((1,), 0.0)

  it = UOp.range(n_it, 2)
  idx = (it * chunks + c) * nt + tid
  ok, idx_s = idx < vocab_size, idx.minimum(vocab_size - 1)
  fin_v = _finalize_scalar(p_lg[0, row, idx_s].load().float(), scale, softcap)
  col_v = use_temp.where(fin_v * inv_t, fin_v)

  cv, ci = bv.after(it)[0].load(), bi.after(it)[0].load()
  xi = idx_s.cast(dtypes.int32)
  tk = ok & ((col_v > cv) | (col_v.eq(cv) & (xi < ci)))
  cm_v, cl_v = bm.after(it)[0].load(), bl.after(it)[0].load()
  nm_v = (col_v > cm_v).where(col_v, cm_v)
  nl_v = (nm_v > ninf).where(cl_v * _fast_exp2((cm_v - nm_v) * LOG2E) + _fast_exp2((col_v - nm_v) * LOG2E), z)
  do_lse = ok & use_temp
  upd = UOp.group(
    bv[0].store(tk.where(col_v, cv)), bi[0].store(tk.where(xi, ci)),
    bm[0].store(do_lse.where(nm_v, cm_v)), bl[0].store(do_lse.where(nl_v, cl_v)),
  ).end(it)

  wv, wi = _wred_argmax(bv.after(upd)[0].load(), bi.after(upd)[0].load())
  wm, wl = _wred_lse(bm.after(upd)[0].load(), bl.after(upd)[0].load())
  fv, fi, fm, fl = _wg_red_argmax_lse(wv, wi, wave, lane, waves, wm, wl)
  assert fm is not None and fl is not None
  w0 = wave.eq(0) & lane.eq(0)
  return UOp.group(
    p_cv[row, c.valid(w0)].store(fv), p_ci[row, c.valid(w0)].store(fi),
    p_cm[row, c.valid(w0)].store(fm), p_cl[row, c.valid(w0)].store(fl),
  ).end(lane, wave, gid).sink(arg=KernelInfo(name="dflash_verify_p1", opts_to_apply=()))

def _verify_p2(n_draft:int, padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, chunks:int, waves:int, l_dt:DType) -> UOp:
  n_rows = n_draft + 1
  p_rv = _p(0, (n_rows, chunks), dtypes.float32)
  p_ri = _p(1, (n_rows, chunks), dtypes.int32)
  p_lg = _p(2, (1, n_rows, padded_vocab), l_dt)
  p_dcol = _p(3, (n_draft, vocab_size), dtypes.float32)
  p_dlse = _p(4, (n_draft,), dtypes.float32)
  p_tlse = _p(5, (n_rows,), dtypes.float32)
  p_temp = _p(6, (1,), dtypes.float32)
  p_seed = _p(7, (2,), dtypes.uint32)
  p_cnt = _p(8, (2,), dtypes.uint32)

  nt = waves * 32
  n_it = (vocab_size + chunks * nt - 1) // (chunks * nt)
  z, inf_i, ln2 = UOp.const(0.0, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32), UOp.const(1.0 / LOG2E, dtypes.float32)

  gid = UOp.range(n_rows * chunks, 0, AxisType.GLOBAL)
  row, c = gid // chunks, gid % chunks
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  tv = p_temp[0].load()
  # Instant exit on greedy path (0 global reads of 200K logits/draft_col!)
  guard = _nat("({{ if (({0}) <= 0.0f) return; 0; }})", dtypes.int32, tv, inline=False)
  inv_t = tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal()
  tlse = p_tlse.after(guard)[row].load()
  is_draft = row < n_draft
  dlse = is_draft.where(p_dlse.after(guard)[row.minimum(n_draft - 1)].load(), z)
  sd = (p_seed.after(guard)[0].load() ^ p_seed.after(guard)[1].load() ^ p_cnt.after(guard)[0].load() ^ p_cnt.after(guard)[1].load()
        ^ (row.cast(dtypes.uint32) * UOp.const(0x85ebca6b, dtypes.uint32)))

  bv, bi = _reg((1,), -math.inf, guard), (bi0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(bi0.after(guard)[0].store(inf_i))
  it = UOp.range(n_it, 2)
  idx = (it * chunks + c) * nt + tid
  ok, idx_s = idx < vocab_size, idx.minimum(vocab_size - 1)
  t_col = _finalize_scalar(p_lg.after(guard)[0, row, idx_s].load().float(), scale, softcap) * inv_t
  tp = _fast_exp2((t_col - tlse) * LOG2E)
  dp = is_draft.where(_fast_exp2((p_dcol.after(guard)[row.minimum(n_draft - 1), idx_s].load() - dlse) * LOG2E), z)
  res = ((tp - dp).maximum(z) + tp * UOp.const(1e-20, dtypes.float32)).maximum(UOp.const(1e-37, dtypes.float32))
  score = res.log2() * ln2 + _gumbel_from_u(_pcg_u24(idx_s, sd))
  cv, ci = bv.after(it)[0].load(), bi.after(it)[0].load()
  xi = idx_s.cast(dtypes.int32)
  tk = ok & ((score > cv) | (score.eq(cv) & (xi < ci)))
  upd = UOp.group(bv[0].store(tk.where(score, cv)), bi[0].store(tk.where(xi, ci))).end(it)

  wv, wi = _wred_argmax(bv.after(upd)[0].load(), bi.after(upd)[0].load())
  fv, fi, _, _ = _wg_red_argmax_lse(wv, wi, wave, lane, waves)
  w0 = wave.eq(0) & lane.eq(0)
  return UOp.group(p_rv.after(guard)[row, c.valid(w0)].store(fv), p_ri.after(guard)[row, c.valid(w0)].store(fi)).end(lane, wave, gid).sink(
    arg=KernelInfo(name="dflash_verify_p2", opts_to_apply=()))

def _verify_final(n_draft:int, padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, chunks:int, l_dt:DType) -> UOp:
  n_rows, waves = n_draft + 1, max(1, chunks // 32)
  p_out = _p(0, (1, n_draft + 2), dtypes.int32)
  p_greedy = _p(1, (n_rows,), dtypes.int32)
  p_rv = _p(2, (n_rows, chunks), dtypes.float32)
  p_ri = _p(3, (n_rows, chunks), dtypes.int32)
  p_lg = _p(4, (1, n_rows, padded_vocab), l_dt)
  p_dcol = _p(5, (n_draft, vocab_size), dtypes.float32)
  p_dlse = _p(6, (n_draft,), dtypes.float32)
  p_tlse = _p(7, (n_rows,), dtypes.float32)
  p_toks = _p(8, (1, n_rows), dtypes.int32)
  p_temp = _p(9, (1,), dtypes.float32)
  p_seed = _p(10, (2,), dtypes.uint32)
  p_cnt = _p(11, (2,), dtypes.uint32)

  blk = UOp.range(1, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid = wave * 32 + lane
  z, ninf, inf_i = UOp.const(0.0, dtypes.float32), UOp.const(-math.inf, dtypes.float32), UOp.const(0x7fffffff, dtypes.int32)
  tv = p_temp[0].load()
  use_temp = tv > z
  inv_t = tv.maximum(UOp.const(1e-12, dtypes.float32)).reciprocal()
  sd_acc = p_seed[0].load() ^ p_seed[1].load() ^ p_cnt[0].load() ^ p_cnt[1].load() ^ UOp.const(0xc2b2ae35, dtypes.uint32)

  samp_lds = UOp.alloc((n_rows,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  lds_v = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  lds_i = UOp.alloc((waves,), dtypes.int32, addrspace=AddrSpace.LOCAL) if waves > 1 else None
  w0 = wave.eq(0) & lane.eq(0)

  r = UOp.range(n_rows, 2)
  wv, wi = _wred_argmax(use_temp.where(p_rv[r, tid].load(), ninf), use_temp.where(p_ri[r, tid].load(), inf_i))
  if lds_v is not None and lds_i is not None:
    b = UOp.group(lds_v.after(r)[wave.valid(lane.eq(0))].store(wv), lds_i.after(r)[wave.valid(lane.eq(0))].store(wi)).barrier()
    ok_w, lw = lane < waves, lane.minimum(waves - 1)
    red_ms = tuple(m for m in (16, 8, 4, 2, 1) if m < waves)
    _, fi = _wred_argmax(ok_w.where(lds_v.after(b)[lw].load(), ninf), ok_w.where(lds_i.after(b)[lw].load(), inf_i), red_ms)
    raw_s = use_temp.where(fi, p_greedy[r].load())
    safe_s = ((raw_s >= 0) & (raw_s < vocab_size)).where(raw_s, UOp.const(0, dtypes.int32))
    s_done = samp_lds.after(b)[r.valid(w0)].store(safe_s).barrier().end(r)
  else:
    raw_s = use_temp.where(wi, p_greedy[r].load())
    safe_s = ((raw_s >= 0) & (raw_s < vocab_size)).where(raw_s, UOp.const(0, dtypes.int32))
    s_done = samp_lds[r.valid(w0)].store(safe_s).barrier().end(r)
  samp_r = samp_lds.after(s_done)

  # Thread 0 computes lossless acceptance prefix & writes out[0, 0..n_draft+1]
  n_acc = (na0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(na0.after(s_done)[0].store(UOp.const(0, dtypes.int32)))
  still = (st0 := UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)).after(st0.after(s_done)[0].store(UOp.const(1, dtypes.int32)))
  k = UOp.range(n_draft, 3)
  dt_raw = p_toks[0, k + 1].load()
  dt_ok = (dt_raw >= 0) & (dt_raw < vocab_size)
  dt_s = dt_raw.cast(dtypes.weakint).maximum(0).minimum(vocab_size - 1)
  sk = samp_r[k].load()
  # Exact lossless acceptance probability check when temp > 0
  t_col_k = _finalize_scalar(p_lg[0, k, dt_s].load().float(), scale, softcap) * inv_t
  tp_k = _fast_exp2((t_col_k - p_tlse[k].load()) * LOG2E)
  dp_k = _fast_exp2((p_dcol[k, dt_s].load() - p_dlse[k].load()) * LOG2E)
  u_k = _pcg_u24(k.cast(dtypes.uint32), sd_acc)
  acc_k = use_temp.where(dt_ok & ((u_k * dp_k) < tp_k), sk.eq(dt_raw))
  cur_s = still.after(k)[0].load().ne(0) & acc_k
  st_k = UOp.group(
    p_out[0, k.valid(w0)].store(acc_k.where(dt_raw, sk)),
    n_acc[0].store(n_acc.after(k)[0].load() + cur_s.cast(dtypes.int32)),
    still[0].store(cur_s.cast(dtypes.int32)),
  ).end(k)
  return UOp.group(
    st_k,
    p_out[0, UOp.const(n_draft, dtypes.weakint).valid(w0)].store(samp_r[n_draft].load()),
    p_out[0, UOp.const(n_draft + 1, dtypes.weakint).valid(w0)].store(n_acc.after(st_k)[0].load()),
  ).end(lane, wave, blk).sink(arg=KernelInfo(name="dflash_verify_final", opts_to_apply=()))

@functools.cache
def dflash_verify(n_draft:int, padded_vocab:int, vocab_size:int, *, scale:float, softcap:float, l_dt:DType) -> UOp:
  n_rows, chunks = n_draft + 1, 128 if vocab_size >= 4096 else 32
  p_out = _p(0, (1, n_draft + 2), dtypes.int32)
  p_lg = _p(1, (1, n_rows, padded_vocab), l_dt)
  p_dcol = _p(2, (n_draft, vocab_size), dtypes.float32)
  p_dlse = _p(3, (n_draft,), dtypes.float32)
  p_toks = _p(4, (1, n_rows), dtypes.int32)
  p_temp = _p(5, (1,), dtypes.float32)
  p_seed = _p(6, (2,), dtypes.uint32)
  p_cnt = _p(7, (2,), dtypes.uint32)

  cv, ci = UOp.alloc((n_rows, chunks), dtypes.float32, slot=0), UOp.alloc((n_rows, chunks), dtypes.int32, slot=1)
  cm, cl = UOp.alloc((n_rows, chunks), dtypes.float32, slot=2), UOp.alloc((n_rows, chunks), dtypes.float32, slot=3)
  greedy, tlse = UOp.alloc((n_rows,), dtypes.int32, slot=4), UOp.alloc((n_rows,), dtypes.float32, slot=5)
  rv, ri = UOp.alloc((n_rows, chunks), dtypes.float32, slot=6), UOp.alloc((n_rows, chunks), dtypes.int32, slot=7)

  kp1 = _verify_p1(n_rows, padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks, waves=8, l_dt=l_dt)
  kc1 = _vocab_comb(n_rows, chunks, vocab_size, "dflash_verify_c1")
  kp2 = _verify_p2(n_draft, padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks, waves=8, l_dt=l_dt)
  kfin = _verify_final(n_draft, padded_vocab, vocab_size, scale=scale, softcap=softcap, chunks=chunks, l_dt=l_dt)

  cp1 = kp1.call(cv, ci, cm, cl, p_lg, p_temp)
  cc1 = kc1.call(greedy, tlse, cv.after(cp1), ci.after(cp1), cm.after(cp1), cl.after(cp1), p_temp)
  cp2 = kp2.call(rv, ri, p_lg, p_dcol, p_dlse, tlse.after(cc1), p_temp, p_seed, p_cnt)
  return UOp.sink(kfin.call(p_out, greedy.after(cc1), rv.after(cp2), ri.after(cp2), p_lg,
                            p_dcol, p_dlse, tlse.after(cc1), p_toks, p_temp, p_seed, p_cnt))

# ******** 8. Zero-LDS Multi-Output Q8_0 sdot4 GEMV (1 shared quant_q8_1, 0 LDS, 0 barriers) ********

@functools.cache
def q8_multi_sdot4(T:int, D_in:int, out_sizes:tuple[int, ...], raw_bytes:tuple[int, ...], *, w_rows:int=4, rpw:int=1) -> UOp:
  assert 2 <= T <= 16 and D_in % 32 == 0 and len(out_sizes) == len(raw_bytes) >= 1
  assert all(o % (w_rows * rpw) == 0 for o in out_sizes)
  n_out, G_cnt = len(out_sizes), D_in // 32
  steps, wg_r = (G_cnt + 31) // 32, w_rows * rpw
  blks_per = tuple(o // wg_r for o in out_sizes)
  tot_blks = sum(blks_per)
  p_outs = tuple(_p(i, (1, T, out_sizes[i]), dtypes.float32) for i in range(n_out))
  p_xq = _p(n_out, (T, G_cnt, 8), dtypes.uint32)
  p_xds = _p(n_out + 1, (T, G_cnt, 3), dtypes.float32)
  p_raws = tuple(_p(n_out + 2 + i, (raw_bytes[i],), dtypes.uint8) for i in range(n_out))

  rb = UOp.range(tot_blks, 0, AxisType.GLOBAL)
  w_row, lane = UOp.range(w_rows, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  z, z32i = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  acc = _reg((rpw, T), 0.0)
  wr, sc_r = UOp.alloc((rpw, 8), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((rpw, 4), dtypes.float32, addrspace=AddrSpace.REG)
  wr_1, sc_1 = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  xqb = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG)
  s0r, s1r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)

  bounds, off_b = [], 0
  for b_n in blks_per:
    bounds.append((off_b, off_b + b_n))
    off_b += b_n

  s = UOp.range(steps, 5)
  grp_raw = lane + s * 32
  valid_g, grp = grp_raw < G_cnt, grp_raw.minimum(G_cnt - 1)
  r_w = UOp.range(rpw, 26)
  fparts = []
  for m, (b0, b1) in enumerate(bounds):
    in_m = (rb >= b0) & (rb < b1)
    r_m = UOp.range(in_m.cast(dtypes.weakint), 10 + m)
    rq = _qraw(p_raws[m].after(r_m), 8)
    row_loc = ((rb - b0).maximum(0).minimum(blks_per[m] - 1) * w_rows + w_row) * rpw + r_w
    base = _gemv_base(8, rq.dtype.itemsize, row_loc, grp, UOp.const(out_sizes[m], dtypes.weakint),
                      UOp.const(D_in, dtypes.weakint), UOp.const(0, dtypes.weakint), None)
    fd = _sdot4_group_dot(rq, base, grp % 8, 8, None, wr_1, sc_1, stream_w=True, lane=lane, deps=(s, r_w, r_m))
    fparts.append(fd.end(r_m))
  w1d = UOp.group(*fparts) if len(fparts) > 1 else fparts[0]
  jc, cc = UOp.range(8, 24), UOp.range(4, 25)
  wd = UOp.group(wr.after(s, r_w)[r_w, jc].store(wr_1.after(w1d)[jc].load()).end(jc),
                 sc_r.after(s, r_w)[r_w, cc].store(sc_1.after(w1d)[cc].load()).end(cc)).end(r_w)
  wr_r, sc_v = wr.after(wd), sc_r.after(wd)

  ti = UOp.range(T, 40)
  v0, v1 = _amd_load(p_xq[ti, grp, 0], 4), _amd_load(p_xq[ti, grp, 4], 4)
  xqr = xqb.after(xqb.after(s, wd, ti).store(v0.cat(v1)))
  xd = p_xds[ti, grp, 0].load()
  rd = UOp.range(rpw, 41)
  s0i = s0r.after(s0r.after(s, wd, ti, rd)[0].store(z32i))
  s1i = s1r.after(s1r.after(s, wd, ti, rd)[0].store(z32i))
  jd = UOp.range(4, 42)
  du = UOp.group(s0r[0].store(_sudot4(wr_r[rd, jd].load(), xqr[jd].load(), s0i.after(jd)[0].load())),
                 s1r[0].store(_sudot4(wr_r[rd, jd + 4].load(), xqr[jd + 4].load(), s1i.after(jd)[0].load()))).end(jd)
  delta = (s0r.after(du)[0].load().float() * sc_v[rd, 0].load() + s1r.after(du)[0].load().float() * sc_v[rd, 1].load()) * xd
  upd = acc[rd, ti].store(acc.after(s)[rd, ti].load() + valid_g.where(delta, z)).end(rd, ti, s)
  af = acc.after(upd)

  ro, to = UOp.range(rpw, 60), UOp.range(T, 61)
  red_v = _wred_sum(af[ro, to].load())
  sts = []
  for m, (b0, b1) in enumerate(bounds):
    in_m = (rb >= b0) & (rb < b1)
    row_loc = ((rb - b0).maximum(0).minimum(blks_per[m] - 1) * w_rows + w_row) * rpw + ro
    sts.append(p_outs[m][0, to, row_loc.valid(lane.eq(0) & in_m)].store(red_v))
  return (UOp.group(*sts) if len(sts) > 1 else sts[0]).end(to, ro, lane, w_row, rb).sink(
    arg=KernelInfo(name=f"q8_multi_sdot4_{n_out}", opts_to_apply=()))

# ******** 9. Fused 1-Pass RMSNorm (+ optional inline Q8_1 quant) + Q ClipScale + Rel ClipProj ********

@functools.cache
def rmsnorm_f32(rows:int, D:int, eps:float, *, x_dt:DType, w_dt:DType, emit_q8:bool=False) -> UOp:
  assert D % 32 == 0 and rows >= 1, f"invalid rmsnorm_f32 rows={rows} D={D}"
  G_cnt = D // 32
  waves = min(8, max(1, (G_cnt + 3) // 4))
  g_per_step = waves * 4
  g_steps = (G_cnt + g_per_step - 1) // g_per_step
  p_out = _p(0, (rows, D), dtypes.float32)
  if emit_q8:
    p_xq, p_xds = _p(1, (rows, G_cnt, 8), dtypes.uint32), _p(2, (rows, G_cnt, 3), dtypes.float32)
    p_x, p_w = _p(3, (rows, D), x_dt), _p(4, (D,), w_dt)
  else:
    p_x, p_w = _p(1, (rows, D), x_dt), _p(2, (D,), w_dt)

  r = UOp.range(rows, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  gw, sub, z = lane // 8, lane % 8, UOp.const(0.0, dtypes.float32)

  buf = UOp.alloc((g_steps, 4), dtypes.float32, addrspace=AddrSpace.REG)
  ss_r = _reg((1,), 0.0)
  i1 = UOp.range(g_steps, 2)
  g1 = i1 * g_per_step + wave * 4 + gw
  ok1, g1_s = g1 < G_cnt, g1.minimum(G_cnt - 1)
  xv = _amd_load(p_x[r, g1_s * 32 + sub * 4], 4)
  f0, f1, f2, f3 = (ok1.where(xv[k].float(), z) for k in range(4))
  p1 = UOp.group(
    buf[i1, 0].store(f0), buf[i1, 1].store(f1), buf[i1, 2].store(f2), buf[i1, 3].store(f3),
    ss_r[0].store(ss_r.after(i1)[0].load() + (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3)),
  ).end(i1)
  ws = _wred_sum(ss_r.after(p1)[0].load())
  if waves > 1:
    lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    b = lds[wave.valid(lane.eq(0))].store(ws).barrier()
    wi = UOp.range(waves, 3)
    tot = lds.after(b)[wi].load().reduce(wi, arg=(Ops.ADD, 0))
  else:
    tot = ws
  inv = (tot * UOp.const(1.0 / D, dtypes.float32) + UOp.const(eps, dtypes.float32)).rsqrt()
  buf_r = buf.after(p1)
  i2 = UOp.range(g_steps, 4)
  g2 = i2 * g_per_step + wave * 4 + gw
  ok2, g2_s = g2 < G_cnt, g2.minimum(G_cnt - 1)
  d_base = g2_s * 32 + sub * 4
  wv = _amd_load(p_w[d_base], 4)
  y0, y1, y2, y3 = (ok2.where(buf_r[i2, k].load() * inv * wv[k].float(), z) for k in range(4))
  sts = [p_out[r, (d_base + k).valid(ok2)].store(yk) for k, yk in enumerate((y0, y1, y2, y3))]
  if emit_q8:
    am = y0.abs().maximum(y1.abs()).maximum(y2.abs().maximum(y3.abs()))
    sm = (y0 + y1) + (y2 + y3)
    for msk in (2, 1):
      am = _pin_f32(am.maximum(_lane_xor(am, msk, inline=False, dpp=True)))
      sm = _pin_f32(sm + _lane_xor(sm, msk, inline=False, dpp=True))
    sm_other = _pin_f32(_lane_xor(sm, 4, inline=False, dpp=True))
    am = _pin_f32(am.maximum(_lane_xor(am, 4, inline=False, dpp=True)))
    d_q = am * UOp.const(1.0 / 127.0, dtypes.float32)
    inv_q = (am > UOp.const(1e-30, dtypes.float32)).where(UOp.const(127.0, dtypes.float32) * am.reciprocal(), z)
    sts.extend([
      p_xq[r, g2_s.valid(ok2), sub].store(_pack4_s8(y0, y1, y2, y3, inv_q)),
      p_xds[r, g2_s.valid(ok2 & sub.eq(0)), 0].store(d_q),
      p_xds[r, g2_s.valid(ok2 & sub.eq(0)), 1].store(sm),
      p_xds[r, g2_s.valid(ok2 & sub.eq(0)), 2].store(sm_other),
    ])
  st = UOp.group(*sts).end(i2)
  return st.end(lane, wave, r).sink(arg=KernelInfo(name="rmsnorm_q8_1" if emit_q8 else "rmsnorm_f32", opts_to_apply=()))

@functools.cache
def q_clip_scale(T:int, H:int, D_h:int, qk_clip:float, is_swa:bool, log_alpha:float, log_floor:int, *,
                 q_dt:DType, w_dt:DType, out_dt:DType=dtypes.half) -> UOp:
  assert D_h % 32 == 0 and D_h <= 256 and 1 <= T <= 16
  waves = D_h // 32
  p_out = _p(0, (1, H, T, D_h), out_dt)
  p_q = _p(1, (1, T, H * D_h), q_dt)
  p_w = _p(2, (H, D_h), w_dt)
  sp = _unbind(_sv(3, "start_pos"))

  gid = UOp.range(T * H, 0, AxisType.GLOBAL)
  t, h = gid // H, gid % H
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  d = wave * 32 + lane
  v = p_q[0, t, h * D_h + d].load().float() * p_w[h, d].load().float()
  ws = _wred_sum(v * v)
  if waves > 1:
    lds = UOp.alloc((waves,), dtypes.float32, addrspace=AddrSpace.LOCAL)
    b = lds[wave.valid(lane.eq(0))].store(ws).barrier()
    wi = UOp.range(waves, 2)
    ss = lds.after(b)[wi].load().reduce(wi, arg=(Ops.ADD, 0))
  else:
    ss = ws
  scale = UOp.const(qk_clip, dtypes.float32) * ss.sqrt().maximum(UOp.const(qk_clip, dtypes.float32)).reciprocal()
  if not is_swa:
    pos_f = (sp.maximum(0) + t + 1).cast(dtypes.float32)
    ratio = (pos_f * UOp.const(1.0 / log_floor, dtypes.float32)).maximum(UOp.const(1.0, dtypes.float32))
    lsc = UOp.const(1.0, dtypes.float32) + UOp.const(log_alpha / LOG2E, dtypes.float32) * ratio.log2()
    scale = scale * lsc
  return p_out[0, h, t, d].store((v * scale).cast(out_dt)).end(lane, wave, gid).sink(arg=KernelInfo(name="q_clip_scale", opts_to_apply=()))

@functools.cache
def rel_clip_proj(T:int, H:int, rel_len:int, rel_ext:int, rel_clip:float, is_swa:bool, log_alpha:float, log_floor:int, *,
                  rq_dt:DType, wc_dt:DType, wb_dt:DType) -> UOp:
  assert 1 <= rel_len <= 32 and 1 <= T <= 16 and rel_ext >= 1
  waves, threads = 4, 128
  e_steps = (rel_ext + threads - 1) // threads
  p_out = _p(0, (1, H, T, rel_ext), dtypes.float32)
  p_rq = _p(1, (1, T, H * rel_len), rq_dt)
  p_wc = _p(2, (H, rel_len), wc_dt)
  p_wb = _p(3, (rel_ext, rel_len), wb_dt)
  sp = _unbind(_sv(4, "start_pos"))

  gid = UOp.range(T * H, 0, AxisType.GLOBAL)
  t, h = gid // H, gid % H
  wave, lane = UOp.range(waves, 1, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
  tid, z = wave * 32 + lane, UOp.const(0.0, dtypes.float32)

  rq_lds = UOp.alloc((rel_len,), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ok_l = wave.eq(0) & (lane < rel_len)
  l_s = lane.minimum(rel_len - 1)
  v = ok_l.where(p_rq[0, t, h * rel_len + l_s].load().float() * p_wc[h, l_s].load().float(), z)
  ss = _wred_sum(v * v)
  scale = UOp.const(rel_clip, dtypes.float32) * ss.sqrt().maximum(UOp.const(rel_clip, dtypes.float32)).reciprocal()
  if not is_swa:
    pos_f = (sp.maximum(0) + t + 1).cast(dtypes.float32)
    ratio = (pos_f * UOp.const(1.0 / log_floor, dtypes.float32)).maximum(UOp.const(1.0, dtypes.float32))
    scale = scale * (UOp.const(1.0, dtypes.float32) + UOp.const(log_alpha / LOG2E, dtypes.float32) * ratio.log2())
  b_rq = rq_lds[l_s.valid(ok_l)].store(v * scale).barrier()
  rq_r = rq_lds.after(b_rq)

  ei = UOp.range(e_steps, 2)
  e = tid + ei * threads
  ok_e, e_s = e < rel_ext, e.minimum(rel_ext - 1)
  acc = _reg((1,), 0.0, b_rq, ei)
  j = UOp.range(rel_len, 3)
  d_done = acc[0].store(acc.after(j)[0].load() + rq_r[j].load() * p_wb[e_s, j].load().float()).end(j)
  st = p_out[0, h, t, e_s.valid(ok_e)].store(acc.after(d_done)[0].load()).end(ei)
  return st.end(lane, wave, gid).sink(arg=KernelInfo(name="rel_clip_proj", opts_to_apply=()))
