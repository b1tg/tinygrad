from __future__ import annotations
import math
from typing import Callable
from tinygrad import Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops, ssimplify
from slopkernels.models.glm53 import kernels as GK
from slopkernels.models.helpers import embed, prefill_sizes, sample
from slopkernels.specs.glm53 import Glm53Config, layernorm
from slopkernels.specs.ops import apply_rope, linear, rmsnorm, rope_freqs

# ***** Pure-Tensor Fallback & Model Setup Helpers *****

def _gumbel(x:Tensor) -> Tensor: return x - Tensor.rand_like(x).maximum(1e-12).log().neg().log()
def _argmax(x:Tensor) -> Tensor: return ret if (ret := ops.argmax(x)) is not None else x.argmax(-1)
def _mstack(uops:list[UOp]) -> Tensor: return Tensor(uops[0].mstack(*uops[1:]))
def _c(t:Tensor) -> Tensor: return t if t.uop.op in (Ops.MSTACK, Ops.AFTER, Ops.BUFFER) else t.contiguous()
def _w3(t:Tensor) -> Tensor: return t.reshape(1, int(t.shape[0]), int(t.shape[1]))

def _verify_draft(logits:Tensor, draft_probs:Tensor, tokens:Tensor, temperature:Tensor) -> Tensor:
  target_probs, draft_tokens, greedy = (logits := logits.contiguous()).softmax(-1), tokens[:, 1:], temperature.eq(0)
  target_p, draft_p = (probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1) for probs in (target_probs[:, :-1], draft_probs))
  residual = ((target_probs - draft_probs.pad((None, (0, 1), None))).relu() + target_probs * 1e-20).log()
  sampled = _argmax(greedy.where(logits, _gumbel(residual)))
  accepted = greedy.where(sampled[:, :-1] == draft_tokens, Tensor.rand_like(target_p) * draft_p < target_p)
  return accepted.where(draft_tokens, sampled[:, :-1]).cat(sampled[:, -1:], accepted.logical_not().cumsum(-1).eq(0).sum(-1, keepdim=True), dim=1)

def _fp8_matmul(x:Tensor, w:Tensor, scale:Tensor, block_size:tuple[int, int]) -> Tensor:
  block_n, block_k = block_size
  n, k = int(w.shape[-2]), int(w.shape[-1])
  x_blocks = x.float().pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... t g k -> ... g t k")
  w_blocks = w.pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... n g k -> ... g k n")
  limit = 224.0 if w.dtype == dtypes.fp8e4m3fnuz else 448.0
  x_scale = x_blocks.abs().max(-1, keepdim=True).clamp(min_=1e-10) / limit
  partials = ((x_blocks / x_scale).clamp(-limit, limit).cast(w.dtype).contiguous().float() @ w_blocks.float()).contiguous()
  return (partials * x_scale * scale.transpose(-1, -2).repeat_interleave(block_n, -1)[..., None, :n]).sum(-3).cast(x.dtype)

def _topk_idx(x:Tensor, k:int) -> Tensor:
  if (idx := ops.topk_indices(x, k)) is not None: return idx
  idx = x.topk(k)[1]
  return idx.shard(x.device, None) if isinstance(x.device, tuple) and idx.device != x.device else idx

def _make_causal(start_pos:int|UOp, T:int|UOp, S:int|UOp, dev:str|tuple[str, ...]|None,
                 use_cdna_mla:bool) -> tuple[Tensor|None, Tensor|None, Tensor|None]:
  if use_cdna_mla: return None, None, None
  q_pos = (Tensor(start_pos) + Tensor.arange(T)).to(dev).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(S).to(dev).reshape(1, 1, 1, S)
  return q_pos, k_pos, (k_pos <= q_pos).where(0.0, -math.inf)

def _split_kv_b(weights:dict[str, Tensor], c:Glm53Config, n_total:int, step:int) -> tuple[
    list[tuple[Tensor, Tensor|None]], list[tuple[Tensor, Tensor|None]], list[Tensor]]:
  """Split attn_k_b into per-head k_b (H, kv_lora, nope) and v_b (H, v_head, kv_lora) + aligned block scales."""
  k_bs: list[tuple[Tensor, Tensor|None]] = []
  v_bs: list[tuple[Tensor, Tensor|None]] = []
  realize_list: list[Tensor] = []
  for i in range(n_total):
    p = f"blk.{i}."
    w = weights[p + "attn_k_b.weight"]
    kv_w = w.reshape(c.n_heads, c.qk_nope_head_dim + c.v_head_dim, c.kv_lora_rank)
    kb, vb = kv_w[:, :c.qk_nope_head_dim].transpose(1, 2).contiguous(), kv_w[:, c.qk_nope_head_dim:].contiguous()
    if (s := weights.get(p + "attn_k_b.weight_scale_inv")) is not None:
      sc = s.repeat_interleave(c.block_size[0] // step, -2)[:int(w.shape[0]) // step].reshape(c.n_heads, -1, int(s.shape[-1]))
      kbs, vbs = sc[:, :c.qk_nope_head_dim // step].transpose(-1, -2).contiguous(), sc[:, c.qk_nope_head_dim // step:].contiguous()
      realize_list.extend((kb, vb, kbs, vbs))
      k_bs.append((kb, kbs))
      v_bs.append((vb, vbs))
    else:
      realize_list.extend((kb, vb))
      k_bs.append((kb, None))
      v_bs.append((vb, None))
  return k_bs, v_bs, realize_list

def _init_xgmi_ring(dev:tuple[str, ...], c:Glm53Config, n_draft:int, max_tv:int) -> tuple[list[list[Tensor]], list[Tensor]]:
  """Pre-trigger KFD full-mesh P2P mapping and allocate non-colliding ring buffers + device VA pointer tables."""
  ndev = len(dev)
  Tensor.ones(ndev, dtype=dtypes.float32, device=dev[0]).shard(dev, 0).sum(0).realize()
  ar_counts = (2 * c.n_blk, 2 * c.n_blk + 1, 2 * n_draft + 2 * c.n_blk,
               3 * n_draft + 2 * c.n_blk, 3 * n_draft + 2 * c.n_blk + 1, 4 * n_draft + 2 * c.n_blk + 1)
  n_slots = next(s for s in range(16, 64) if all(m % s != 1 for m in ar_counts))
  comm_bufs = [[Tensor.zeros((1, max_tv, c.dim), dtype=dtypes.bfloat16, device=dev[r]) for r in range(ndev)] for _ in range(n_slots)]
  comm_flgs = [[Tensor.zeros((max_tv,), dtype=dtypes.uint32, device=dev[r]) for r in range(ndev)] for _ in range(n_slots)]
  Tensor.realize(*(t for sl in comm_bufs for t in sl), *(t for sl in comm_flgs for t in sl))
  xgmi_ptrs: list[list[Tensor]] = []
  for sl in range(n_slots):
    for r in range(ndev):
      for pr in range(ndev):
        if pr != r:
          Device[dev[pr]].allocator._map(comm_bufs[sl][r].uop.buffer)
          Device[dev[pr]].allocator._map(comm_flgs[sl][r].uop.buffer)
    b_vas = [int(getattr(comm_bufs[sl][pr].uop.buffer, "_buf")) for pr in range(ndev)]
    f_vas = [int(getattr(comm_flgs[sl][pr].uop.buffer, "_buf")) for pr in range(ndev)]
    xgmi_ptrs.append([Tensor.cat(*(Tensor.full((1,), v, dtype=dtypes.uint64, device=dev[r])
                                   for v in (b_vas[r], f_vas[r], *b_vas, *f_vas))).contiguous() for r in range(ndev)])
  keep = [t for grp in (comm_bufs, comm_flgs, xgmi_ptrs) for sl in grp for t in sl]
  return xgmi_ptrs, keep

# ***** Main Builder *****

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None, n_draft:int=4) -> LLMRunner:
  assert 0 <= n_draft <= 7, f"unsupported n_draft={n_draft}"
  c, dev = Glm53Config.from_kv(kv, max_context), weights["token_embd.weight"].device
  tgt = ops.amd_target(dev)
  is_cdna = tgt is not None and tgt[0] == 9
  ndev, sharded = (len(dev), True) if isinstance(dev, tuple) else (1, False)
  dev0 = dev[0] if isinstance(dev, tuple) else dev
  has_mtp = (n_draft > 0 and c.max_context > n_draft + 2 and f"blk.{c.n_blk}.eh_proj.weight" in weights
             and f"blk.{c.n_blk}.shared_head.norm.weight" in weights)
  n_total = c.n_blk + (1 if has_mtp else 0)
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < n_total}
  n_draft = n_draft if has_mtp else 0
  max_tv = n_draft + 1

  default_cs: tuple[int, ...] = ((64, 256, 1024, 2048) if (is_cdna and c.max_context >= 2048) else
                                 (64, 256, 1024) if (is_cdna and c.max_context >= 1024) else
                                 (64, 256) if c.max_context >= 512 else (32,) if c.max_context >= 32 else ())
  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes if chunk_sizes is not None else default_cs)
  use_idx = c.max_context > c.indexer_top_k
  step = math.gcd(c.block_size[0], c.qk_nope_head_dim, c.v_head_dim)
  kv_b_bs = (step, c.block_size[1])
  h_loc, attn_scale = c.n_heads // ndev, c.head_dim ** -0.5

  # CDNA3 hardware acceleration capability flags
  emb_w = weights["token_embd.weight"]
  v_loc = int(emb_w.uop.max_shard_shape[0])
  use_cdna_mla = (is_cdna and c.kv_lora_rank % 64 == 0 and c.qk_rope_head_dim % 2 == 0 and c.qk_rope_head_dim <= 128
                  and (c.kv_lora_rank + c.qk_rope_head_dim) % 64 == 0)
  use_cdna_idx = (use_cdna_mla and c.indexer_head_dim == 128 and c.indexer_n_heads % 16 == 0
                  and c.indexer_rope_interleave and max_phys % 64 == 0)
  use_cdna_emb = is_cdna and isinstance(dev, tuple) and emb_w.uop.axis == 0 and c.dim % 256 == 0 and int(emb_w.shape[0]) == v_loc * ndev
  use_hw_bf16_dec = is_cdna and c.block_size == (128, 128) and c.dim % 1024 == 0 and emb_w.dtype == dtypes.bfloat16
  use_xgmi_lf = (use_hw_bf16_dec and sharded and isinstance(dev, tuple) and 2 <= ndev <= 64
                 and getattr(Device[dev[0]], "iface", None).__class__.__name__ == "KFDIface")
  use_norm_q = is_cdna and c.block_size[1] in (64, 128) and c.dim % max(256, c.block_size[1] * 16) == 0
  use_qa_norm_q = is_cdna and c.block_size[1] in (64, 128) and c.q_lora_rank % max(256, c.block_size[1] * 16) == 0
  idx_dec_G = next((g for g in range(min(80, max_phys // 256), 1, -1) if max_phys % (g * 256) == 0 and g * 256 >= c.indexer_top_k), 0)

  # Pre-allocate KV/indexer caches, RoPE table, MTP state, and XGMI ring buffers
  k_bs, v_bs, split_realize = _split_kv_b(weights, c, n_total, step)
  ck_dt = dtypes.bfloat16 if use_cdna_mla else dtypes.float32
  kg_dt = dtypes.bfloat16 if use_cdna_idx else dtypes.half
  cache_k = [Tensor.zeros(1, 1, max_phys, c.kv_lora_rank + c.qk_rope_head_dim, dtype=ck_dt, device=dev) for _ in range(n_total)]
  cache_kg = {i: Tensor.zeros(1, max_phys, c.indexer_head_dim, dtype=kg_dt, device=dev)
              for i in range(n_total) if use_idx and (i == c.n_blk or c.indexer_types[i] == "full")}
  frq_len = max(flen, max_phys)
  frq_t = rope_freqs(c.qk_rope_head_dim, frq_len, c.rope_theta, device=dev)

  v_off_parts = ([Tensor.full((1,), r * v_loc, dtype=dtypes.int32, device=dev[r]) for r in range(ndev)]
                 if (use_cdna_emb and isinstance(dev, tuple)) else [])
  v_off_t = _mstack([t.uop for t in v_off_parts]) if v_off_parts else None
  mtp_h = Tensor.zeros(1, 1, c.dim, dtype=emb_w.dtype, device=dev) if has_mtp else None
  rng_ctr = Tensor.zeros(1, dtype=dtypes.uint32, device=dev0) if (has_mtp and is_cdna) else None
  eh_k_loc = int(weights[f"blk.{c.n_blk}.eh_proj.weight"].uop.max_shard_shape[1]) if has_mtp else 0
  eh_off_parts = ([Tensor.full((1,), r * eh_k_loc, dtype=dtypes.int32, device=dev[r]) for r in range(ndev)]
                  if (has_mtp and sharded and isinstance(dev, tuple) and weights[f"blk.{c.n_blk}.eh_proj.weight"].uop.axis == 1) else [])
  eh_off_t = _mstack([t.uop for t in eh_off_parts]) if eh_off_parts else None
  caches = [*cache_k, *cache_kg.values(), *v_off_parts, *([mtp_h] if mtp_h is not None else []),
            *([rng_ctr] if rng_ctr is not None else []), *eh_off_parts]
  xgmi_ptrs, xgmi_keep = _init_xgmi_ring(dev, c, n_draft, max_tv) if (use_xgmi_lf and isinstance(dev, tuple)) else ([], [])
  caches.extend(xgmi_keep)
  Tensor.realize(*caches, frq_t, *split_realize)

  # ***** Core Execution Primitives *****

  def _alloc(shape:tuple[int, ...], dt:DType=dtypes.bfloat16, ax:int|None=None) -> UOp:
    return UOp.alloc(shape, dt, device=dev, axis=ax if sharded else None)

  def _allreduce(partial:Tensor, T_pad:int) -> Tensor:
    total_n = T_pad * c.dim
    if (is_cdna and sharded and isinstance(dev, tuple) and partial.uop.axis == 0 and partial.dtype == dtypes.bfloat16
        and T_pad > 1 and total_n % (ndev * 1024) == 0):
      slice_n = total_n // ndev
      ps = [Tensor(partial.shrink(((r, r + 1), (0, T_pad), (0, c.dim))).uop.mselect(r)).reshape(total_n) for r in range(ndev)]
      sls = [ops.run_uop(GK.cdna_p2p_rs(ndev, total_n, r), (UOp.alloc((slice_n,), dtypes.bfloat16, device=dev[r]),), *ps)[0] for r in range(ndev)]
      k_ag = GK.cdna_p2p_ag(ndev, total_n)
      outs = [ops.run_uop(k_ag, (UOp.alloc((total_n,), dtypes.bfloat16, device=dev[r]),), *sls)[0].uop for r in range(ndev)]
      return _mstack(outs).reshape(1, T_pad, c.dim)
    return partial.sum(0).reshape(1, T_pad, c.dim)

  def _can_fp8_cdna(w:Tensor, s:Tensor|None, bn:int, bk:int, T_pad:int, is_dec:bool=False) -> bool:
    if not (is_cdna and s is not None and w.dtype == dtypes.fp8e4m3fnuz and bn in (64, 128) and bk in (64, 128)): return False
    n_loc, k_loc = int(w.uop.max_shard_shape[-2]), int(w.uop.max_shard_shape[-1])
    return k_loc % bk == 0 and n_loc % (16 if (T_pad == 1 or is_dec) else 64) == 0 and (T_pad == 1 or is_dec or T_pad % 32 == 0)

  def _quant_x(x:Tensor, bk:int, T:int|UOp) -> tuple[Tensor, Tensor]:
    T_pad, (B_loc, K_loc), ax = int(x.max_shape[1]), (int(x.uop.max_shard_shape[0]), int(x.uop.max_shard_shape[2])), x.uop.axis
    k_q = GK.cdna_quant_fp8(B_loc, T_pad, K_loc, bk, x.dtype)
    q, s = ops.run_uop(k_q, (_alloc((B_loc, T_pad, K_loc), dtypes.fp8e4m3fnuz, ax),
                             _alloc((B_loc, T_pad, K_loc // bk), dtypes.float32, ax)), _c(x), *((T,) if T_pad > 1 else ()))
    return q, s

  def _fp8_lin_q(w:Tensor, s:Tensor, xq:Tensor, xs:Tensor, bn:int, bk:int, T:int|UOp, out_dt:DType,
                 *, reduce_row:bool=True, add:Tensor|None=None) -> Tensor:
    T_pad, w_ax = int(xq.max_shape[1]), w.uop.axis
    n_loc, k_loc = int(w.uop.max_shard_shape[-2]), int(w.uop.max_shard_shape[-1])
    out_ax = 2 if w_ax == 0 else (0 if (w_ax == 1 and sharded) else None)
    (o,) = ops.run_uop(GK.cdna_fp8_gemm_mfma(1, T_pad, n_loc, k_loc, bn, bk, out_dt), (_alloc((1, T_pad, n_loc), out_dt, out_ax),),
                       xq, xs, _w3(w), _w3(s), T)
    if add is not None: o = o + add
    return _allreduce(o, T_pad) if (w_ax == 1 and sharded and reduce_row) else o

  def _fp8_batched(w:Tensor, s:Tensor, x:Tensor, bn:int, bk:int, T:int|UOp, out_dt:DType) -> Tensor:
    T_pad = int(x.max_shape[2])
    xq, xs = _quant_x(x.reshape(c.n_heads, T_pad, int(x.shape[3])), bk, T)
    n_loc, k_loc = int(w.uop.max_shard_shape[1]), int(w.uop.max_shard_shape[2])
    (o,) = ops.run_uop(GK.cdna_fp8_gemm_mfma(h_loc, T_pad, n_loc, k_loc, bn, bk, out_dt), (_alloc((h_loc, T_pad, n_loc), out_dt, 0),),
                       xq, xs, w, s, T)
    return o.reshape(1, c.n_heads, T_pad, n_loc)

  def _lin(k:str, x:Tensor, T:int|UOp, *, qx:tuple[Tensor, Tensor]|None=None, reduce_row:bool=True,
           out_dt:DType|None=None, add:Tensor|None=None, is_dec:bool=False) -> Tensor:
    w, s, dt, T_pad = weights[k], weights.get(k + "_scale_inv"), out_dt or x.dtype, int(x.max_shape[1])
    dec_path, w_ax = is_dec or T_pad == 1, w.uop.axis
    shard_ok = w_ax in (None, 0) or (w_ax == 1 and x.uop.axis == 2)
    n_loc, k_loc = int(w.uop.max_shard_shape[0]), int(w.uop.max_shard_shape[1])
    out_ax = 2 if w_ax == 0 else (0 if (w_ax == 1 and sharded) else None)
    if _can_fp8_cdna(w, s, c.block_size[0], c.block_size[1], T_pad, is_dec=dec_path):
      assert s is not None
      if dec_path and T_pad <= 8:
        if x.dtype == dtypes.bfloat16 and c.block_size[1] == 128 and shard_ok and n_loc % 4 == 0 and k_loc % 512 == 0:
          k_hw = GK.cdna_fp8_hw_gemv_dec(n_loc, k_loc, c.block_size[0], c.block_size[1], dt, int(add is not None),
                                         add.dtype if add is not None else None, T_v=T_pad)
          (o,) = ops.run_uop(k_hw, (_alloc((1, T_pad, n_loc), dt, out_ax),), _c(x), _w3(w), _w3(s), *((add,) if add is not None else ()))
          return _allreduce(o, T_pad) if (w_ax == 1 and sharded and reduce_row) else o
      elif not dec_path:
        xq, xs = qx if qx is not None else _quant_x(x, c.block_size[1], T)
        return _fp8_lin_q(w, s, xq, xs, c.block_size[0], c.block_size[1], T, dt, reduce_row=reduce_row, add=add)
    if (is_cdna and s is None and w.dtype == dtypes.bfloat16 and x.dtype == dtypes.bfloat16 and dec_path and T_pad <= 8
        and shard_ok and k_loc % 512 == 0 and (n_loc % 4 == 0 or (n_loc < 256 and k_loc % 2048 == 0))):
      (o,) = ops.run_uop(GK.cdna_bf16_hw_gemv_dec(n_loc, k_loc, dt, T_v=T_pad), (_alloc((1, T_pad, n_loc), dt, out_ax),), _c(x), w)
      if add is not None: o = o + add
      return _allreduce(o, T_pad) if (w_ax == 1 and sharded and reduce_row) else o
    o = _fp8_matmul(x, w, s, c.block_size) if s is not None else linear(x, w)
    if o.dtype != dt: o = o.cast(dt)
    return o + add if add is not None else o

  def _dual_silu_dec(kg:str, ku:str, h:Tensor, qx:tuple[Tensor, Tensor]|None, T:int|UOp, is_dec:bool=False) -> Tensor:
    wg, sg, wu, su = weights[kg], weights.get(kg + "_scale_inv"), weights[ku], weights.get(ku + "_scale_inv")
    T_pad = int(h.max_shape[1])
    if ((T_pad == 1 or is_dec) and T_pad <= 8 and qx is None and h.dtype == dtypes.bfloat16 and c.block_size[1] == 128
        and _can_fp8_cdna(wg, sg, c.block_size[0], c.block_size[1], T_pad, is_dec=True)
        and _can_fp8_cdna(wu, su, c.block_size[0], c.block_size[1], T_pad, is_dec=True) and wg.uop.axis == wu.uop.axis):
      assert sg is not None and su is not None
      n_loc, k_loc = int(wg.uop.max_shard_shape[0]), int(wg.uop.max_shard_shape[1])
      if n_loc % 4 == 0 and k_loc % 1024 == 0:
        out_ax = 2 if wg.uop.axis == 0 else None
        k_du = GK.cdna_fp8_hw_dual_silu_dec(n_loc, k_loc, c.block_size[0], c.block_size[1], h.dtype, T_v=T_pad)
        (o,) = ops.run_uop(k_du, (_alloc((1, T_pad, n_loc), h.dtype, out_ax),), _c(h), _w3(wg), _w3(sg), _w3(wu), _w3(su))
        return o
    return (_lin(kg, h, T, qx=qx, is_dec=is_dec).silu() * _lin(ku, h, T, qx=qx, is_dec=is_dec)).contiguous()

  def _moe_fallback(k:str, sel:Tensor, x:Tensor) -> Tensor:
    w = weights[k]
    if (s := weights.get(k + "_scale_inv")) is not None: return _fp8_matmul(x.unsqueeze(-2), w[sel], s[sel], c.block_size).squeeze(-2)
    return (x.unsqueeze(-2) @ w[sel].transpose(-1, -2)).contiguous().squeeze(-2)

  def _norm_and_q(x:Tensor, wn:Tensor, D:int, T_pad:int, T:int|UOp, *, need_h:bool=True,
                  res:Tensor|None=None, ar_slot:list[int]|None=None, is_dec:bool=False) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]|None]:
    dec_path = is_dec or T_pad == 1
    if dec_path and T_pad <= 8 and D == c.dim and use_xgmi_lf and isinstance(dev, tuple) and ar_slot is not None:
      part_t = res if (res is not None and res.uop.axis == 0) else (x if (res is None and x.uop.axis == 0) else None)
      if part_t is not None and part_t.dtype == dtypes.bfloat16:
        has_r, sl = int(res is not None), ar_slot[0] % len(xgmi_ptrs)
        ar_slot[0] += 1
        k_xar = GK.cdna_xgmi_va_ar_rmsnorm_dec(ndev, D, c.norm_eps, wn.dtype, has_r, T_v=T_pad)
        xs_u, hs_u = [], []
        for r in range(ndev):
          ps_r = Tensor(part_t.shrink(((r, r + 1), (0, T_pad), (0, D))).uop.mselect(r))
          oh_r, ox_r = ops.run_uop(
            k_xar, (UOp.alloc((1, T_pad, D), dtypes.bfloat16, device=dev[r]), UOp.alloc((1, T_pad, D), dtypes.bfloat16, device=dev[r])),
            ps_r, *([Tensor(x.uop.mselect(r))] if has_r else []), Tensor(wn.uop.mselect(r)), xgmi_ptrs[sl][r])
          hs_u.append(oh_r.uop)
          xs_u.append(ox_r.uop)
        return _mstack(xs_u), _mstack(hs_u), None
    if dec_path and T_pad <= 8 and D == c.dim and use_hw_bf16_dec and x.dtype == dtypes.bfloat16 and (res is None or res.dtype == dtypes.bfloat16):
      hr = int(res is not None)
      outs_u = [_alloc((1, T_pad, D), dtypes.bfloat16), *([_alloc((1, T_pad, D), dtypes.bfloat16)] if hr else [])]
      res_t = ops.run_uop(GK.cdna_rmsnorm_bf16_dec(D, c.norm_eps, wn.dtype, hr, T_v=T_pad), tuple(outs_u),
                          _c(x), *([_c(res)] if res is not None else []), wn)
      return (res_t[1] if hr else x), res_t[0], None
    if not dec_path and ((D == c.dim and use_norm_q) or (D == c.q_lora_rank and use_qa_norm_q)):
      bk, hr, eh = c.block_size[1], int(res is not None), int(need_h)
      k_rn = GK.cdna_rmsnorm_quant_fp8(D, T_pad, bk, c.norm_eps, x.dtype, wn.dtype, hr, res.dtype if res is not None else None, eh)
      outs_u = [_alloc((1, T_pad, D), dtypes.fp8e4m3fnuz), _alloc((1, T_pad, D // bk), dtypes.float32),
                *([_alloc((1, T_pad, D), x.dtype)] if hr else []), *([_alloc((1, T_pad, D), x.dtype)] if eh else [])]
      res_t = ops.run_uop(k_rn, tuple(outs_u), _c(x), *([_c(res)] if res is not None else []), wn, *((T,) if T_pad > 1 else ()))
      x_out = res_t[2] if hr else x
      h_out = res_t[2 + hr] if eh else x_out
      return x_out, h_out, (res_t[0], res_t[1])
    x_out = x + res if res is not None else x
    return x_out, rmsnorm(x_out, wn, c.norm_eps).cast(x_out.dtype), None

  # ***** Layer Sub-Modules: Indexer, MLA Attention & MoE *****

  def _run_indexer(i:int, p:str, h:Tensor, hq_s:tuple[Tensor, Tensor]|None, q_a_n:Tensor, qaq_s:tuple[Tensor, Tensor]|None,
                   T_pad:int, T:int|UOp, start_pos:int|UOp, is_dec:bool, symbolic:bool, freqs:Tensor,
                   q_pos:Tensor|None, k_pos:Tensor|None, S:int|UOp, pos_off:int,
                   mtp_state:list[Tensor|None]|None) -> tuple[Tensor|None, Tensor|None]:
    vt_args = () if is_dec else ((T,) if T_pad > 1 else ())
    ik_raw = _lin(p + "indexer.attn_k.weight", h, T, qx=hq_s, is_dec=is_dec)
    if use_cdna_idx and (is_dec or T_pad % 32 == 0):
      k_ikp = GK.cdna_indexer_k_prep(c.indexer_head_dim, c.qk_rope_head_dim, T_pad, max_phys, frq_len, 1e-6,
                                     ik_raw.dtype, weights[p + "indexer.k_norm.weight"].dtype, weights[p + "indexer.k_norm.bias"].dtype,
                                     kg_dt, c.indexer_rope_interleave, has_vtok=not is_dec, pos_off=pos_off)
      kg_dst = mtp_state[1] if (mtp_state is not None and mtp_state[1] is not None) else cache_kg[i]
      (kg_cur,) = ops.run_uop(k_ikp, (kg_dst,), _c(ik_raw), weights[p + "indexer.k_norm.weight"],
                              weights[p + "indexer.k_norm.bias"], frq_t, start_pos, *vt_args)
      if mtp_state is not None: mtp_state[1] = kg_cur
      iq_raw = _lin(p + "indexer.attn_q_b.weight", q_a_n, T, qx=None if (is_dec and use_hw_bf16_dec) else qaq_s, is_dec=is_dec)
      proj_v = _lin(p + "indexer.proj.weight", h, T, out_dt=dtypes.bfloat16, is_dec=is_dec)
      if is_dec:
        k_sc = GK.cdna_indexer_q_rope_scores(c.indexer_n_heads, c.indexer_head_dim, c.qk_rope_head_dim, T_pad, max_phys, frq_len,
                                             iq_raw.dtype, proj_v.dtype, kg_dt, has_vtok=False, pos_off=pos_off)
        (scores,) = ops.run_uop(k_sc, (_alloc((1, 1, T_pad, max_phys), dtypes.float32),), _c(iq_raw), kg_cur, _c(proj_v), frq_t, start_pos)
        if idx_dec_G > 0 and c.indexer_top_k % 256 == 0:
          (wh1,) = ops.run_uop(GK.cdna_idx_topk_dec_p1(max_phys, idx_dec_G, T_v=T_pad, pos_off=pos_off),
                               (_alloc((T_pad, idx_dec_G, 256), dtypes.uint32),), scores, start_pos)
          wh2, wgt, meta = ops.run_uop(GK.cdna_idx_topk_dec_p2(max_phys, c.indexer_top_k, idx_dec_G, T_v=T_pad, pos_off=pos_off),
                                       (_alloc((T_pad, idx_dec_G, 256), dtypes.uint32), _alloc((T_pad, idx_dec_G), dtypes.uint32),
                                        _alloc((T_pad, 2), dtypes.uint32)), wh1, scores, start_pos)
          (idx_sel,) = ops.run_uop(GK.cdna_idx_topk_dec_emit(max_phys, c.indexer_top_k, idx_dec_G, T_v=T_pad, pos_off=pos_off),
                                   (_alloc((1, 1, T_pad, c.indexer_top_k), dtypes.int32),), wh2, wgt, meta, scores, start_pos)
        elif max_phys % 256 == 0 and c.indexer_top_k % 256 == 0:
          (idx_sel,) = ops.run_uop(GK.cdna_idx_topk_pf(T_pad, max_phys, c.indexer_top_k, has_vtok=False, pos_off=pos_off),
                                   (_alloc((1, 1, T_pad, c.indexer_top_k), dtypes.int32),), scores, start_pos)
        else: idx_sel = _topk_idx(scores, c.indexer_top_k)
      else:
        (iq_roped,) = ops.run_uop(GK.cdna_indexer_q_rope(c.indexer_n_heads, c.indexer_head_dim, c.qk_rope_head_dim, T_pad, frq_len, iq_raw.dtype),
                                  (_alloc((1, c.indexer_n_heads, T_pad, c.indexer_head_dim), dtypes.bfloat16),),
                                  iq_raw.contiguous(), frq_t, start_pos, T)
        (scores,) = ops.run_uop(GK.cdna_indexer_scores_pf(c.indexer_n_heads, c.indexer_head_dim, T_pad, max_phys, proj_v.dtype, kg_dt),
                                (_alloc((1, 1, T_pad, max_phys), dtypes.float32),), iq_roped, kg_cur, proj_v.contiguous(), start_pos, T)
        if max_phys % 256 == 0 and c.indexer_top_k % 256 == 0:
          (idx_sel,) = ops.run_uop(GK.cdna_idx_topk_pf(T_pad, max_phys, c.indexer_top_k),
                                   (_alloc((1, 1, T_pad, c.indexer_top_k), dtypes.int32),), scores, start_pos, T)
        else: idx_sel = _topk_idx(scores, c.indexer_top_k)
      return idx_sel, None
    ik = layernorm(ik_raw, weights[p + "indexer.k_norm.weight"], weights[p + "indexer.k_norm.bias"], 1e-6)
    ik = apply_rope(ik[..., :c.qk_rope_head_dim].unsqueeze(1), freqs, c.indexer_rope_interleave).squeeze(1).cat(ik[..., c.qk_rope_head_dim:], dim=-1)
    ik_t, h_t = (ik[:, :T], h[:, :T]) if symbolic else (ik, h)
    kg_t = cache_kg[i]
    kg = Tensor(kg_t.uop.after(kg_t[:, start_pos + pos_off:start_pos + pos_off + T].uop.store(ik_t.cast(kg_t.dtype).uop)))[:, :S].float()
    iq = apply_rope(_lin(p + "indexer.attn_q_b.weight", q_a_n, T, qx=qaq_s, is_dec=is_dec).reshape(
      1, T_pad, c.indexer_n_heads, c.indexer_head_dim).transpose(1, 2), freqs, c.indexer_rope_interleave).transpose(1, 2)
    proj_all = (_lin(p + "indexer.proj.weight", h, T, out_dt=dtypes.float32, is_dec=True)
                if is_dec else _lin(p + "indexer.proj.weight", h_t, T).float())
    scores = (((iq[:, :T] if symbolic else iq).float() @ kg.transpose(-1, -2).unsqueeze(1)).relu()
              * (proj_all * ((c.indexer_n_heads * c.indexer_head_dim) ** -0.5)).unsqueeze(-1)).sum(2).unsqueeze(1)
    assert q_pos is not None and k_pos is not None
    sc_pad = (k_pos <= q_pos).where(scores, -math.inf).pad(((0, 0), (0, 0), (0, 0), (0, max_phys - S)), value=-math.inf)
    picked = (_topk_idx(sc_pad, c.indexer_top_k).unsqueeze(-1) == Tensor.arange(S, dtype=dtypes.int32).to(dev)).any(-2)
    return None, (picked & (k_pos <= q_pos)).where(0.0, -math.inf)

  def _run_mla(i:int, p:str, x_dt:DType, q_a_n:Tensor, qaq_s:tuple[Tensor, Tensor]|None, kv_a:Tensor, ck_cur:Tensor|None,
               use_hw_q_dec:bool, idx_sel:Tensor|None, idx_mask:Tensor|None, T_pad:int, T:int|UOp, start_pos:int|UOp,
               is_dec:bool, symbolic:bool, freqs:Tensor, causal:Tensor|None, S:int|UOp, pos_off:int, defer_ar:bool) -> Tensor:
    vt_args = () if is_dec else ((T,) if T_pad > 1 else ())
    wqb, sqb = weights[p + "attn_q_b.weight"], weights.get(p + "attn_q_b.weight_scale_inv")
    (kb_w, kb_s), (vb_w, vb_s) = k_bs[i], v_bs[i]
    if use_hw_q_dec:
      assert sqb is not None and kb_s is not None
      k_qbh = GK.cdna_mla_qb_hw_dec(h_loc, c.q_lora_rank, c.qk_nope_head_dim, c.qk_rope_head_dim, c.kv_lora_rank, frq_len,
                                    c.block_size[0], c.block_size[1], dtypes.bfloat16, c.rope_interleave, T_v=T_pad, pos_off=pos_off)
      qn_bf, q_full_r = ops.run_uop(k_qbh, (_alloc((h_loc, T_pad, c.qk_nope_head_dim), dtypes.bfloat16, 0),
                                            _alloc((1, h_loc, T_pad, c.kv_lora_rank + c.qk_rope_head_dim), dtypes.bfloat16, 1)),
                                    q_a_n, _w3(wqb), _w3(sqb), frq_t, start_pos)
      (q_full,) = ops.run_uop(GK.cdna_mla_kb_hw_dec(h_loc, c.kv_lora_rank, c.qk_nope_head_dim, c.qk_rope_head_dim,
                                                    kv_b_bs[1], kv_b_bs[0], dtypes.bfloat16, T_v=T_pad), (q_full_r,), qn_bf, kb_w, kb_s)
    else:
      q_raw = _lin(p + "attn_q_b.weight", q_a_n, T, qx=qaq_s, is_dec=is_dec)
      q_4d = q_raw.reshape(1, T_pad, c.n_heads, c.head_dim).transpose(1, 2)
      q_nope = q_4d[..., :c.qk_nope_head_dim]
      if not is_dec and T_pad > 1 and _can_fp8_cdna(kb_w, kb_s, kv_b_bs[1], kv_b_bs[0], T_pad):
        assert kb_s is not None
        q_nope_lat = _fp8_batched(kb_w, kb_s, q_nope, kv_b_bs[1], kv_b_bs[0], T, x_dt)
      else:
        q_nope_lat = _fp8_matmul(q_nope, kb_w, kb_s, kv_b_bs[::-1]) if kb_s is not None else (q_nope @ kb_w.transpose(-1, -2))

    fused_o2d_bf: Tensor|None = None
    if use_cdna_mla and (not use_idx or idx_sel is not None):
      if not use_hw_q_dec:
        (q_full,) = ops.run_uop(GK.cdna_mla_q_cat_rope(h_loc, c.kv_lora_rank, c.qk_nope_head_dim, c.qk_rope_head_dim, T_pad, frq_len,
                                                       q_nope_lat.dtype, q_raw.dtype, dtypes.bfloat16, c.rope_interleave,
                                                       has_vtok=not is_dec, pos_off=pos_off),
                                (_alloc((1, h_loc, T_pad, c.kv_lora_rank + c.qk_rope_head_dim), dtypes.bfloat16, 1),),
                                q_nope_lat.contiguous(), q_raw.contiguous(), frq_t, start_pos, *vt_args)
      if ck_cur is None:
        (ck_cur,) = ops.run_uop(GK.cdna_mla_kv_prep(c.kv_lora_rank, c.qk_rope_head_dim, T_pad, max_phys, frq_len, c.norm_eps, kv_a.dtype,
                                                    weights[p + "attn_kv_a_norm.weight"].dtype, ck_dt, c.rope_interleave,
                                                    has_vtok=not is_dec, pos_off=pos_off),
                                (cache_k[i],), kv_a.contiguous(), weights[p + "attn_kv_a_norm.weight"], frq_t, start_pos, *vt_args)
      ui, idx_args = (1, (idx_sel,)) if (use_idx and idx_sel is not None) else (0, ())
      if is_dec:
        C_sp = (32 if T_pad > 1 else 128) if (ui or max_phys >= 1024) else 8
        part, stats = ops.run_uop(GK.cdna_mla_attn_dec(h_loc, c.kv_lora_rank, c.qk_rope_head_dim, max_phys, c.indexer_top_k, ui, C_sp,
                                                       attn_scale, q_full.dtype, ck_dt, T_v=T_pad, pos_off=pos_off),
                                  (_alloc((C_sp, T_pad, h_loc, c.kv_lora_rank), dtypes.float32, 2),
                                   _alloc((C_sp, T_pad, h_loc, 2), dtypes.float32, 2)), q_full, ck_cur, *idx_args, start_pos)
        wo_w, wo_s = weights[p + "attn_output.weight"], weights.get(p + "attn_output.weight_scale_inv")
        if (use_hw_bf16_dec and c.kv_lora_rank == 512 and kv_b_bs == (64, 128) and c.v_head_dim % 32 == 0
            and _can_fp8_cdna(vb_w, vb_s, kv_b_bs[0], kv_b_bs[1], T_pad, is_dec=True)
            and _can_fp8_cdna(wo_w, wo_s, c.block_size[0], c.block_size[1], T_pad, is_dec=True)):
          assert vb_s is not None
          (fused_o2d_bf,) = ops.run_uop(GK.cdna_mla_combine_vb_bf16_dec(h_loc, c.kv_lora_rank, c.v_head_dim, C_sp, kv_b_bs[0], kv_b_bs[1], T_v=T_pad),
                                        (_alloc((1, T_pad, h_loc * c.v_head_dim), dtypes.bfloat16, 2),), part, stats, vb_w, vb_s)
        else:
          (o_lat,) = ops.run_uop(GK.cdna_mla_attn_combine(h_loc, c.kv_lora_rank, C_sp, x_dt, T_v=T_pad),
                                 (_alloc((1, h_loc, T_pad, c.kv_lora_rank), x_dt, 1),), part, stats)
      else:
        (o_lat,) = ops.run_uop(GK.cdna_mla_attn_prefill(h_loc, c.kv_lora_rank, c.qk_rope_head_dim, T_pad, max_phys, c.indexer_top_k, ui,
                                                        attn_scale, q_full.dtype, ck_dt, x_dt),
                               (_alloc((1, h_loc, T_pad, c.kv_lora_rank), x_dt, 1),), q_full, ck_cur, *idx_args, start_pos, T)
    else:
      q_full = q_nope_lat.cat(apply_rope(q_4d[..., c.qk_nope_head_dim:], freqs, c.rope_interleave), dim=-1)
      c_kv = rmsnorm(kv_a[..., :c.kv_lora_rank], weights[p + "attn_kv_a_norm.weight"], c.norm_eps).cast(x_dt)
      k_rope = apply_rope(kv_a[..., c.kv_lora_rank:].reshape(1, T_pad, 1, c.qk_rope_head_dim).transpose(1, 2), freqs, c.rope_interleave)
      k_store = c_kv.reshape(1, 1, T_pad, c.kv_lora_rank).cat(k_rope.cast(c_kv.dtype), dim=-1)
      ck = cache_k[i]
      k_all = Tensor(ck.uop.after(ck[:, :, start_pos + pos_off:start_pos + pos_off + T].uop.store(
        (k_store[:, :, :T] if symbolic else k_store).cast(ck.dtype).uop)))[:, :, :S]
      assert causal is not None
      attn = (((q_full[:, :, :T] if symbolic else q_full).float() @ k_all.float().transpose(-1, -2)) * attn_scale
              + (idx_mask if idx_mask is not None else causal)).softmax(-1)
      o_lat = (attn @ k_all[..., :c.kv_lora_rank].float()).cast(x_dt)
      if symbolic: o_lat = o_lat.pad_to((1, c.n_heads, T_pad, c.kv_lora_rank))

    if fused_o2d_bf is not None: return _lin(p + "attn_output.weight", fused_o2d_bf, T, reduce_row=not defer_ar, is_dec=is_dec)
    if not is_dec and T_pad > 1 and _can_fp8_cdna(vb_w, vb_s, kv_b_bs[0], kv_b_bs[1], T_pad):
      assert vb_s is not None
      o = _fp8_batched(vb_w, vb_s, o_lat, kv_b_bs[0], kv_b_bs[1], T, x_dt)
    else: o = _fp8_matmul(o_lat, vb_w, vb_s, kv_b_bs) if vb_s is not None else (o_lat @ vb_w.transpose(-1, -2))
    return _lin(p + "attn_output.weight", o.transpose(1, 2).reshape(1, T_pad, -1), T, reduce_row=not defer_ar, is_dec=is_dec)

  def _run_moe(p:str, x_dt:DType, h:Tensor, hq_s:tuple[Tensor, Tensor]|None, T_pad:int, T:int|UOp,
               is_dec:bool, symbolic:bool, defer_ar:bool) -> Tensor:
    vt_args = () if is_dec else ((T,) if T_pad > 1 else ())
    b_rt = weights.get(p + "exp_probs_b.bias")
    w_rt, s_rt = weights[p + "ffn_gate_inp.weight"], weights.get(p + "ffn_gate_inp.weight_scale_inv")
    hb, use_sig = int(b_rt is not None), int(c.scoring_func == "sigmoid")
    if (is_dec and T_pad <= 8 and is_cdna and s_rt is None and w_rt.dtype == dtypes.bfloat16 and w_rt.uop.axis is None
        and c.num_experts_per_tok <= c.num_experts <= 256 and c.num_experts % 16 == 0 and c.dim % (16 * 64) == 0):
      (part_lg,) = ops.run_uop(GK.cdna_bf16_gemv_splitk_dec(c.num_experts, c.dim, 16, h.dtype, T_v=T_pad),
                               (_alloc((T_pad, 16, c.num_experts), dtypes.float32),), _c(h), w_rt)
      k_rt = GK.cdna_moe_topk(c.num_experts, c.num_experts_per_tok, T_pad, c.routed_scaling_factor, dtypes.float32,
                              b_rt.dtype if b_rt is not None else dtypes.float32, hb, int(c.norm_topk_prob), use_sig, split_k=16, has_vtok=False)
      sel, probs_f32 = ops.run_uop(k_rt, (_alloc((1, T_pad, c.num_experts_per_tok), dtypes.int32),
                                          _alloc((1, T_pad, c.num_experts_per_tok), dtypes.float32)),
                                   part_lg, *([b_rt] if b_rt is not None else []))
    else:
      logits = _lin(p + "ffn_gate_inp.weight", h, T, out_dt=dtypes.float32, is_dec=is_dec)
      if is_cdna and c.num_experts_per_tok <= c.num_experts <= 256:
        k_rt = GK.cdna_moe_topk(c.num_experts, c.num_experts_per_tok, T_pad, c.routed_scaling_factor, logits.dtype,
                                b_rt.dtype if b_rt is not None else dtypes.float32, hb, int(c.norm_topk_prob), use_sig, has_vtok=not is_dec)
        sel, probs_f32 = ops.run_uop(k_rt, (_alloc((1, T_pad, c.num_experts_per_tok), dtypes.int32),
                                            _alloc((1, T_pad, c.num_experts_per_tok), dtypes.float32)),
                                     logits.contiguous(), *([b_rt] if b_rt is not None else []), *vt_args)
      else:
        logits_f = logits.float()
        scores_e = logits_f.sigmoid() if c.scoring_func == "sigmoid" else logits_f.softmax(-1)
        sel = _topk_idx(scores_e + b_rt.float() if b_rt is not None else scores_e, c.num_experts_per_tok)
        probs = scores_e.gather(-1, sel)
        if c.norm_topk_prob: probs = probs / probs.sum(-1, keepdim=True)
        probs_f32 = probs * c.routed_scaling_factor

    wg_w, wg_s = weights[p + "ffn_gate_exps.weight"], weights.get(p + "ffn_gate_exps.weight_scale_inv")
    wu_w, wu_s = weights[p + "ffn_up_exps.weight"], weights.get(p + "ffn_up_exps.weight_scale_inv")
    wd_w, wd_s = weights[p + "ffn_down_exps.weight"], weights.get(p + "ffn_down_exps.weight_scale_inv")
    shg_w, shg_s = weights.get(p + "ffn_gate_shexp.weight"), weights.get(p + "ffn_gate_shexp.weight_scale_inv")
    shu_w, shu_s = weights.get(p + "ffn_up_shexp.weight"), weights.get(p + "ffn_up_shexp.weight_scale_inv")
    shd_w, shd_s = weights.get(p + "ffn_down_shexp.weight"), weights.get(p + "ffn_down_shexp.weight_scale_inv")
    h_e_loc, (bn, bk) = int(wg_w.uop.max_shard_shape[1]), c.block_size
    can_moe_cdna = (is_cdna and wg_s is not None and wu_s is not None and wd_s is not None and wg_w.dtype == dtypes.fp8e4m3fnuz
                    and bn in (64, 128) and bk in (64, 128) and c.dim % bk == 0 and h_e_loc % bk == 0 and c.dim % 64 == 0
                    and h_e_loc % (16 if is_dec else 64) == 0 and c.num_experts <= 256 and (is_dec or T_pad % 32 == 0))
    can_moe_dec_hw = (is_dec and T_pad <= 8 and can_moe_cdna and hq_s is None and h.dtype == dtypes.bfloat16 and bk == 128
                      and c.dim % 1024 == 0 and h_e_loc % 256 == 0 and c.shared_expert_dim == c.hidden_dim
                      and shg_s is not None and shu_s is not None and shd_s is not None
                      and shg_w is not None and shu_w is not None and shd_w is not None
                      and shg_w.dtype == dtypes.fp8e4m3fnuz and shu_w.dtype == dtypes.fp8e4m3fnuz and shd_w.dtype == dtypes.fp8e4m3fnuz)
    if can_moe_dec_hw:
      assert wg_s is not None and wu_s is not None and wd_s is not None
      assert shg_w is not None and shg_s is not None and shu_w is not None and shu_s is not None and shd_w is not None and shd_s is not None
      k_gu = GK.cdna_fp8_hw_moe_shexp_gu_dec(c.num_experts, c.num_experts_per_tok, h_e_loc, c.dim, bn, bk, x_dt, T_v=T_pad)
      (act_all,) = ops.run_uop(k_gu, (_alloc((1, T_pad, c.num_experts_per_tok + 1, h_e_loc), x_dt, 3),),
                               _c(h), sel, wg_w, wg_s, wu_w, wu_s, _w3(shg_w), _w3(shg_s), _w3(shu_w), _w3(shu_s))
      k_dn = GK.cdna_fp8_hw_moe_shexp_down_dec(c.num_experts, c.num_experts_per_tok, c.dim, h_e_loc, bn, bk,
                                               probs_f32.dtype, act_all.dtype, x_dt, T_v=T_pad)
      (ffn_p,) = ops.run_uop(k_dn, (_alloc((1, T_pad, c.dim), x_dt, 0 if sharded else None),),
                             act_all, sel, probs_f32, wd_w, wd_s, _w3(shd_w), _w3(shd_s))
      return ffn_p if (defer_ar and sharded) else (_allreduce(ffn_p, T_pad) if sharded else ffn_p)
    if can_moe_cdna and not is_dec and T_pad > 1:
      assert wg_s is not None and wu_s is not None and wd_s is not None
      xq_m, xs_m = hq_s if hq_s is not None else _quant_x(h, bk, T)
      max_tiles = c.num_experts + (T_pad * c.num_experts_per_tok) // 16
      te, ttok, tk, tpr = ops.run_uop(GK.cdna_moe_bucket(T_pad, c.num_experts, c.num_experts_per_tok, max_tiles, probs_f32.dtype),
                                      (_alloc((max_tiles,), dtypes.int32), _alloc((max_tiles, 16), dtypes.int32),
                                       _alloc((max_tiles, 16), dtypes.int32), _alloc((max_tiles, 16), dtypes.float32)), sel, probs_f32, T)
      (act_t,) = ops.run_uop(GK.cdna_fp8_moe_gate_up_prefill(c.num_experts, h_e_loc, c.dim, T_pad, max_tiles, bn, bk, x_dt),
                             (_alloc((max_tiles, 16, h_e_loc), x_dt, 2),), xq_m, xs_m, te, ttok, wg_w, wg_s, wu_w, wu_s)
      aq_t, as_t = ops.run_uop(GK.cdna_quant_fp8(max_tiles, 16, h_e_loc, bk, x_dt, has_vtok=False),
                               (_alloc((max_tiles, 16, h_e_loc), dtypes.fp8e4m3fnuz, 2),
                                _alloc((max_tiles, 16, h_e_loc // bk), dtypes.float32, 2)), act_t)
      (slots_p,) = ops.run_uop(GK.cdna_fp8_moe_down_prefill(c.num_experts, c.num_experts_per_tok, c.dim, h_e_loc, T_pad, max_tiles, bn, bk, x_dt),
                               (_alloc((1, T_pad, c.num_experts_per_tok, c.dim), x_dt, 0 if sharded else None),),
                               aq_t, as_t, te, ttok, tk, tpr, wd_w, wd_s)
      routed_p = slots_p.sum(-2)
      if c.shared_expert_dim > 0:
        ffn_p = _lin(p + "ffn_down_shexp.weight", _dual_silu_dec(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight", h, hq_s, T),
                     T, reduce_row=False, add=routed_p)
        return _allreduce(ffn_p, T_pad) if sharded else ffn_p
      return _allreduce(routed_p, T_pad) if sharded else routed_p
    probs_t = probs_f32.cast(x_dt)
    sel_t, h_t, p_t = (sel[:, :T], h[:, :T], probs_t[:, :T]) if symbolic else (sel, h, probs_t)
    he = h_t.unsqueeze(2)
    xd = _moe_fallback(p + "ffn_down_exps.weight", sel_t, (_moe_fallback(p + "ffn_gate_exps.weight", sel_t, he).silu() *
                                                           _moe_fallback(p + "ffn_up_exps.weight", sel_t, he)).contiguous())
    routed = (xd * p_t.unsqueeze(-1)).sum(-2)
    if routed.ndim == h.ndim + 1: routed = routed.sum(0)
    ffn = routed.pad_to((1, T_pad, c.dim)) if symbolic else routed
    if c.shared_expert_dim > 0:
      sh_act = (_lin(p + "ffn_gate_shexp.weight", h, T, qx=hq_s, is_dec=is_dec).silu() *
                _lin(p + "ffn_up_shexp.weight", h, T, qx=hq_s, is_dec=is_dec)).contiguous()
      ffn = ffn + _lin(p + "ffn_down_shexp.weight", sh_act, T, is_dec=is_dec)
    return ffn

  def _run_layer(i:int, x:Tensor, pending_ffn:Tensor|None, T_pad:int, T:int|UOp, start_pos:int|UOp,
                 idx_sel:Tensor|None, idx_mask:Tensor|None, ar_slot:list[int], *, is_dec:bool,
                 symbolic:bool, freqs:Tensor, q_pos:Tensor|None, k_pos:Tensor|None, causal:Tensor|None,
                 S:int|UOp, pos_off:int=0, mtp_state:list[Tensor|None]|None=None) -> tuple[Tensor, Tensor, Tensor|None, Tensor|None]:
    p = f"blk.{i}."
    is_full_idx, is_dense = (i == c.n_blk) or (c.indexer_types[i] == "full"), i < c.leading_dense
    need_h_attn = bool(use_idx and is_full_idx)
    x, h, hq_s = _norm_and_q(x, weights[p + "attn_norm.weight"], c.dim, T_pad, T, need_h=need_h_attn,
                             res=pending_ffn, ar_slot=ar_slot, is_dec=is_dec)
    wqa, sqa = weights[p + "attn_q_a.weight"], weights.get(p + "attn_q_a.weight_scale_inv")
    wkva, skva = weights[p + "attn_kv_a_mqa.weight"], weights.get(p + "attn_kv_a_mqa.weight_scale_inv")
    if (is_dec and T_pad <= 8 and hq_s is None and h.dtype == dtypes.bfloat16 and c.block_size[1] == 128 and c.dim % 1024 == 0
        and _can_fp8_cdna(wqa, sqa, c.block_size[0], c.block_size[1], T_pad, is_dec=True)
        and _can_fp8_cdna(wkva, skva, c.block_size[0], c.block_size[1], T_pad, is_dec=True)
        and int(wqa.shape[0]) % 4 == 0 and int(wkva.shape[0]) % 4 == 0):
      assert sqa is not None and skva is not None
      n0, n1 = int(wqa.shape[0]), int(wkva.shape[0])
      q_a_raw, kv_a = ops.run_uop(GK.cdna_fp8_hw_pair_gemv_dec(n0, n1, c.dim, c.block_size[0], c.block_size[1], x.dtype, T_v=T_pad),
                                  (_alloc((1, T_pad, n0), x.dtype), _alloc((1, T_pad, n1), x.dtype)), _c(h), _w3(wqa), _w3(sqa), _w3(wkva), _w3(skva))
    else:
      q_a_raw, kv_a = _lin(p + "attn_q_a.weight", h, T, qx=hq_s, is_dec=is_dec), _lin(p + "attn_kv_a_mqa.weight", h, T, qx=hq_s, is_dec=is_dec)

    ck_cur: Tensor|None = None
    qaq_s: tuple[Tensor, Tensor]|None = None
    wqb, sqb = weights[p + "attn_q_b.weight"], weights.get(p + "attn_q_b.weight_scale_inv")
    kb_w, kb_s = k_bs[i]
    use_hw_q_dec = (is_dec and T_pad <= 8 and use_cdna_mla and (not use_idx or use_cdna_idx) and use_hw_bf16_dec
                    and c.q_lora_rank % 1024 == 0 and c.kv_lora_rank % 256 == 0
                    and c.qk_nope_head_dim % 64 == 0 and c.qk_rope_head_dim % 4 == 0 and kv_b_bs == (64, 128)
                    and _can_fp8_cdna(wqb, sqb, c.block_size[0], c.block_size[1], T_pad, is_dec=True)
                    and _can_fp8_cdna(kb_w, kb_s, kv_b_bs[1], kv_b_bs[0], T_pad, is_dec=True))
    if use_hw_q_dec:
      k_qakv = GK.cdna_mla_qa_bf16_kv_prep_dec(c.q_lora_rank, c.kv_lora_rank, c.qk_rope_head_dim, max_phys, frq_len, c.norm_eps,
                                               q_a_raw.dtype, kv_a.dtype, weights[p + "attn_q_a_norm.weight"].dtype,
                                               weights[p + "attn_kv_a_norm.weight"].dtype, ck_dt, c.rope_interleave, T_v=T_pad, pos_off=pos_off)
      ck_dst = mtp_state[0] if (mtp_state is not None and mtp_state[0] is not None) else cache_k[i]
      q_a_n, ck_cur = ops.run_uop(k_qakv, (_alloc((1, T_pad, c.q_lora_rank), dtypes.bfloat16), ck_dst),
                                  _c(q_a_raw), weights[p + "attn_q_a_norm.weight"], _c(kv_a), weights[p + "attn_kv_a_norm.weight"], frq_t, start_pos)
      if mtp_state is not None: mtp_state[0] = ck_cur
    else:
      _, q_a_n, qaq_s = _norm_and_q(q_a_raw, weights[p + "attn_q_a_norm.weight"], c.q_lora_rank, T_pad, T, need_h=need_h_attn, is_dec=is_dec)

    if use_idx and is_full_idx:
      idx_sel, idx_mask = _run_indexer(i, p, h, hq_s, q_a_n, qaq_s, T_pad, T, start_pos, is_dec, symbolic, freqs, q_pos, k_pos, S, pos_off, mtp_state)
    defer_ar = is_dec and use_xgmi_lf
    attn_out = _run_mla(i, p, x.dtype, q_a_n, qaq_s, kv_a, ck_cur, use_hw_q_dec, idx_sel, idx_mask,
                        T_pad, T, start_pos, is_dec, symbolic, freqs, causal, S, pos_off, defer_ar)
    x, h, hq_s = _norm_and_q(x, weights[p + "ffn_norm.weight"], c.dim, T_pad, T, need_h=not is_dense,
                             res=attn_out, ar_slot=ar_slot, is_dec=is_dec)
    if is_dense:
      ffn = _lin(p + "ffn_down.weight", _dual_silu_dec(p + "ffn_gate.weight", p + "ffn_up.weight", h, hq_s, T, is_dec=is_dec),
                 T, reduce_row=not defer_ar, is_dec=is_dec)
    else:
      ffn = _run_moe(p, x.dtype, h, hq_s, T_pad, T, is_dec, symbolic, defer_ar)
    return x, ffn, idx_sel, idx_mask

  # ***** Shared Backbone Helpers: Embed, Final Norm & LM Head *****

  def _embed_toks(toks:Tensor, T_pad:int, T:int|UOp, *, is_dec:bool, has_vtok:bool=True) -> Tensor:
    if use_cdna_emb and v_off_t is not None:
      vt = (T,) if (T_pad > 1 and has_vtok) else ()
      (x_p,) = ops.run_uop(GK.cdna_sharded_embed(v_loc, c.dim, T_pad, emb_w.dtype, emb_w.dtype, has_vtok=has_vtok),
                           (_alloc((1, T_pad, c.dim), emb_w.dtype, 0),), emb_w, toks, v_off_t, *vt)
      return x_p if (is_dec and use_xgmi_lf) else _allreduce(x_p, T_pad)
    return embed(emb_w, toks)

  def _final_norm(x:Tensor, pending:Tensor|None, w_norm:Tensor, T_pad:int, T:int|UOp, *,
                  is_dec:bool, symbolic:bool, ar_slot:list[int], keep_all:bool) -> tuple[Tensor, Tensor]:
    if is_dec and use_xgmi_lf and pending is not None and pending.uop.axis == 0:
      _, h_out, _ = _norm_and_q(x, w_norm, c.dim, T_pad, T_pad, need_h=True, res=pending, ar_slot=ar_slot, is_dec=True)
      return h_out, h_out
    if pending is not None: x = x + (_allreduce(pending, T_pad) if pending.uop.axis == 0 else pending)
    if keep_all:
      h_all = rmsnorm(x, w_norm, c.norm_eps).cast(x.dtype)
      return h_all, (h_all[:, T - 1:T] if symbolic else h_all[:, -1:])
    h_last = rmsnorm(x[:, T - 1:T] if symbolic else x[:, -1:], w_norm, c.norm_eps).cast(x.dtype)
    return h_last, h_last

  def _lm_logits(h_in:Tensor, T_pad:int) -> Tensor:
    lg = _lin("output.weight", h_in, T_pad, out_dt=dtypes.float32, is_dec=True).float()
    if isinstance(dev, tuple): lg = lg.to(dev0)
    return lg[..., :c.vocab_size] if int(lg.shape[-1]) > c.vocab_size else lg

  # ***** Prefill / Decode Step & MTP Speculative Step *****

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T_pad, T = int(tokens.max_shape[1]), tokens.shape[1]
    is_dec, symbolic = T_pad == 1, isinstance(T, UOp)
    tok_p = tokens.pad_to((1, T_pad)) if symbolic else tokens
    if isinstance(dev, tuple): tok_p = tok_p.shard(dev, None)
    vt_args, freqs, S = ((T,) if T_pad > 1 else ()), frq_t[start_pos:start_pos + T_pad], ssimplify(start_pos + T)
    q_pos, k_pos, causal = _make_causal(start_pos, T, S, dev, use_cdna_mla)

    x = x_emb = _embed_toks(tok_p, T_pad, T, is_dec=is_dec)
    idx_mask: Tensor|None = None
    idx_sel: Tensor|None = None
    pending_ffn: Tensor|None = None
    ar_slot = [0]
    for i in range(c.n_blk):
      x, pending_ffn, idx_sel, idx_mask = _run_layer(
        i, x, pending_ffn, T_pad, T, start_pos, idx_sel, idx_mask, ar_slot,
        is_dec=is_dec, symbolic=symbolic, freqs=freqs, q_pos=q_pos, k_pos=k_pos, causal=causal, S=S)
    h_77, h_last = _final_norm(x, pending_ffn, weights["output_norm.weight"], T_pad, T,
                               is_dec=is_dec, symbolic=symbolic, ar_slot=ar_slot, keep_all=bool(has_mtp and not is_dec and T_pad > 1))

    mtp_writes: list[Tensor] = []
    if has_mtp and mtp_h is not None:
      pm = f"blk.{c.n_blk}."
      is_p0_0 = Tensor(start_pos, dtype=dtypes.int32, device=dev0).eq(0).contiguous()
      is_p0 = is_p0_0.shard(dev, None) if isinstance(dev, tuple) else is_p0_0
      x_emb_full = _allreduce(x_emb, T_pad) if x_emb.uop.axis == 0 else x_emb
      tok0 = Tensor.arange(T_pad, dtype=dtypes.int32).to(dev).reshape(1, T_pad, 1).eq(0) & is_p0.reshape(1, 1, 1)
      e_m = tok0.where(0, x_emb_full).cast(h_77.dtype)
      h_prev = (is_p0.where(0, mtp_h).cast(h_77.dtype).cat(h_77[:, :-1], dim=1) if T_pad > 1 else is_p0.where(0, mtp_h).cast(h_77.dtype))
      eh_in = rmsnorm(e_m, weights[pm + "enorm.weight"], c.norm_eps).cast(h_77.dtype).cat(
        rmsnorm(h_prev, weights[pm + "hnorm.weight"], c.norm_eps).cast(h_77.dtype), dim=-1)
      _, h_m, hm_q = _norm_and_q(_lin(pm + "eh_proj.weight", eh_in, T, is_dec=is_dec),
                                 weights[pm + "attn_norm.weight"], c.dim, T_pad, T, need_h=True, is_dec=is_dec)
      kv_a_m = _lin(pm + "attn_kv_a_mqa.weight", h_m, T, qx=hm_q, is_dec=is_dec)
      if use_cdna_mla:
        (ck_m,) = ops.run_uop(GK.cdna_mla_kv_prep(c.kv_lora_rank, c.qk_rope_head_dim, T_pad, max_phys, frq_len, c.norm_eps, kv_a_m.dtype,
                                                  weights[pm + "attn_kv_a_norm.weight"].dtype, ck_dt, c.rope_interleave),
                              (cache_k[c.n_blk],), kv_a_m.contiguous(), weights[pm + "attn_kv_a_norm.weight"], frq_t, start_pos, *vt_args)
        mtp_writes.append(ck_m)
      else:
        c_kv_m = rmsnorm(kv_a_m[..., :c.kv_lora_rank], weights[pm + "attn_kv_a_norm.weight"], c.norm_eps).cast(h_77.dtype)
        kr_m = apply_rope(kv_a_m[..., c.kv_lora_rank:].reshape(1, T_pad, 1, c.qk_rope_head_dim).transpose(1, 2), freqs, c.rope_interleave)
        ks_m = c_kv_m.reshape(1, 1, T_pad, c.kv_lora_rank).cat(kr_m.cast(c_kv_m.dtype), dim=-1)
        mtp_writes.append(cache_k[c.n_blk][:, :, start_pos:start_pos + T].assign((ks_m[:, :, :T] if symbolic else ks_m).cast(ck_dt)))
      if use_idx:
        ik_m = _lin(pm + "indexer.attn_k.weight", h_m, T, qx=hm_q, is_dec=is_dec)
        if use_cdna_idx:
          (kg_m,) = ops.run_uop(GK.cdna_indexer_k_prep(c.indexer_head_dim, c.qk_rope_head_dim, T_pad, max_phys, frq_len, 1e-6, ik_m.dtype,
                                                       weights[pm + "indexer.k_norm.weight"].dtype, weights[pm + "indexer.k_norm.bias"].dtype,
                                                       kg_dt, c.indexer_rope_interleave),
                                (cache_kg[c.n_blk],), ik_m.contiguous(), weights[pm + "indexer.k_norm.weight"],
                                weights[pm + "indexer.k_norm.bias"], frq_t, start_pos, *vt_args)
          mtp_writes.append(kg_m)
        else:
          ik_l = layernorm(ik_m, weights[pm + "indexer.k_norm.weight"], weights[pm + "indexer.k_norm.bias"], 1e-6)
          ik_f = apply_rope(ik_l[..., :c.qk_rope_head_dim].unsqueeze(1), freqs, c.indexer_rope_interleave).squeeze(1).cat(
            ik_l[..., c.qk_rope_head_dim:], dim=-1)
          mtp_writes.append(cache_kg[c.n_blk][:, start_pos:start_pos + T].assign((ik_f[:, :T] if symbolic else ik_f).cast(kg_dt)))
      mtp_writes.append(mtp_h.assign(h_last.cast(mtp_h.dtype).contiguous()))

    out_tok = sample(_lm_logits(h_last, 1)[:, 0, :], temperature, c.vocab_size).to(tokens.device)
    if mtp_writes: Tensor.realize(*mtp_writes, out_tok)
    return out_tok

  spec_jit = None
  if has_mtp and n_draft > 0 and mtp_h is not None:
    def _spec_step(draft_anchor:UOp, draft_pos:UOp, temperature:Tensor) -> Tensor:
      assert mtp_h is not None
      V, temp_d = n_draft + 1, temperature.to(dev0).contiguous()
      greedy = temp_d.eq(0)
      cur_tok_d0 = Tensor(draft_anchor, dtype=dtypes.int32, device=dev0).reshape(1, 1).contiguous()
      cur_tok = cur_tok_d0.shard(dev, None) if isinstance(dev, tuple) else cur_tok_d0
      cur_h, draft_toks_d0, draft_toks_m = mtp_h, [cur_tok_d0], [cur_tok]
      draft_probs, draft_lgs, draft_sts = [], [], []
      idx_sel_m: Tensor|None = None
      idx_mask_m: Tensor|None = None
      mtp_state: list[Tensor|None] = [None, None]
      ar_slot, pm = [0], f"blk.{c.n_blk}."
      enorm_w, hnorm_w = weights[pm + "enorm.weight"], weights[pm + "hnorm.weight"]
      use_cdna_samp = bool(is_cdna and rng_ctr is not None)

      # Phase 1: Draft n_draft tokens with official MTP Layer c.n_blk
      for k in range(n_draft):
        pos_k = draft_pos if k == 0 else (draft_pos + k)
        freqs_k, S_k = frq_t[pos_k:pos_k + 1], ssimplify(pos_k + 1)
        q_pos_k, k_pos_k, causal_k = _make_causal(pos_k, 1, S_k, dev, use_cdna_mla)
        e_p = _embed_toks(cur_tok, 1, 1, is_dec=True)
        e_raw = _norm_and_q(e_p, enorm_w, c.dim, 1, 1, ar_slot=ar_slot, is_dec=True)[0] if (use_cdna_emb and use_xgmi_lf) else e_p
        if use_hw_bf16_dec and e_raw.dtype == dtypes.bfloat16 and cur_h.dtype == dtypes.bfloat16:
          if eh_off_t is not None:
            k_eh = GK.cdna_mtp_eh_norm_cat(c.dim, c.norm_eps, e_raw.dtype, cur_h.dtype, enorm_w.dtype, hnorm_w.dtype, k_loc=eh_k_loc)
            (eh_in,) = ops.run_uop(k_eh, (_alloc((1, 1, eh_k_loc), dtypes.bfloat16, 2),), _c(e_raw), _c(cur_h), enorm_w, hnorm_w, eh_off_t)
          else:
            k_eh = GK.cdna_mtp_eh_norm_cat(c.dim, c.norm_eps, e_raw.dtype, cur_h.dtype, enorm_w.dtype, hnorm_w.dtype)
            (eh_in,) = ops.run_uop(k_eh, (_alloc((1, 1, 2 * c.dim), dtypes.bfloat16),), _c(e_raw), _c(cur_h), enorm_w, hnorm_w)
        else:
          eh_in = rmsnorm(e_raw, enorm_w, c.norm_eps).cast(e_raw.dtype).cat(rmsnorm(cur_h, hnorm_w, c.norm_eps).cast(e_raw.dtype), dim=-1)
        x_m, ffn_m, idx_sel_m, idx_mask_m = _run_layer(
          c.n_blk, _lin(pm + "eh_proj.weight", eh_in, 1, reduce_row=not use_xgmi_lf, is_dec=True), None, 1, 1, draft_pos,
          idx_sel_m, idx_mask_m, ar_slot, is_dec=True, symbolic=False, freqs=freqs_k, q_pos=q_pos_k, k_pos=k_pos_k,
          causal=causal_k, S=S_k, pos_off=k, mtp_state=mtp_state)
        _, cur_h = _final_norm(x_m, ffn_m, weights[pm + "shared_head.norm.weight"], 1, 1,
                               is_dec=True, symbolic=False, ar_slot=ar_slot, keep_all=False)
        lg_k = _lm_logits(cur_h, 1)[:, 0, :]
        if use_cdna_samp:
          assert rng_ctr is not None
          lg_kc = _c(lg_k)
          gm, gi, gs, ggv, ggi = ops.run_uop(
            GK.cdna_draft_sample_p1(c.vocab_size, 256, k),
            (UOp.alloc((256,), dtypes.float32, device=dev0), UOp.alloc((256,), dtypes.int32, device=dev0),
             UOp.alloc((256,), dtypes.float32, device=dev0), UOp.alloc((256,), dtypes.float32, device=dev0),
             UOp.alloc((256,), dtypes.int32, device=dev0)), lg_kc, temp_d, rng_ctr)
          d_tok_k, d_st_k = ops.run_uop(
            GK.cdna_draft_sample_p2(256),
            (UOp.alloc((1, 1), dtypes.int32, device=dev0), UOp.alloc((1, 2), dtypes.float32, device=dev0)), gm, gi, gs, ggv, ggi, temp_d)
          draft_lgs.append(lg_kc)
          draft_sts.append(d_st_k)
          Tensor.realize(d_tok_k, d_st_k, lg_kc, cur_h, *[t for t in mtp_state if t is not None])
          mtp_state[0], mtp_state[1] = None, None
        else:
          tl_k = (lg_k / temp_d.maximum(1e-12)).contiguous()
          dp_k = tl_k.softmax(-1).contiguous()
          d_tok_k = _argmax(greedy.where(lg_k, _gumbel(tl_k)).contiguous()).cast(dtypes.int32).reshape(1, 1).contiguous()
          Tensor.realize(d_tok_k, dp_k, cur_h, *([idx_sel_m] if (k == 0 and idx_sel_m is not None) else []))
          draft_probs.append(dp_k)
        draft_toks_d0.append(d_tok_k)
        cur_tok = d_tok_k.shard(dev, None).contiguous() if isinstance(dev, tuple) else d_tok_k
        draft_toks_m.append(cur_tok)

      # Phase 2: Parallel Verify V = n_draft + 1 tokens through all c.n_blk target layers
      toks_v_d0, toks_v = Tensor.cat(*draft_toks_d0, dim=1).contiguous(), Tensor.cat(*draft_toks_m, dim=1).contiguous()
      freqs_v, S_v = frq_t[draft_pos:draft_pos + V], ssimplify(draft_pos + V)
      q_pos_v, k_pos_v, causal_v = _make_causal(draft_pos, V, S_v, dev, use_cdna_mla)
      x_v = _embed_toks(toks_v, V, V, is_dec=True, has_vtok=False)
      idx_sel_v: Tensor|None = None
      idx_mask_v: Tensor|None = None
      pending_ffn_v: Tensor|None = None
      for i in range(c.n_blk):
        x_v, pending_ffn_v, idx_sel_v, idx_mask_v = _run_layer(
          i, x_v, pending_ffn_v, V, V, draft_pos, idx_sel_v, idx_mask_v, ar_slot,
          is_dec=True, symbolic=False, freqs=freqs_v, q_pos=q_pos_v, k_pos=k_pos_v, causal=causal_v, S=S_v)
      h_v, _ = _final_norm(x_v, pending_ffn_v, weights["output_norm.weight"], V, V,
                           is_dec=True, symbolic=False, ar_slot=ar_slot, keep_all=True)
      lg_v = _lm_logits(h_v, V)

      # Phase 3: Exact lossless verification + update mtp_h to post-norm h_v[:, n_accepted]
      if use_cdna_samp:
        assert rng_ctr is not None
        lg_vc, lg_dc = _c(lg_v), Tensor.stack(*draft_lgs, dim=1).contiguous()
        d_stc, toks_vc = Tensor.stack(*draft_sts, dim=1).contiguous(), toks_v_d0.contiguous()
        vgm, vgi, vgs = ops.run_uop(
          GK.cdna_verify_draft_p1(V, c.vocab_size, 256),
          (UOp.alloc((V, 256), dtypes.float32, device=dev0), UOp.alloc((V, 256), dtypes.int32, device=dev0),
           UOp.alloc((V, 256), dtypes.float32, device=dev0)), lg_vc, temp_d)
        t_st, t_arg = ops.run_uop(
          GK.cdna_verify_draft_p2(V, 256),
          (UOp.alloc((V, 2), dtypes.float32, device=dev0), UOp.alloc((V,), dtypes.int32, device=dev0)), vgm, vgi, vgs, temp_d)
        rg_v, rg_i = ops.run_uop(
          GK.cdna_verify_draft_res_p1(V, c.vocab_size, 256),
          (UOp.alloc((V, 256), dtypes.float32, device=dev0), UOp.alloc((V, 256), dtypes.int32, device=dev0)),
          lg_vc, lg_dc, t_st, d_stc, temp_d, rng_ctr)
        out_res, rng_next = ops.run_uop(
          GK.cdna_verify_draft_p3(V, c.vocab_size, 256),
          (UOp.alloc((1, V + 1), dtypes.int32, device=dev0), rng_ctr), t_arg, t_st, d_stc, rg_v, rg_i, lg_vc, lg_dc, toks_vc, temp_d)
        Tensor.realize(out_res, rng_next, h_v)
      else:
        out_res = _verify_draft((lg_v / temp_d.maximum(1e-12)).contiguous(), Tensor.stack(*draft_probs, dim=1).contiguous(),
                                toks_v_d0, temp_d).cast(dtypes.int32).contiguous()
        Tensor.realize(out_res, h_v)
      n_acc_d0 = out_res[:, V:V + 1].contiguous()
      n_acc = n_acc_d0.shard(dev, None).contiguous() if isinstance(dev, tuple) else n_acc_d0
      sel_h = Tensor.arange(V, dtype=dtypes.int32).to(dev).reshape(1, V, 1).eq(n_acc.reshape(1, 1, 1))
      new_mtp_h = (h_v * sel_h.cast(h_v.dtype)).sum(1, keepdim=True).cast(mtp_h.dtype).contiguous()
      out_cpu = out_res.to(temperature.device)
      Tensor.realize(mtp_h.assign(new_mtp_h), out_cpu)
      return out_cpu

    spec_jit = TinyJit(_spec_step)

  def _make_jit(cs:int):
    fn: Callable = _step
    return TinyJit(fn) if cs == 1 else TinyJit(fn, prune=True)

  jits = {1: _make_jit(1), **{cs: _make_jit(cs) for cs in cs_list}}
  return LLMRunner(jits, weights, c.max_context, caches=caches, spec_jit=spec_jit, n_draft=n_draft, vocab_size=c.vocab_size)
