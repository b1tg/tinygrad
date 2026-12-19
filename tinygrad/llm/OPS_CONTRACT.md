# `tinygrad/llm/ops.py` Contract Specification

> **Branch purpose**: Local interface-locking blueprint based on `master` (`d8d52bcd1`).
> Upstream PRs to `tinygrad/tinygrad` must **not** land empty stubs; instead, each upstream PR lands 1–2 Ops together with real backend kernels and benchmarks, copying the exact signatures and call sites defined here so `tinygrad/llm/model.py` never needs churn or redesign.

---

## 1. Design Rules (Non-Negotiable)

1. **`model.py` is the readable reference (Source of Truth)**:
   - Every Op hook in `model.py` is a short `if (out := ops.xxx(...)) is not None: return out` (or `if ops.xxx(...): return`) guard placed directly in front of the pure-tinygrad reference implementation.
   - Reference code is optimized for readability, not speed. Do not distort reference code to accommodate backend layouts.
2. **Strict `None` / `False` fallback & side-effect safety**:
   - Returning `None` (or `False` for `ple_write_rows`) means "unsupported on this target/shape/config; run reference".
   - If an Op returns `None` / `False`, it **must not** mutate any cache/host buffer (`cache_kv`, `table`) and **must not** invoke effectful callbacks (`attend_fn`, `ffn_fn`, `q_fn`, `kv_fn`).
3. **Zero core framework edits & zero circular imports**:
   - `ops.py` must never import `model.py`. Structured module arguments use read-only `@property` `Protocol`s (`_HCProtocol`, `_RMSNormProtocol`, `_PLEConfigProtocol`).
   - Quantization eligibility (`use_custom_quant`, `set_quantized`, `scale`, `bias`, FP8 exclusion) is encapsulated in `Linear._quant_packed()` and `ExpertWeights._quant_packed()`—never scattered across `model.py` or reflected via `getattr(...)` chains inside `ops.py`.
4. **Symbolic length via `Tensor.shape` / `Tensor.max_shape` only**:
   - Ops read valid token count from `x.shape` (static `int` or symbolic `UOp`) and padded static capacity from `x.max_shape`.
   - **Forbidden**: global context managers (`valid_tokens_ctx`), ad-hoc contiguity predicates (`ops.is_contig`), or leaky per-kernel hooks (`hc_post_mix`).

---

## 2. Ops Inventory

### A. Existing `master` Ops (Backend Upgrades — `0` or minimal `model.py` changes)

| Op | Signature | `model.py` Call Site | Upgrade Path Behind Stable Boundary |
|---|---|---|---|
| `linear_quant` | `(packed, x, ggml_type, *, in_features, out_features, groups=1, shard_axis=None, bias=None) -> Tensor\|None` | `Linear._forward` | CDNA FP8 MFMA GEMM (`Q5_K`/`Q6_K`/`Q8_0` + Split-K), pipelined FP16 GEMM, grouped zero-permute (`rmg`), Wave64 GEMV row-preload & `steps=1`. **0 `model.py` edits.** |
| `linear_dense` | `(weight, x, *, bias=None) -> Tensor\|None` | `Linear._forward` | CDNA FP16 dense GEMM for `tokens >= 16` prefill. **0 `model.py` edits.** |
| `compressed_attn` | `(q_b, kw, kp, mask, sinks, freqs, pos, *, sw, ratio, rope_dim) -> Tensor\|None` | `CompressedAttentionBlock._attention` | Extend `master` decode-only kernel to 4D prefill (`T >= 1`, static or symbolic) + register `bpermute` / 8-half loads. `_attend` pre-slices 2-row `int32` masks to `[:k_sel]` so both `compressed_attn` and the reference `_idx_to_mask` fallback receive exact width `k_sel` (**0 signature change**). |

*(Note: `Compressor` has 0 custom Ops and requires 0 changes.)*

---

### B. Standardized New Ops (8 Ops)

#### 1. `indexer_topk` — Sparse Indexer Scoring, Candidate Filter/Produce & Top-K
- **Call site**: `Indexer.__call__`
- **Signature**:
  ```python
  def indexer_topk(iq:Tensor, index_k:Tensor, w_proj:Tensor, pos:int|UOp, *, ratio:int, k_sel:int,
                   prev_mask:Tensor|None=None, cand_top_k:int=0, cand_bs:int=0, produce_cand:bool=False) -> Tensor|None
  ```
- **Contract**:
  - `iq`: `(B, T, H, D)` roped indexer query; `index_k`: `(B, P, D)` roped pool keys; `w_proj`: `(B, T, H)`.
  - Computes `scores[b, t, p] = sum_h(relu(dot(iq[b, t, h], index_k[b, p])) * w_proj[b, t, h])`, masked to `-inf` whenever `(p + 1) * ratio > pos + t + 1` or outside `prev_mask[:, 1:]` candidate blocks (when consuming).
  - Returns `int32` indices (`-1` for invalid/padded slots, deterministic lower-index tie-break):
    - `(B, 1, T, k_sel)` when neither producing nor forwarding candidates (or `ceildiv(P, cand_bs) <= cand_top_k`);
    - `(B, 2, T, max(k_sel, cand_top_k))` where row `0[:, :k_sel]` = top-`k_sel` pool indices and row `1[:, :cand_top_k]` = candidate block indices (when producing, current block `((pos + t + 1) // ratio - 1) // cand_bs` is forced to `+inf`).
  - **Interoperability**: `Indexer.__call__` reference decodes `int32` `prev_mask[:, 1:]` via `_idx_to_mask` (asserting `self.cand_cfg is not None` so misconfigured candidate consumers fail loud instead of silently dropping filtering), and `CompressedAttentionBlock._attend` pre-slices 2-row `int32` masks to `mask[:, :1, :, :k_sel]` before calling `_attention` (assuming any layer receiving a 2-row `int32` mask owns `self.indexer` or shares a `kv_source` owning `indexer`), so both `ops.compressed_attn` and the reference `_idx_to_mask` fallback receive exact width `k_sel`. `_attend` also clones returned `int32` masks for `@function(precompile=True)` assign-graph safety.
  - Once landed upstream, `master`'s decode-only `ops.topk_indices` shortcut inside `Indexer.__call__` becomes redundant and can be removed in that PR.

#### 2. `qkv_norm_rope_cache` — Fused Q/KV Projection, RMSNorm, RoPE & SWA Cache Update
- **Call site**: `CompressedAttentionBlock._attend`
- **Signature**:
  ```python
  def qkv_norm_rope_cache(x:Tensor, q_fn:Callable[[Tensor], Tensor], q_nw:Tensor|None,
                          kv_fn:Callable[[Tensor], Tensor], kv_nw:Tensor|None,
                          freqs:Tensor, cache_kv:Tensor, pos:int|UOp, *, rope_dim:int,
                          q_eps:float, kv_eps:float, ring:int=0,
                          q_quant:tuple[Tensor, int]|None=None,
                          kv_quant:tuple[Tensor, int]|None=None) -> tuple[Tensor, Tensor]|None
  ```
- **Contract**:
  - `q_a = rmsnorm(q_fn(x), q_nw, q_eps)` of shape `(B, T, D_q)`.
  - `kv = apply_rope(rmsnorm(kv_fn(x), kv_nw, kv_eps).unsqueeze(1), freqs[pos:pos+T], interleaved=True, last=True).squeeze(1)`.
  - `kw = _update_cache(cache_kv, kv, (pos,), dim=1, ring=ring)` (mutates `cache_kv` in place and returns `Tensor(cache_kv.uop.after(store))`).
  - `q_quant` / `kv_quant` carry optional `(packed, ggml_type)` from `Linear._quant_packed()`, allowing decode dual-GEMV fusion (`cdna_qgemv_dual`) without inspecting `Linear` internals.
  - Must return `None` **before** mutating `cache_kv` or invoking `q_fn`/`kv_fn` when unsupported.

#### 3. `moe_topk` — MoE Router Gating, Bias, Grouping & Top-K Selection
- **Call site**: `FFNBlock._feed_forward`
- **Signature**:
  ```python
  def moe_topk(logits:Tensor, bias:Tensor|None, *, gating:int, normalize_topk:bool, k:int, scale:float,
               n_groups:int=0, topk_groups:int=0) -> tuple[Tensor, Tensor]|None
  ```
- **Contract**:
  - `logits`: `(..., E)`, `bias`: `(E,)` or `None` (additive for top-k routing selection only, **not** added to `probs`).
  - `gating`: `int(ExpertGating)` (`1=SOFTMAX`, `2=SIGMOID`, `3=SOFTMAX_WEIGHT`, `4=SQRT_SOFTPLUS`).
  - When `n_groups > 1`, partitions experts into `n_groups` groups, scores each group by top-1 (if `bias is None`) or top-2 sum, and masks out all but top `topk_groups` groups before selecting top-`k` experts.
  - Returns `(probs, sel)` of shapes `(..., k)` (`float`, `int32`; lower-index tie-break matching `pairwise_topk`). Backends not supporting grouped routing simply return `None` when `n_groups > 1`.

#### 4. `gated_proj` — Fused Quantized Gate + Up Projection + SwiGLU Activation
- **Call site**: `FFNBlock._gated_proj` (shared by routed MoE experts, shared experts, and dense FFN)
- **Signature**:
  ```python
  def gated_proj(g_packed:Tensor, u_packed:Tensor, inp:Tensor, ggml_type:int, *, shape:tuple[int, ...],
                 sel:Tensor|None=None, alpha:float=1.0, limit:float=0.0, up_bias:float=0.0) -> Tensor|None
  ```
- **Contract**:
  - `shape`: `(out_f, in_f)` for `Linear` (`sel is None`), or `(E, out_f, in_f)` for `ExpertWeights` (`sel`: `(B, T, k)` int32, `-1` = masked slot -> 0).
  - Computes `gate * sigmoid(gate * alpha) * (up + up_bias)`, clamping `gate <= limit` and `up in [-limit, limit]` when `limit > 0`.
  - Returns `(..., out_f)` when `sel is None`, or `([ndev,] B, T, k, out_f)` when `sel` is provided (matching `ExpertWeights.__call__` EP layout).
  - Unifies decode (`cdna_qgemv_gu`) and prefill (`cdna_moe_mfma_gu`) behind one boundary.

#### 5. `expert_moe_down_reduce` — Fused MoE Down-Projection, Routing Reduce & Optional Add
- **Call site**: `FFNBlock._feed_forward`
- **Signature**:
  ```python
  def expert_moe_down_reduce(packed:Tensor, weight:Tensor, sel:Tensor, probs:Tensor, x:Tensor, ggml_type:int, *,
                             add:Tensor|None=None) -> Tensor|None
  ```
- **Contract**:
  - `weight`: `(E, out_f, in_f)` metadata view (shape, sharding axis, device); `sel`: `(B, T, k)` int32 (`-1` = masked -> 0); `probs`: `(B, T, k)`; `x`: `([ndev,] B, T, k, in_f)`; `add`: optional `(B, T, out_f)` (used for fused `+ shexp` when `expert_latent_dim == 0`).
  - Returns `(B, T, out_f)` equivalent to `sum_s(probs[..., s, None] * (x[..., s] @ W[sel[..., s]].T)) + (add or 0)` (summed across devices if EP-sharded).
  - Existing `ops.expert_moe` stays intact as the non-fused fallback inside `ExpertWeights.__call__`.

#### 6. `hc_block` — Full-Block Manifold HyperConnection & Pre-Norm Seam Fusion
- **Call site**: `FFNBlock.__call__`
- **Signature**:
  ```python
  def hc_block(x:Tensor, hc_attn:_HCProtocol, hc_ffn:_HCProtocol,
               attn_norm:_RMSNormProtocol, ffn_norm:_RMSNormProtocol,
               attend_fn:Callable[[Tensor], tuple[Tensor, Tensor|None]],
               ffn_fn:Callable[[Tensor], Tensor],
               pre:Tensor|None) -> tuple[Tensor, Tensor|None, Tensor|None]|None
  ```
- **Contract**:
  - Coarse seam boundary owning both `hc_attn` + `attn_norm` and `hc_ffn` + `ffn_norm` around `attend_fn` / `ffn_fn`.
  - Returns `(out, idx_mask, next_pre)` equivalent to running `hc_attn` around `attend_fn(attn_norm(h))` followed by `hc_ffn` around `ffn_fn(ffn_norm(h))` (carrying `pre_delayed` across sublayers/blocks).
  - All internal sub-stage kernels (`hc_fn_coeffs`, `hc_fn_p1_pre_norm`, `hc_pre_norm`, `hc_post_p2`, `hc_post_mix`) stay private inside `ops.py`; `HyperConnection.__call__` needs no extra hooks beyond existing `hc_coeffs`.
  - **Critical**: Must return `None` **before** calling `attend_fn` or `ffn_fn` if unsupported.

#### 7. `ple_gate` — Fused PLE RMSNorm & Gated Modulation
- **Call site**: `PLELayer.__call__` (non-conv path)
- **Signature**:
  ```python
  def ple_gate(x:Tensor, kv:Tensor, gate:Tensor, *, eps:float) -> Tensor|None
  ```
- **Contract**:
  - `x`: `(B, T, count, D)`, `kv`: `(B, T, (count + 1) * D)` split into `k: (B, T, count, D)` and `v: (B, T, D)`, `gate`: `(count, D)`.
  - Returns `(B, T, count, D) = v.unsqueeze(2) * sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` where `s = sum_d(rmsnorm(k, eps) * gate * rmsnorm(x, eps)) / sqrt(D)`.

#### 8. `ple_write_rows` — Accelerated Host N-Gram Hash & GGUF Table Gather
- **Call site**: `PLELayer.write_rows`
- **Signature**:
  ```python
  def ple_write_rows(table:GGUFPackedTable, ple:_PLEConfigProtocol, tokens:list[int],
                     start_pos:int, n_toks:int, slots:int) -> bool
  ```
- **Contract**:
  - Writes `n_toks` slots starting at `start_pos` into `table.rows` (allocating `(slots, len(ple.vocab_sizes), table.row_bytes)` uint8 on CPU if absent; must **not** require adding new `__slots__` on `GGUFPackedTable`), byte-identical to `PLELayer.write_rows`.
  - Returns `True` if handled, or `False` without modifying `table`.

---

### C. Target Policy Hook (1 Hook)

#### `default_chunk_size` — Target-Specific Prefill Chunk Size Policy
- **Call site**: `model.py:_default_chunk_size`
- **Signature**:
  ```python
  def default_chunk_size(config:_ChunkConfigProtocol, dev:str|tuple[str, ...]|None) -> int|None
  ```
- **Contract**:
  - Returns a positive power-of-2 prefill `chunk_size` satisfying `1 <= chunk_size <= config.max_context` (e.g. `1024`/`2048` on CDNA when compressed-attention prefill & indexer kernels are active), or `None` to fall back to `model.py`.
  - Uses read-only `_ChunkConfigProtocol` (no `Any`, zero circular import with `model.py`) so `mypy` validates all config field accesses.
  - **Consolidation rule**: when implemented upstream, migrate the existing RDNA3/4 heuristics out of `model.py:_default_chunk_size` into `ops.default_chunk_size` as well so target chunk-size policy lives in one place (`model.py` keeps only `return ops.default_chunk_size(c, dev) or 32`).

---

## 3. Explicitly Excluded / Deferred Items

- **Rejected experimental hacks**: `valid_tokens_ctx` / `valid_tokens` / `use_padded_tail`, `ops.is_contig`, `ops.idx_to_mask` (duplicate of `model._idx_to_mask`), `ops.hc_post_mix` (subsumed by `hc_block`).
- **Separate non-Op PRs**: `ret_mask` graph output pruning in `FFNBlock.__call__`, GGUF load-time pre-materialization (`eager_gguf_prep`).
- **Stage 2 (Multi-GPU)**: `allreduce_q8_4g`, `shard_replicated`, `shexp_input` (to be standardized separately once single-GPU contracts are landed).

---

## 4. Recommended Upstream PR Sequence

1. **PR 1 — Compressed Attn Prefill & Indexer**: `indexer_topk` + `compressed_attn` prefill + `default_chunk_size` (already benchmarked: 128K prefill `15.1x`, decode `4.95x`).
2. **PR 2 — Linear Prefill & Decode Upgrades**: `linear_quant` (FP8 MFMA + Wave64 GEMV) + `linear_dense` (`cdna_dense_f16_gemm`) — **0 `model.py` diff**.
3. **PR 3 — MoE Suite**: `moe_topk` + `gated_proj` + `expert_moe_down_reduce` (or split into Router+GU / Down-Reduce).
4. **PR 4 — mHC Seam Fusion**: `hc_block`.
5. **PR 5 — QKV Dual-GEMV & PLE**: `qkv_norm_rope_cache`, `ple_gate`, `ple_write_rows`.
