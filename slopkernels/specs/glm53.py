from __future__ import annotations
from dataclasses import dataclass
import math
from tinygrad import Tensor, dtypes
from slopkernels.specs.ops import apply_rope, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class Glm53Config:
  n_blk: int
  dim: int
  dense_hidden_dim: int
  hidden_dim: int
  leading_dense: int
  n_heads: int
  q_lora_rank: int
  kv_lora_rank: int
  qk_nope_head_dim: int
  qk_rope_head_dim: int
  v_head_dim: int
  rope_theta: float
  rope_interleave: bool
  norm_eps: float
  vocab_size: int
  max_context: int
  num_experts: int
  num_experts_per_tok: int
  shared_expert_dim: int
  norm_topk_prob: bool
  routed_scaling_factor: float
  scoring_func: str
  indexer_n_heads: int
  indexer_head_dim: int
  indexer_top_k: int
  indexer_rope_interleave: bool
  indexer_types: tuple[str, ...]
  block_size: tuple[int, int]

  @property
  def head_dim(self) -> int: return self.qk_nope_head_dim + self.qk_rope_head_dim

  @staticmethod
  def from_kv(cfg:dict, max_context:int|None=None) -> Glm53Config:
    n_blk = int(cfg["num_hidden_layers"])
    ctx = int(cfg["max_position_embeddings"])
    hidden_dim = int(cfg["moe_intermediate_size"])
    qcfg = cfg.get("quantization_config") or {}
    bs = tuple(int(x) for x in qcfg.get("weight_block_size", (128, 128)))
    return Glm53Config(
      n_blk=n_blk, dim=int(cfg["hidden_size"]), dense_hidden_dim=int(cfg["intermediate_size"]),
      hidden_dim=hidden_dim, leading_dense=int(cfg["first_k_dense_replace"]),
      n_heads=int(cfg["num_attention_heads"]), q_lora_rank=int(cfg["q_lora_rank"]), kv_lora_rank=int(cfg["kv_lora_rank"]),
      qk_nope_head_dim=int(cfg["qk_nope_head_dim"]), qk_rope_head_dim=int(cfg["qk_rope_head_dim"]),
      v_head_dim=int(cfg["v_head_dim"]), rope_theta=float(cfg["rope_parameters"]["rope_theta"]),
      rope_interleave=bool(cfg.get("rope_interleave", True)), norm_eps=float(cfg["rms_norm_eps"]),
      vocab_size=int(cfg["vocab_size"]), max_context=min(max_context, ctx) if max_context is not None else ctx,
      num_experts=int(cfg["n_routed_experts"]), num_experts_per_tok=int(cfg["num_experts_per_tok"]),
      shared_expert_dim=int(cfg.get("n_shared_experts", 0)) * hidden_dim,
      norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
      routed_scaling_factor=float(cfg.get("routed_scaling_factor", 1.0)),
      scoring_func=str(cfg.get("scoring_func", "sigmoid")),
      indexer_n_heads=int(cfg["index_n_heads"]), indexer_head_dim=int(cfg["index_head_dim"]),
      indexer_top_k=int(cfg["index_topk"]), indexer_rope_interleave=bool(cfg.get("indexer_rope_interleave", True)),
      indexer_types=tuple(str(t) for t in cfg["indexer_types"][:n_blk]),
      block_size=(bs[0], bs[1]),
    )

def layernorm(x:Tensor, w:Tensor, b:Tensor, eps:float=1e-6) -> Tensor:
  xf = x.float()
  mean = xf.mean(-1, keepdim=True)
  var = (xf - mean).square().mean(-1, keepdim=True)
  return (xf - mean) * (var + eps).rsqrt() * w.float() + b.float()

def fp8_dequant(w:Tensor, scale:Tensor|None, block_size:tuple[int, int]) -> Tensor:
  if scale is None: return w.float()
  bn, bk = block_size
  n, k = int(w.shape[-2]), int(w.shape[-1])
  return w.float() * scale.float().repeat_interleave(bn, -2).repeat_interleave(bk, -1)[..., :n, :k]

def glm53_spec(tokens:Tensor, w:dict[str, Tensor], c:Glm53Config) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  dev = tokens.device
  freqs = rope_freqs(c.qk_rope_head_dim, max(T, c.max_context), c.rope_theta, device=dev)[:T]
  x = w["token_embd.weight"][tokens].float()
  q_pos = Tensor.arange(T).to(dev).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(T).to(dev).reshape(1, 1, 1, T)
  causal = (k_pos <= q_pos).where(0.0, -math.inf)

  def _lin(k:str, inp:Tensor) -> Tensor:
    return linear(inp, fp8_dequant(w[k], w.get(k + "_scale_inv"), c.block_size))

  idx_mask: Tensor|None = None
  for i in range(c.n_blk):
    p = f"blk.{i}."
    h = rmsnorm(x, w[p + "attn_norm.weight"], c.norm_eps)
    q_a_n = rmsnorm(_lin(p + "attn_q_a.weight", h), w[p + "attn_q_a_norm.weight"], c.norm_eps)
    if c.indexer_types[i] == "full" and c.max_context > c.indexer_top_k:
      ik = layernorm(_lin(p + "indexer.attn_k.weight", h), w[p + "indexer.k_norm.weight"], w[p + "indexer.k_norm.bias"], 1e-6)
      ik_r = apply_rope(ik[..., :c.qk_rope_head_dim].unsqueeze(1), freqs, c.indexer_rope_interleave).squeeze(1)
      ik = ik_r.cat(ik[..., c.qk_rope_head_dim:], dim=-1)
      iq = _lin(p + "indexer.attn_q_b.weight", q_a_n).reshape(B, T, c.indexer_n_heads, c.indexer_head_dim)
      iq = apply_rope(iq.transpose(1, 2), freqs, c.indexer_rope_interleave).transpose(1, 2)
      scores = (iq @ ik.transpose(-1, -2).unsqueeze(1)).relu()
      proj = _lin(p + "indexer.proj.weight", h) * ((c.indexer_n_heads * c.indexer_head_dim) ** -0.5)
      scores = (scores * proj.unsqueeze(-1)).sum(2).unsqueeze(1)
      scores = (k_pos <= q_pos).where(scores, -math.inf)
      k_sel = min(c.indexer_top_k, T)
      idx = scores.topk(k_sel)[1]
      picked = (idx.unsqueeze(-1) == Tensor.arange(T, dtype=dtypes.int32).to(dev)).any(-2)
      idx_mask = (picked & (k_pos <= q_pos)).where(0.0, -math.inf)
    elif c.max_context <= c.indexer_top_k:
      idx_mask = None

    q = _lin(p + "attn_q_b.weight", q_a_n).reshape(B, T, c.n_heads, c.head_dim).transpose(1, 2)
    q_nope, q_rope = q[..., :c.qk_nope_head_dim], apply_rope(q[..., c.qk_nope_head_dim:], freqs, c.rope_interleave)
    kv_bw = fp8_dequant(w[p + "attn_k_b.weight"], w.get(p + "attn_k_b.weight_scale_inv"), c.block_size)
    kv_b = kv_bw.reshape(c.n_heads, c.qk_nope_head_dim + c.v_head_dim, c.kv_lora_rank)
    k_b, v_b = kv_b[:, :c.qk_nope_head_dim].transpose(1, 2), kv_b[:, c.qk_nope_head_dim:]
    q_full = (q_nope @ k_b.transpose(-1, -2)).cat(q_rope, dim=-1)

    kv_a = _lin(p + "attn_kv_a_mqa.weight", h)
    c_kv = rmsnorm(kv_a[..., :c.kv_lora_rank], w[p + "attn_kv_a_norm.weight"], c.norm_eps)
    k_rope = apply_rope(kv_a[..., c.kv_lora_rank:].reshape(B, T, 1, c.qk_rope_head_dim).transpose(1, 2), freqs, c.rope_interleave)
    k_full = c_kv.reshape(B, 1, T, c.kv_lora_rank).cat(k_rope, dim=-1)
    attn = q_full @ k_full.transpose(-1, -2) * (c.head_dim ** -0.5)
    attn = (attn + (idx_mask if idx_mask is not None else causal)).softmax(-1)
    o = (attn @ k_full[..., :c.kv_lora_rank]) @ v_b.transpose(-1, -2)
    x = x + _lin(p + "attn_output.weight", o.transpose(1, 2).reshape(B, T, -1))

    h = rmsnorm(x, w[p + "ffn_norm.weight"], c.norm_eps)
    if i < c.leading_dense:
      ffn = _lin(p + "ffn_down.weight", _lin(p + "ffn_gate.weight", h).silu() * _lin(p + "ffn_up.weight", h))
    else:
      logits = _lin(p + "ffn_gate_inp.weight", h)
      scores = logits.sigmoid() if c.scoring_func == "sigmoid" else logits.softmax(-1)
      route = scores + w[p + "exp_probs_b.bias"].float() if (p + "exp_probs_b.bias") in w else scores
      sel = route.topk(c.num_experts_per_tok)[1]
      probs = scores.gather(-1, sel)
      if c.norm_topk_prob: probs = probs / probs.sum(-1, keepdim=True)
      probs = probs * c.routed_scaling_factor
      gw = fp8_dequant(w[p + "ffn_gate_exps.weight"], w.get(p + "ffn_gate_exps.weight_scale_inv"), c.block_size)
      uw = fp8_dequant(w[p + "ffn_up_exps.weight"], w.get(p + "ffn_up_exps.weight_scale_inv"), c.block_size)
      dw = fp8_dequant(w[p + "ffn_down_exps.weight"], w.get(p + "ffn_down_exps.weight_scale_inv"), c.block_size)
      he = h.unsqueeze(2).unsqueeze(-2)
      ge = (he @ gw[sel].transpose(-1, -2)).squeeze(-2)
      ue = (he @ uw[sel].transpose(-1, -2)).squeeze(-2)
      xd = ((ge.silu() * ue).unsqueeze(-2) @ dw[sel].transpose(-1, -2)).squeeze(-2)
      ffn = (xd * probs.unsqueeze(-1)).sum(-2)
      if c.shared_expert_dim > 0:
        ffn = ffn + _lin(p + "ffn_down_shexp.weight", _lin(p + "ffn_gate_shexp.weight", h).silu() * _lin(p + "ffn_up_shexp.weight", h))
    x = x + ffn
  return finalize_logits(_lin("output.weight", rmsnorm(x, w["output_norm.weight"], c.norm_eps)), c.vocab_size)
