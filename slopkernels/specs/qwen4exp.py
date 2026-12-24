from __future__ import annotations
from dataclasses import dataclass
import functools, itertools, math
from tinygrad import Tensor, dtypes
from slopkernels.specs.ops import apply_rope, causal_sdpa, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class Qwen4ExpConfig:
  n_blk: int
  dim: int
  hidden_dim: int
  shared_expert_dim: int
  num_experts: int
  num_experts_per_tok: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  rope_dim: int
  rope_theta: float
  vocab_size: int
  padded_vocab_size: int
  max_context: int
  norm_eps: float
  ssm_layers: tuple[bool, ...]
  conv_kernel: int
  num_k_heads: int
  head_k_dim: int
  num_v_heads: int
  head_v_dim: int
  hc_count: int
  hc_low_rank: int
  indexer_n_heads: int
  indexer_head_dim: int
  indexer_top_k: int
  indexer_kpool: int
  ple_layers: tuple[int, ...]
  ple_head_dim: int
  ple_multipliers: tuple[int, ...]
  ple_vocab_sizes: tuple[int, ...]
  ple_pad: int
  ple_conv_kernel: int

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, ple_head_dim:int=0) -> Qwen4ExpConfig:
    a, n_blk = "qwen4exp", kv["qwen4exp.block_count"] - kv.get("qwen4exp.nextn_predict_layers", 0)
    dim, n_heads = kv[f"{a}.embedding_length"], kv[f"{a}.attention.head_count"]
    n_kv_heads = kv[f"{a}.attention.head_count_kv"]
    head_dim = kv.get(f"{a}.attention.key_length", dim // n_heads)
    ctx = kv[f"{a}.context_length"]
    ssm_layers = (tuple(bool(x) for x in kv[f"{a}.attention.recurrent_layers"][:n_blk]) if f"{a}.attention.recurrent_layers" in kv else
                  tuple((i + 1) % kv[f"{a}.full_attention_interval"] != 0 for i in range(n_blk)))
    num_v_heads = kv[f"{a}.ssm.time_step_rank"]
    kpool = max(kv[f"{a}.attention.compress_ratios"])
    ple_layers = tuple(kv.get(f"{a}.ple.layers", ()))
    ple_hd = ple_head_dim or kv.get(f"{a}.embedding_length_per_layer_input", 0)
    return Qwen4ExpConfig(
      n_blk=n_blk, dim=dim, hidden_dim=kv[f"{a}.expert_feed_forward_length"],
      shared_expert_dim=kv[f"{a}.expert_shared_feed_forward_length"],
      num_experts=kv[f"{a}.expert_count"], num_experts_per_tok=kv[f"{a}.expert_used_count"],
      n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
      rope_dim=kv.get(f"{a}.rope.dimension_count", head_dim), rope_theta=kv.get(f"{a}.rope.freq_base", 10000.0),
      vocab_size=kv.get(f"{a}.vocab_size", len(kv.get("tokenizer.ggml.tokens", ())) or int(weights["token_embd.weight"].shape[0])),
      padded_vocab_size=int(weights["token_embd.weight"].shape[0]),
      max_context=min(max_context, ctx) if max_context is not None else ctx,
      norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6), ssm_layers=ssm_layers,
      conv_kernel=kv[f"{a}.ssm.conv_kernel"], num_k_heads=kv[f"{a}.ssm.group_count"], head_k_dim=kv[f"{a}.ssm.state_size"],
      num_v_heads=num_v_heads, head_v_dim=kv[f"{a}.ssm.inner_size"] // num_v_heads,
      hc_count=kv[f"{a}.hyper_connection.count"], hc_low_rank=kv[f"{a}.hyper_connection.low_rank"],
      indexer_n_heads=kv[f"{a}.attention.indexer.head_count"], indexer_head_dim=kv[f"{a}.attention.indexer.key_length"],
      indexer_top_k=kv[f"{a}.attention.indexer.top_k"] * kv.get(f"{a}.attention.indexer.block_size", 1), indexer_kpool=kpool,
      ple_layers=ple_layers, ple_head_dim=ple_hd,
      ple_multipliers=tuple(kv.get(f"{a}.ple.layer_multipliers", ())),
      ple_vocab_sizes=tuple(kv.get(f"{a}.ple.head_vocab_sizes", ())),
      ple_pad=kv.get(f"{a}.ple.eos_token_id", 0), ple_conv_kernel=kv.get(f"{a}.ple.conv_kernel", 0),
    )

def ple_hash_ids(tokens:list[int], start_pos:int, n_toks:int, c:Qwen4ExpConfig, layer_idx:int=0) -> list[list[int]]:
  n_l = len(c.ple_layers)
  m_per, h_per = len(c.ple_multipliers) // n_l, len(c.ple_vocab_sizes) // n_l
  mults = c.ple_multipliers[layer_idx * m_per:(layer_idx + 1) * m_per]
  vs = c.ple_vocab_sizes[layer_idx * h_per:(layer_idx + 1) * h_per]
  offsets = tuple(itertools.accumulate(vs, initial=sum(c.ple_vocab_sizes[:layer_idx * h_per])))[:-1]
  n, pad, m0 = len(mults), c.ple_pad, mults[0]
  h_idx = tuple(j * (n - 1) // len(vs) for j in range(len(vs)))
  pad_m = tuple(pad * m for m in mults)
  last_pad = next((q for q in range(start_pos - 1, max(-1, start_pos - n), -1) if tokens[q] == pad), -1)
  ids = []
  for p in range(start_pos, start_pos + n_toks):
    h, hs = tokens[p] * m0, []
    for i in range(1, n):
      h ^= tokens[p - i] * mults[i] if p - i > last_pad else pad_m[i]
      hs.append(h)
    if tokens[p] == pad: last_pad = p
    ids.append([hs[hi] % v + o for hi, v, o in zip(h_idx, vs, offsets)])
  return ids

def _grouped_rmsnorm(x:Tensor, w:Tensor, eps:float) -> Tensor:
  return rmsnorm(x, None, eps) * w.float().reshape(x.shape[-2:])

def _qsa_mask(h:Tensor, w:dict[str, Tensor], p:str, c:Qwen4ExpConfig, freqs:Tensor) -> Tensor:
  B, T, _ = h.shape
  kp, top_p = c.indexer_kpool, c.indexer_top_k // c.indexer_kpool
  n_pad = ((T + kp - 1) // kp) * kp
  k_raw = linear(h, w[p+"indexer.k_proj.weight"]).float()
  if n_pad > T: k_raw = k_raw.pad(((0, 0), (0, n_pad - T), (0, 0)))
  k_p = rmsnorm(k_raw.reshape(B, -1, kp, c.indexer_head_dim).mean(2), w[p+"indexer.k_norm.weight"], c.norm_eps)
  k_p = apply_rope(k_p.unsqueeze(1), freqs[:n_pad:kp], interleaved=False).squeeze(1)
  iq = rmsnorm(linear(h, w[p+"indexer.q_proj.weight"]).reshape(B, T, c.indexer_n_heads, c.indexer_head_dim),
               w[p+"indexer.q_norm.weight"], c.norm_eps)
  iq = apply_rope(iq.transpose(1, 2), freqs[:T], interleaved=False).transpose(1, 2)
  scores = ((iq @ k_p.transpose(-1, -2).unsqueeze(1)).relu() * (c.indexer_head_dim ** -0.5)).sum(2).unsqueeze(1)
  q_pos = Tensor.arange(T).to(h.device).reshape(1, 1, T, 1)
  k_pos = Tensor.arange(T).to(h.device)
  scores = ((Tensor.arange(scores.shape[-1]).to(h.device) + 1) * kp <= q_pos + 1).where(scores, -math.inf)
  if int(scores.shape[-1]) > top_p: picked = scores.zeros_like(dtype=dtypes.bool).scatter(-1, scores.topk(top_p)[1], True)
  else: picked = scores.ones_like(dtype=dtypes.bool)
  picked = picked.repeat_interleave(kp, dim=-1)[..., :T]
  return ((picked | (k_pos >= (q_pos + 1) // kp * kp)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(h.dtype)

def qwen4exp_spec(tokens:Tensor, w:dict[str, Tensor], c:Qwen4ExpConfig, ple_table:Tensor|None=None) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  dev = w["token_embd.weight"].device
  tok_list = [int(v) for v in tokens.flatten().numpy()] if ple_table is not None else []
  x = w["token_embd.weight"][tokens.to(dev)].float().unsqueeze(2).expand(B, T, c.hc_count, c.dim).contiguous()
  freqs = rope_freqs(c.rope_dim, max(T, c.max_context), c.rope_theta, dev)
  q_dim, v_dim = c.num_k_heads * c.head_k_dim, c.num_v_heads * c.head_v_dim
  c_qkv = 2 * q_dim + v_dim
  for i in range(c.n_blk):
    p = f"blk.{i}."
    if ple_table is not None and i in c.ple_layers:
      assert B == 1
      ids = ple_hash_ids(tok_list, 0, T, c, c.ple_layers.index(i))
      emb = ple_table[Tensor(ids, dtype=dtypes.int32).to(ple_table.device)].to(dev).reshape(1, T, -1).float()
      pk, pv = linear(emb, w[p+"ple_key.weight"]).reshape(1, T, c.hc_count, c.dim), linear(emb, w[p+"ple_value.weight"])
      kq = _grouped_rmsnorm(pk, w[p+"ple_norm_key.weight"], c.norm_eps) * _grouped_rmsnorm(x, w[p+"ple_norm_query.weight"], c.norm_eps)
      s = kq.sum(-1, keepdim=True) * (c.dim ** -0.5)
      gated = pv.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
      nc = _grouped_rmsnorm(gated, w[p+"ple_norm_conv.weight"], c.norm_eps).flatten(2)
      dil = len(c.ple_multipliers) // len(c.ple_layers)
      hist = (c.ple_conv_kernel - 1) * dil
      win = Tensor.zeros(1, hist, c.hc_count * c.dim, device=dev).cat(nc, dim=1)
      cw = w[p+"ple_conv1d.weight"].float()
      conv = functools.reduce(lambda a, b: a + b, (win[:, d * dil:d * dil + T] * cw[..., d] for d in range(c.ple_conv_kernel))).silu()
      x = x + gated + conv.reshape(1, T, c.hc_count, c.dim)

    xn = _grouped_rmsnorm(x, w[p+"hc_attn_norm.weight"], c.norm_eps).flatten(2)
    if p + "hc_attn_down_inject.weight" in w:
      down, inject = (linear(xn, w[p+"hc_attn_down_inject.weight"]) / c.hc_count).split([c.hc_low_rank, c.hc_count], dim=-1)
    else:
      down, inject = linear(xn, w[p+"hc_attn_down.weight"]) / c.hc_count, linear(xn, w[p+"hc_attn_inject.weight"]) / c.hc_count
    h = (linear(down.silu(), w[p+"hc_attn_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)

    if c.ssm_layers[i]:
      if p + "attn_qkv_gate.weight" in w: qkv, out_gate = linear(h, w[p+"attn_qkv_gate.weight"]).split([c_qkv, v_dim], dim=-1)
      else: qkv, out_gate = linear(h, w[p+"attn_qkv.weight"]), linear(h, w[p+"attn_gate.weight"])
      out_gate = out_gate.reshape(B, T, c.num_v_heads, c.head_v_dim)
      if p + "ssm_beta_alpha.weight" in w: beta, alpha = linear(h, w[p+"ssm_beta_alpha.weight"]).chunk(2, dim=-1)
      else: beta, alpha = linear(h, w[p+"ssm_beta.weight"]), linear(h, w[p+"ssm_alpha.weight"])
      beta = beta.sigmoid().reshape(B, T, c.num_v_heads).transpose(1, 2).float()
      alpha = ((alpha.float() + w[p+"ssm_dt.bias"].float()).softplus() * w[p+"ssm_a"].float()).exp()
      alpha = alpha.reshape(B, T, c.num_v_heads, 1).transpose(1, 2)
      win = Tensor.zeros(B, c.conv_kernel - 1, qkv.shape[-1], dtype=qkv.dtype, device=dev).cat(qkv, dim=1)
      cw = w[p+"ssm_conv1d.weight"].flatten(1).float()
      conv = functools.reduce(lambda a, b: a + b, (win[:, d:d + T] * cw[..., d] for d in range(c.conv_kernel))).silu()
      q, k, v = conv.split([q_dim, q_dim, v_dim], dim=-1)
      q, k = (z.reshape(B, T, c.num_k_heads, c.head_k_dim) for z in (q, k))
      q, k = ((z / (z.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat(1, 1, c.num_v_heads // c.num_k_heads, 1).transpose(1, 2)
              for z in (q, k))
      q, v = q * c.head_k_dim**-0.5, v.reshape(B, T, c.num_v_heads, c.head_v_dim).transpose(1, 2).float()
      state, outs = Tensor.zeros(B, c.num_v_heads, c.head_v_dim, c.head_k_dim, device=dev), []
      for t in range(T):
        s1 = state * alpha[:, :, t:t + 1, :]
        kt, qt, vt, bt = k[:, :, t:t + 1, :], q[:, :, t:t + 1, :], v[:, :, t, :, None], beta[:, :, t, None, None]
        state = s1 + ((vt - (s1 * kt).sum(-1, keepdim=True)) * bt) * kt
        outs.append((state * qt).sum(-1))
      core = Tensor.stack(*outs, dim=1)
      z = rmsnorm(core, w[p+"ssm_norm.weight"], c.norm_eps) * out_gate.sigmoid()
      sub = linear(z.reshape(B, T, v_dim), w[p+"ssm_out.weight"])
    else:
      qg = linear(h, w[p+"attn_q.weight"]).reshape(B, T, c.n_heads, 2, c.head_dim)
      q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(B, T, c.n_heads * c.head_dim)
      k = linear(h, w[p+"attn_k.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      v = linear(h, w[p+"attn_v.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      q, k = rmsnorm(q, w[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, w[p+"attn_k_norm.weight"], c.norm_eps)
      q, k = apply_rope(q, freqs[:T], interleaved=False), apply_rope(k, freqs[:T], interleaved=False)
      if c.max_context > c.indexer_top_k:
        mask = _qsa_mask(h, w, p, c, freqs).repeat_interleave(c.n_heads, dim=1)
        attn = q.scaled_dot_product_attention(k, v, attn_mask=mask, enable_gqa=True)
      else:
        attn = causal_sdpa(q, k, v)
      sub = linear(attn.transpose(1, 2).reshape(B, T, -1) * gate.sigmoid(), w[p+"attn_output.weight"])
    x = x + sub.unsqueeze(2) * inject.sigmoid().unsqueeze(-1) * 2

    xn = _grouped_rmsnorm(x, w[p+"hc_ffn_norm.weight"], c.norm_eps).flatten(2)
    if p + "hc_ffn_down_inject.weight" in w:
      down, inject = (linear(xn, w[p+"hc_ffn_down_inject.weight"]) / c.hc_count).split([c.hc_low_rank, c.hc_count], dim=-1)
    else:
      down, inject = linear(xn, w[p+"hc_ffn_down.weight"]) / c.hc_count, linear(xn, w[p+"hc_ffn_inject.weight"]) / c.hc_count
    h = (linear(down.silu(), w[p+"hc_ffn_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)

    r_logits = linear(h, w[p+"ffn_gate_inp.weight"]).float()
    _, sel = r_logits.topk(c.num_experts_per_tok)
    probs = r_logits.gather(-1, sel).softmax(-1)
    h_exp = h.unsqueeze(2).unsqueeze(-2)
    gate_e = (h_exp @ w[p+"ffn_gate_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    up_e = (h_exp @ w[p+"ffn_up_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    mid_e = (gate_e.silu() * up_e).unsqueeze(-2)
    down_e = (mid_e @ w[p+"ffn_down_exps.weight"][sel].transpose(-1, -2)).squeeze(-2)
    routed = (down_e * probs.unsqueeze(-1)).sum(-2)
    shexp = linear(linear(h, w[p+"ffn_gate_shexp.weight"]).silu() * linear(h, w[p+"ffn_up_shexp.weight"]), w[p+"ffn_down_shexp.weight"])
    shexp = shexp * (h * w[p+"ffn_gate_inp_shexp.weight"].float()).sum(-1, keepdim=True).sigmoid()
    x = x + (routed + shexp).unsqueeze(2) * inject.sigmoid().unsqueeze(-1) * 2

  xn = _grouped_rmsnorm(x, w["output_hc_norm.weight"], c.norm_eps).flatten(2)
  down = linear(xn, w["output_hc_down.weight"]) / c.hc_count
  h_out = (linear(down.silu(), w["output_hc_up.weight"]).sigmoid() * xn).reshape(B, T, c.hc_count, c.dim).mean(2)
  return finalize_logits(linear(h_out, w["output.weight"]), c.vocab_size)
