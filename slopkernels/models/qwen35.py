from __future__ import annotations
import functools
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.models.helpers import embed, kv_update, make_lin, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.qwen35 import Qwen35Config

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = Qwen35Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: (v.float().contiguous() if v.uop.op is Ops.CAST and (v.ndim <= 1 or k.endswith("ssm_conv1d.weight")) else
                 v.contiguous() if v.uop.op is Ops.CAST and k.endswith(("ssm_alpha.weight", "ssm_beta.weight")) else v)
             for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch = 2 * qd + vd

  cs_list, flen, max_phys = prefill_sizes(
    c.max_context, chunk_sizes if chunk_sizes is not None else ((64, 256, 768) if c.max_context >= 1024 else None))

  _lin = make_lin(weights)
  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=None if isinstance(dev, tuple) else dev)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  if isinstance(dev, tuple): kvs = {i: kv.shard(dev, 2) for i, kv in kvs.items()}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  small_ws = [v for k, v in weights.items() if v.ndim <= 1 or k.endswith(("ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight"))]
  Tensor.realize(*kvs.values(), *conv_states.values(), *rec_states.values(), frq_t, *small_ws)

  def _res_norm(x:Tensor, sub:Tensor, w:Tensor, T:int|UOp, T_pad:int, last_only:bool=False) -> tuple[Tensor, Tensor]:
    if (rn := ops.res_norm(x, sub, w, c.norm_eps, T, out_f16=(T_pad > 1), last_only=last_only)) is not None: return rn
    x = x + sub
    h = rmsnorm(x[:, T - 1:T] if last_only and isinstance(T, UOp) else x[:, -1:] if last_only else x, w, c.norm_eps)
    return x, h.half().contiguous() if T_pad > 1 and not last_only else h

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], tokens.max_shape[1]
    symbolic, initial = isinstance(T, UOp), Tensor(start_pos).eq(0)
    tok_p = tokens.pad_to((1, T_pad)) if symbolic else tokens
    x = embed(weights["token_embd.weight"], tok_p.to(dev)).float()
    h = rmsnorm(x, weights["blk.0.attn_norm.weight"], c.norm_eps)
    if T_pad > 1: h = h.half().contiguous()
    for i in range(c.n_blk):
      p = f"blk.{i}."
      if c.ssm_layers[i]:
        qkv = _lin(p+"attn_qkv.weight", h)
        out_gate = _lin(p+"attn_gate.weight", h)
        ab = ops.gdn_ab(h, weights[p+"ssm_alpha.weight"], weights[p+"ssm_beta.weight"], weights[p+"ssm_dt.bias"], weights[p+"ssm_a"], T)
        if ab is not None: beta, alpha = ab
        else:
          beta = _lin(p+"ssm_beta.weight", h).sigmoid().reshape(1, T_pad, c.n_v_heads).transpose(1, 2).float()
          alpha = ((_lin(p+"ssm_alpha.weight", h).float() + weights[p+"ssm_dt.bias"].float()).softplus()
                   * weights[p+"ssm_a"].float()).reshape(1, T_pad, c.n_v_heads, 1).transpose(1, 2).exp()
        cs_t = conv_states[i]
        cqk = (ops.gdn_conv_qknorm(cs_t, qkv, weights[p+"ssm_conv1d.weight"], start_pos, T,
                                   n_k_heads=c.n_k_heads, n_v_heads=c.n_v_heads, head_dim=c.head_k_dim)
               if c.head_k_dim == c.head_v_dim else None)
        if cqk is not None:
          q, k, v = cqk
          rec_in = rec_states[i]
        else:
          window = initial.where(0, cs_t).cat(qkv.cast(cs_t.dtype), dim=1).contiguous()
          conv_store = cs_t.uop.store(window[:, T:T + c.conv_kernel - 1].uop)
          cw = weights[p+"ssm_conv1d.weight"].flatten(1)
          conv = functools.reduce(lambda a, b: a + b, (window[:, j:j + T_pad] * cw[:, j] for j in range(c.conv_kernel))).silu()
          qk, v = conv[:, :, :2 * qd], conv[:, :, 2 * qd:]
          qk = qk.reshape(1, T_pad, 2, c.n_k_heads, c.head_k_dim).rmsnorm(eps=1e-6 / c.head_k_dim) / c.head_k_dim**0.5
          q, k = (qk[:, :, 0] * c.head_k_dim**-0.5).transpose(1, 2), qk[:, :, 1].transpose(1, 2)
          v = v.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).transpose(1, 2)
          rec_in = Tensor(rec_states[i].uop.after(conv_store))
        core = unwrap(ops.gated_delta(q, k, v, beta, alpha, rec_in, start_pos, T))
        z = ops.gdn_norm_gate(core, out_gate, weights[p+"ssm_norm.weight"], c.norm_eps, T, out_f16=(T_pad > 1))
        if z is None:
          z = (rmsnorm(core.transpose(1, 2), weights[p+"ssm_norm.weight"], c.norm_eps)
               * out_gate.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).silu()).cast(dtypes.half if T_pad > 1 else x.dtype).contiguous()
        sub = _lin(p+"ssm_out.weight", z.reshape(1, T_pad, -1))
      else:
        qg = _lin(p+"attn_q.weight", h).reshape(1, T_pad, c.n_heads, 2, c.head_dim)
        q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(1, T_pad, c.n_heads * c.head_dim)
        k = _lin(p+"attn_k.weight", h).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
        v = _lin(p+"attn_v.weight", h).reshape(1, T_pad, n_kv, c.head_dim).transpose(1, 2)
        q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
        frq = frq_t[start_pos:start_pos + T_pad]
        q, k = apply_rope(q, frq, interleaved=False), apply_rope(k, frq, interleaved=False)
        ks, vs = (k[:, :, :T], v[:, :, :T]) if symbolic else (k, v)
        assigned_kv = kv_update(kvs[i].transpose(0, 1), Tensor.stack(ks, vs, dim=1), start_pos)
        attn = unwrap(ops.flash_attn(q[:, :, :T] if symbolic else q, assigned_kv, (start_pos,), sw=0, causal=True, ring=0))
        attn = attn.transpose(1, 2).reshape(1, T, -1)
        if symbolic: attn = attn.pad_to((1, T_pad, c.n_heads * c.head_dim))
        sub = _lin(p+"attn_output.weight", (attn * gate.sigmoid()).cast(dtypes.half if T_pad > 1 else x.dtype))
      x, h = _res_norm(x, sub, weights[p+"post_attention_norm.weight"], T, T_pad)
      ff = _lin(p+"ffn_down.weight", (_lin(p+"ffn_gate.weight", h).silu() * _lin(p+"ffn_up.weight", h)).cast(dtypes.half if T_pad > 1 else x.dtype))
      if i + 1 < c.n_blk: x, h = _res_norm(x, ff, weights[f"blk.{i+1}.attn_norm.weight"], T, T_pad)
      else: _, h = _res_norm(x, ff, weights["output_norm.weight"], T, T_pad, last_only=True)

    lg = _lin("output.weight", h)[:, 0].to(tokens.device)
    return sample(lg, temperature, c.vocab_size)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=any(c.ssm_layers))
