import itertools, math, unittest
from dataclasses import replace
from unittest import mock
import numpy as np
from tinygrad import Tensor, dtypes, function
from tinygrad.helpers import ceildiv
from tinygrad.llm import ops
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.model import (
  CompressedAttentionBlock, ExpertGating, HCConfig, IndexerCandsConfig, IndexerConfig,
  PLEConfig, PLELayer, TransformerBlock, TransformerConfig,
  _default_chunk_size, _idx_to_mask, _update_cache, apply_rope, gated_activation, pairwise_topk, topk_mask,
)

def _base_cfg(**kw) -> TransformerConfig:
  defaults = dict(num_blocks=1, dim=16, hidden_dim=32, n_heads=2, n_kv_heads=2, norm_eps=1e-5, vocab_size=64,
                  head_dim=8, rope_theta=10000.0, rope_dim=4, v_head_dim=8, max_context=32)
  defaults.update(kw)
  return TransformerConfig(**defaults)

class TestLLMOpsContract(unittest.TestCase):
  def setUp(self): Tensor.manual_seed(0)

  def test_stubs_fallback_without_side_effects(self):
    x = Tensor.randn(1, 2, 16)
    cache_kv = Tensor.zeros(1, 8, 8, dtype=dtypes.half).realize()
    freqs = Tensor.ones(16, 4)
    called = []
    def fail(*_a, **_kw):
      called.append(True)
      raise AssertionError("stub must return None before invoking callbacks")

    self.assertIsNone(ops.default_chunk_size(_base_cfg(), "CPU"))
    self.assertIsNone(ops.indexer_topk(Tensor.randn(1, 2, 2, 8), Tensor.randn(1, 8, 8), Tensor.randn(1, 2, 2), 0, ratio=2, k_sel=2))
    self.assertIsNone(ops.qkv_norm_rope_cache(x, fail, Tensor.ones(8), fail, Tensor.ones(8), freqs, cache_kv, 0,
                                              rope_dim=4, q_eps=1e-5, kv_eps=1e-5))
    self.assertIsNone(ops.moe_topk(Tensor.randn(1, 2, 4), None, gating=int(ExpertGating.SIGMOID), normalize_topk=True, k=2, scale=1.0))
    self.assertIsNone(ops.gated_proj(Tensor.zeros(16, dtype=dtypes.uint8), Tensor.zeros(16, dtype=dtypes.uint8), x, 8, shape=(32, 16)))
    self.assertIsNone(ops.expert_moe_down_reduce(Tensor.zeros(16, dtype=dtypes.uint8), Tensor.zeros(4, 16, 32),
                                                 Tensor.zeros(1, 2, 2, dtype=dtypes.int32), Tensor.ones(1, 2, 2), Tensor.randn(1, 2, 2, 32), 8))
    blk = TransformerBlock(_base_cfg(hc=HCConfig(count=4, sinkhorn_iters=2, eps=1e-4, pre_delayed=True)))
    self.assertIsNone(ops.hc_block(Tensor.randn(1, 2, 4, 16), blk.hc_attn, blk.hc_ffn, blk.attn_norm, blk.ffn_norm, fail, fail, None))
    self.assertIsNone(ops.ple_gate(Tensor.randn(1, 2, 4, 16), Tensor.randn(1, 2, 80), Tensor.ones(4, 16), eps=1e-5))

    raw = Tensor(np.arange(16 * 8, dtype=np.uint8)).realize()
    table = GGUFPackedTable((raw, (16, 8), 0))
    ple_cfg = PLEConfig(layers=(0,), head_dim=8, multipliers=(3, 5), vocab_sizes=(8,), pad=0, conv_kernel=0, cut_at_pad=False)
    self.assertFalse(ops.ple_write_rows(table, ple_cfg, [1, 2, 3], 0, 3, 8))
    self.assertFalse(hasattr(table, "rows"))
    self.assertEqual(called, [])
    np.testing.assert_array_equal(cache_kv.numpy(), 0)

  def test_moe_topk_contract(self):
    for gating, use_bias, n_groups, topk_groups in [
      (ExpertGating.SIGMOID, True, 0, 0),
      (ExpertGating.SOFTMAX, False, 0, 0),
      (ExpertGating.SOFTMAX_WEIGHT, True, 2, 1),
      (ExpertGating.SQRT_SOFTPLUS, False, 0, 0),
    ]:
      cfg = _base_cfg(num_experts=8, num_experts_per_tok=2, expert_gating_func=gating, norm_topk_prob=True,
                      expert_bias=use_bias, routed_scaling_factor=1.5, expert_group_count=n_groups, expert_group_used=topk_groups)
      blk = TransformerBlock(cfg)
      blk.ffn_gate_inp.weight = Tensor.randn(8, 16).realize()
      blk.ffn_gate_exps.weight = Tensor.randn(8, 32, 16).realize()
      blk.ffn_up_exps.weight = Tensor.randn(8, 32, 16).realize()
      blk.ffn_down_exps.weight = Tensor.randn(8, 16, 32).realize()
      if use_bias: blk.exp_probs_b["bias"] = Tensor.randn(8).realize()
      x = Tensor.randn(1, 3, 16).realize()
      ref = blk._feed_forward(x).numpy()

      calls = []
      def oracle(logits, bias, *, gating, normalize_topk, k, scale, n_groups=0, topk_groups=0):
        calls.append((logits.shape, bias is not None, gating, normalize_topk, k, scale, n_groups, topk_groups))
        g = ExpertGating(gating)
        scores = (logits if g == ExpertGating.SOFTMAX_WEIGHT else logits.softmax(-1) if g == ExpertGating.SOFTMAX
                  else logits.sigmoid() if g == ExpertGating.SIGMOID else logits.softplus().sqrt())
        rs = scores if bias is None else scores + bias
        if n_groups > 1:
          grp = rs.unflatten(-1, (n_groups, -1))
          rs = topk_mask(grp.topk(1 if bias is None else 2)[0].sum(-1), topk_groups).unsqueeze(-1).where(grp, -math.inf).flatten(-2)
        _, sel = pairwise_topk(rs, k)
        probs = scores.gather(-1, sel)
        if g == ExpertGating.SOFTMAX_WEIGHT: probs = probs.softmax(-1)
        if normalize_topk: probs = probs / probs.sum(-1, keepdim=True)
        return probs * scale, sel

      with mock.patch.object(ops, "moe_topk", side_effect=oracle):
        got = blk._feed_forward(x).numpy()
      self.assertEqual(len(calls), 1)
      np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

  def test_gated_proj_and_down_reduce_contract(self):
    # Cover dense FFN, MoE routed + shared expert (fused add), and MoE with expert_latent_dim (add=None)
    for mode in ("dense", "moe_shexp", "moe_latent"):
      if mode == "dense":
        cfg = _base_cfg(swiglu_alpha=1.2, swiglu_limit=5.0, swiglu_up_bias=0.5)
      elif mode == "moe_shexp":
        cfg = _base_cfg(num_experts=4, num_experts_per_tok=2, shared_expert_dim=16, shared_expert_gate=False)
      else:
        cfg = _base_cfg(num_experts=4, num_experts_per_tok=2, shared_expert_dim=16, shared_expert_gate=False, expert_latent_dim=8)
      blk = TransformerBlock(cfg)
      x = Tensor.randn(1, 2, 16).realize()

      # Populate synthetic packed markers on projections so _quant_packed() triggers the contracted hooks on CPU.
      packed_map: dict[int, Tensor] = {}
      def mark(m, qtype=8):
        m.weight = Tensor.randn(*m.weight.shape).realize()
        m.packed, m.ggml_type = Tensor.zeros(1, dtype=dtypes.uint8).realize(), qtype
        packed_map[id(m.packed)] = m.weight

      if mode == "dense":
        for m in (blk.ffn_gate, blk.ffn_up, blk.ffn_down): mark(m)
      else:
        blk.ffn_gate_inp.weight = Tensor.randn(*blk.ffn_gate_inp.weight.shape).realize()
        for m in (blk.ffn_gate_exps, blk.ffn_up_exps, blk.ffn_down_exps, blk.ffn_gate_shexp, blk.ffn_up_shexp, blk.ffn_down_shexp): mark(m)
        if mode == "moe_latent":
          blk.ffn_routed_down.weight = Tensor.randn(*blk.ffn_routed_down.weight.shape).realize()
          blk.ffn_routed_up.weight = Tensor.randn(*blk.ffn_routed_up.weight.shape).realize()
      ref = blk._feed_forward(x).numpy()

      gu_calls, dn_calls = [], []
      def gu_oracle(g_packed, u_packed, inp, ggml_type, *, shape, sel=None, alpha=1.0, limit=0.0, up_bias=0.0):
        gu_calls.append((shape, sel is not None, ggml_type, alpha, limit, up_bias))
        gw, uw = packed_map[id(g_packed)], packed_map[id(u_packed)]
        if sel is not None:
          gate = (inp.unsqueeze(-2) @ gw[sel].transpose(-1, -2)).squeeze(-2)
          up = (inp.unsqueeze(-2) @ uw[sel].transpose(-1, -2)).squeeze(-2)
        else:
          gate, up = inp @ gw.T, inp @ uw.T
        return gated_activation(gate, up, replace(cfg, swiglu_alpha=alpha, swiglu_limit=limit or None, swiglu_up_bias=up_bias))

      def dn_oracle(packed, weight, sel, probs, act, ggml_type, *, add=None):
        dn_calls.append((tuple(weight.shape), add is not None, ggml_type))
        x_down = (act.unsqueeze(-2) @ weight[sel].transpose(-1, -2)).squeeze(-2)
        out = (x_down * probs.unsqueeze(-1)).sum(axis=-2)
        return out if add is None else out + add

      with mock.patch.object(ops, "gated_proj", side_effect=gu_oracle), \
           mock.patch.object(ops, "expert_moe_down_reduce", side_effect=dn_oracle):
        got = blk._feed_forward(x).numpy()

      np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)
      if mode == "dense":
        self.assertEqual(len(gu_calls), 1)
        self.assertEqual(len(dn_calls), 0)
      else:
        self.assertEqual(len(gu_calls), 2)  # routed MoE + shared expert
        self.assertEqual(len(dn_calls), 1)
        self.assertEqual(dn_calls[0][1], mode == "moe_shexp")

  def test_hc_block_contract(self):
    cfg = _base_cfg(hc=HCConfig(count=4, sinkhorn_iters=2, eps=1e-4, pre_delayed=True))
    blks = [TransformerBlock(cfg), TransformerBlock(cfg)]
    for b in blks:
      for t in (b.hc_attn.fn.weight, b.hc_ffn.fn.weight, b.hc_attn.base["weight"], b.hc_ffn.base["weight"],
                b.hc_attn.scale["weight"], b.hc_ffn.scale["weight"], b.attn_q.weight, b.attn_k.weight, b.attn_v.weight,
                b.attn_output.weight, b.ffn_gate.weight, b.ffn_up.weight, b.ffn_down.weight):
        t.assign(Tensor.randn(*t.shape) * 0.1).realize()

    x0 = Tensor.randn(1, 2, 4, 16).realize()
    x_ref, m_ref, pre_ref = x0, None, None
    for b in blks: x_ref, m_ref, pre_ref = b(x_ref, (0,), m_ref, pre=pre_ref)
    ref_out, ref_pre = x_ref.numpy(), pre_ref.numpy()

    calls = []
    def hc_oracle(x, hc_attn, hc_ffn, attn_norm, ffn_norm, attend_fn, ffn_fn, pre):
      calls.append((x.shape, pre is not None, hc_attn.pre_delayed))
      x_mid, idx_mask, pre_mid = hc_attn(x, lambda h: attend_fn(attn_norm(h)), pre)
      out, _, next_pre = hc_ffn(x_mid, lambda h: (ffn_fn(ffn_norm(h)), None), pre_mid)
      return out, idx_mask, next_pre

    with mock.patch.object(ops, "hc_block", side_effect=hc_oracle):
      x_got, m_got, pre_got = x0, None, None
      for b in blks: x_got, m_got, pre_got = b(x_got, (0,), m_got, pre=pre_got)

    self.assertEqual(calls, [((1, 2, 4, 16), False, True), ((1, 2, 4, 16), True, True)])
    np.testing.assert_allclose(x_got.numpy(), ref_out, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(pre_got.numpy(), ref_pre, rtol=1e-4, atol=1e-5)

  def test_ple_gate_and_write_rows_contract(self):
    ple_cfg = PLEConfig(layers=(0,), head_dim=8, multipliers=(3, 5, 7), vocab_sizes=(5, 7, 11, 13), pad=0, conv_kernel=0,
                        token_map=tuple((i * 3 + 1) % 32 for i in range(64)), offset=2, cut_at_pad=False)
    cfg = _base_cfg(hc=HCConfig(count=4, sinkhorn_iters=1, eps=1e-4), ple=ple_cfg)
    raw = Tensor(np.random.default_rng(0).standard_normal((48, 8)).astype(np.float32)).bitcast(dtypes.uint8).flatten().realize()

    layer_ref = PLELayer(cfg)
    layer_ref.table = GGUFPackedTable((raw, (48, 8), 0))
    layer_ref.kv.weight = Tensor.randn(*layer_ref.kv.weight.shape).realize()
    layer_ref.gate["weight"] = Tensor.randn(4, 16).realize()

    toks = [4, 7, 0, 11, 15, 2]
    layer_ref.write_rows(toks, 1, 4, chunk_size=4)
    x = Tensor.randn(1, 2, 4, 16).realize()
    ref_out = layer_ref(x, (1,)).numpy()

    layer_got = PLELayer(cfg)
    layer_got.table = GGUFPackedTable((raw, (48, 8), 0))
    layer_got.kv.weight, layer_got.gate["weight"] = layer_ref.kv.weight, layer_ref.gate["weight"]

    wr_calls, gate_calls = [], []
    def wr_oracle(table, ple, tokens, start_pos, n_toks, slots):
      wr_calls.append((start_pos, n_toks, slots, ple.cut_at_pad))
      n, offsets = len(ple.multipliers), list(itertools.accumulate(ple.vocab_sizes, initial=ple.offset))
      ids = []
      for p in range(start_pos, start_pos + n_toks):
        ctx = [ple.pad if p < i or ple.cut_at_pad and ple.pad in tokens[p - i:p] else tokens[p - i] for i in range(n)]
        if ple.token_map: ctx = [ple.token_map[c] for c in ctx]
        hs = list(itertools.accumulate((c * m for c, m in zip(ctx, ple.multipliers)), lambda a, b: a ^ b))[1:]
        ids.append([hs[j * (n - 1) // len(ple.vocab_sizes)] % v + o for j, (v, o) in enumerate(zip(ple.vocab_sizes, offsets))])
      table.write(start_pos, ids, slots)
      return True

    def gate_oracle(xi, kv, gate, *, eps):
      gate_calls.append((xi.shape, kv.shape, gate.shape, eps))
      c, d = int(xi.shape[2]), int(xi.shape[3])
      k, v = kv.split([c * d, d], dim=-1)
      s = (k.reshape(xi.shape).rmsnorm(eps=eps) * gate * xi.rmsnorm(eps=eps)).sum(-1, keepdim=True) * d**-0.5
      return v.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()

    with mock.patch.object(ops, "ple_write_rows", side_effect=wr_oracle), \
         mock.patch.object(ops, "ple_gate", side_effect=gate_oracle):
      layer_got.write_rows(toks, 1, 4, chunk_size=4)
      got_out = layer_got(x, (1,)).numpy()

    self.assertEqual(wr_calls, [(1, 4, cfg.max_context + 4, False)])
    self.assertEqual(gate_calls, [((1, 2, 4, 16), (1, 2, 80), (4, 16), cfg.norm_eps)])
    np.testing.assert_array_equal(layer_got.table.rows[1:5].numpy(), layer_ref.table.rows[1:5].numpy())
    np.testing.assert_allclose(got_out, ref_out, rtol=1e-4, atol=1e-5)

  def test_qkv_indexer_and_compressed_attn_contract(self):
    # Producer block (ratio=2, produces cand blocks) + consumer block (shares KV source, consumes cand blocks)
    cand = IndexerCandsConfig(source_layer=0, top_k_blocks=3, block_size=2)
    idx_cfg = IndexerConfig(n_heads=2, head_dim=8, top_k=2, kpool=2, rope_dim=4)
    base = _base_cfg(dim=16, head_dim=8, q_lora_rank=8, n_heads=2, n_kv_heads=1, rope_dim=4, sliding_window=4,
                     max_context=24, compress_ratios=(2, 2), kv_source_layers=(0,), o_groups=1, o_lora_rank=8,
                     indexer=idx_cfg, indexer_candidates=cand)
    cfg0 = replace(base, indexer=replace(idx_cfg, candidates=cand))
    cfg1 = base

    def make_pair():
      Tensor.manual_seed(42)
      b0 = CompressedAttentionBlock(cfg0, ratio=2, kv_source=None)
      b1 = CompressedAttentionBlock(cfg1, ratio=2, kv_source=b0)
      for b in (b0, b1):
        for name in ("attn_q_a", "attn_q_b", "attn_kv", "attn_output_a", "attn_output_b"):
          getattr(b, name).weight = (Tensor.randn(*getattr(b, name).weight.shape) * 0.2).realize()
        b.attn_sinks["weight"] = (Tensor.randn(2) * 0.1).realize()
        if b.indexer is not None:
          b.indexer.attn_q_b.weight = (Tensor.randn(*b.indexer.attn_q_b.weight.shape) * 0.2).realize()
          b.indexer.proj.weight = (Tensor.randn(*b.indexer.proj.weight.shape) * 0.2).realize()
          if hasattr(b.indexer, "compressor"):
            b.indexer.compressor.kv.weight = (Tensor.randn(*b.indexer.compressor.kv.weight.shape) * 0.2).realize()
        if hasattr(b, "attn_compressor"):
          b.attn_compressor.kv.weight = (Tensor.randn(*b.attn_compressor.kv.weight.shape) * 0.2).realize()
          b.attn_compressor.gate.weight = (Tensor.randn(*b.attn_compressor.gate.weight.shape) * 0.2).realize()
      return b0, b1

    # Run reference over prefill (pos=0, T=12) then decode (pos=12, T=2)
    b0_ref, b1_ref = make_pair()
    x_pre = Tensor.randn(1, 12, 16).realize()
    x_dec = Tensor.randn(1, 2, 16).realize()
    for b in (b0_ref, b1_ref): b._init_state(x_pre)
    o0_pre_ref, m0_pre_ref = b0_ref._attend(x_pre, (0,), None)
    o1_pre_ref, _ = b1_ref._attend(x_pre, (0,), m0_pre_ref)
    o0_dec_ref, m0_dec_ref = b0_ref._attend(x_dec, (12,), None)
    o1_dec_ref, _ = b1_ref._attend(x_dec, (12,), m0_dec_ref)
    refs = [t.numpy() for t in (o0_pre_ref, o1_pre_ref, o0_dec_ref, o1_dec_ref)]

    # Contract oracles for qkv_norm_rope_cache, indexer_topk (returning packed int32 2-row masks), and compressed_attn
    qkv_calls, idx_calls, ca_calls = [], [], []
    def qkv_oracle(x, q_fn, q_nw, kv_fn, kv_nw, freqs, cache_kv, pos, *, rope_dim, q_eps, kv_eps, ring=0, q_quant=None, kv_quant=None):
      qkv_calls.append((x.shape, pos, rope_dim, ring, q_quant is not None, kv_quant is not None))
      T = x.shape[1]
      q_a = q_fn(x).float().rmsnorm(eps=q_eps) * q_nw
      kv = kv_fn(x).float().rmsnorm(eps=kv_eps) * kv_nw
      rot = freqs[pos:pos + T].unsqueeze(0)
      kw = _update_cache(cache_kv, apply_rope(kv.unsqueeze(1), rot, True, True).squeeze(1), (pos,), 1, ring)
      return q_a, kw

    def indexer_oracle(iq, index_k, w_proj, pos, *, ratio, k_sel, prev_mask=None, cand_top_k=0, cand_bs=0, produce_cand=False):
      idx_calls.append((iq.shape, pos, ratio, k_sel, prev_mask is not None, cand_top_k, cand_bs, produce_cand))
      B, T, _, _ = iq.shape
      P = int(index_k.shape[1])
      scores = ((iq @ index_k.float().transpose(-1, -2).unsqueeze(1)).relu() * w_proj.unsqueeze(-1)).sum(2).unsqueeze(1)
      q_pos = Tensor(pos) + Tensor.arange(T).reshape(1, 1, T, 1)
      scores = ((Tensor.arange(P) + 1) * ratio <= q_pos + 1).where(scores, -math.inf)
      cand_idx = (prev_mask[:, 1:, :, :cand_top_k] if not produce_cand and cand_top_k > 0 and prev_mask is not None
                  and prev_mask.shape[1] == 2 else None)
      if cand_idx is not None:
        n_blks = ceildiv(P, cand_bs)
        cmask = _idx_to_mask(cand_idx, n_blks).repeat_interleave(cand_bs, dim=-1)[..., :P]
        scores = cmask.where(scores, -math.inf)
      vals, picked = scores.topk(k_sel)
      picked = (vals > -math.inf).where(picked.cast(dtypes.int32), -1)
      if cand_idx is not None:
        w = max(k_sel, cand_top_k)
        return picked.pad((0, w - k_sel), value=-1).cat(cand_idx.pad((0, w - cand_top_k), value=-1), dim=1)
      if produce_cand and cand_top_k > 0 and (n_blks := ceildiv(P, cand_bs)) > cand_top_k:
        blocks = scores.pad((0, -P % cand_bs), value=-math.inf).reshape(B, 1, T, n_blks, cand_bs).max(-1)
        blocks = (Tensor.arange(n_blks) == ((q_pos + 1) // ratio - 1) // cand_bs).where(math.inf, blocks)
        c_idx = blocks.topk(cand_top_k)[1].cast(dtypes.int32)
        w = max(k_sel, cand_top_k)
        return picked.pad((0, w - k_sel), value=-1).cat(c_idx.pad((0, w - cand_top_k), value=-1), dim=1)
      return picked

    def ca_spy(q_b, kw, kp, mask, sinks, freqs, pos, *, sw, ratio, rope_dim):
      ca_calls.append((q_b.shape, None if mask is None else (mask.shape, mask.dtype), sw, ratio, rope_dim))
      return None  # Let reference _attention decode int32 mask via _idx_to_mask to prove full interoperability!

    b0_got, b1_got = make_pair()
    for b in (b0_got, b1_got):
      b._init_state(x_pre)
      b.attn_q_a.packed, b.attn_q_a.ggml_type = Tensor.zeros(1, dtype=dtypes.uint8).realize(), 14
      b.attn_kv.packed, b.attn_kv.ggml_type = Tensor.zeros(1, dtype=dtypes.uint8).realize(), 14

    @function(precompile=True, allow_implicit=True)
    def _attend_fn(blk:CompressedAttentionBlock, xi:Tensor, pos:int, m:Tensor|None) -> tuple[Tensor, Tensor]:
      y, om = blk._attend(xi, (pos,), m)
      assert om is not None
      return y, om

    with mock.patch.object(ops, "qkv_norm_rope_cache", side_effect=qkv_oracle), \
         mock.patch.object(ops, "indexer_topk", side_effect=indexer_oracle), \
         mock.patch.object(ops, "compressed_attn", side_effect=ca_spy):
      o0_pre, m0_pre = b0_got._attend(x_pre, (0,), None)
      o1_pre, _ = b1_got._attend(x_pre, (0,), m0_pre)
      o0_dec, m0_dec = _attend_fn(b0_got, x_dec, 12, None)
      o1_dec, _ = _attend_fn(b1_got, x_dec, 12, m0_dec)
      # Also verify mixed fallback: fast producer (int32 2-row mask) -> reference consumer (indexer_topk=None)
      with mock.patch.object(ops, "indexer_topk", return_value=None):
        o1_mixed, _ = b1_got._attend(x_dec, (12,), m0_dec)

    self.assertEqual(len(qkv_calls), 5)
    self.assertTrue(all(c[4] and c[5] for c in qkv_calls))  # q_quant & kv_quant passed cleanly
    self.assertEqual(len(idx_calls), 4)
    self.assertTrue(idx_calls[0][7] and not idx_calls[1][7])  # producer=True then consumer=False
    self.assertEqual(m0_pre.dtype, dtypes.int32)
    self.assertEqual(m0_pre.shape, (1, 2, 12, 3))  # max(k_sel=2, cand_top_k=3) = 3!
    self.assertTrue(all(c[1] is not None and c[1][0][-1] == 2 and c[1][1] == dtypes.int32 for c in ca_calls[:4]))  # _attend pre-slices to k_sel=2
    self.assertEqual(ca_calls[4][1], ((1, 1, 2, 64), dtypes.bool))  # mixed fallback produces bool mask
    for got, ref in zip((o0_pre, o1_pre, o0_dec, o1_dec), refs):
      np.testing.assert_allclose(got.numpy(), ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(o1_mixed.numpy(), refs[3], rtol=1e-4, atol=1e-5)
    # Verify Indexer reference safely drops int32 candidate channel when cand_cfg is None
    b1_nocand = CompressedAttentionBlock(replace(cfg1, indexer_candidates=None), ratio=2, kv_source=b0_got)
    b1_nocand._init_state(x_pre)
    o_nocand, _ = b1_nocand._attend(x_dec, (12,), m0_dec)
    self.assertEqual(o_nocand.numpy().shape, (1, 2, 16))

  def test_default_chunk_size_contract(self):
    cfg = _base_cfg(max_context=4096)
    with mock.patch.object(ops, "default_chunk_size", return_value=1024) as spy:
      self.assertEqual(_default_chunk_size(cfg, "CPU"), 1024)
      spy.assert_called_once_with(cfg, "CPU")
    with mock.patch.object(ops, "default_chunk_size", return_value=None):
      self.assertEqual(_default_chunk_size(cfg, "CPU"), 32)

if __name__ == "__main__":
  unittest.main()
