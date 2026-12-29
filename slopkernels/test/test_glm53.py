from __future__ import annotations
import json, pathlib, re, struct, tempfile, unittest
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Context, DEV
from tinygrad.llm import ops
from tinygrad.llm.model import Transformer
from tinygrad.nn.state import safe_save
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.runtime.support.elf import elf_loader
from slopkernels.models.glm53 import kernels as GK
from slopkernels.specs.glm53 import Glm53Config, glm53_spec
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs

def _require_cdna3(tc:unittest.TestCase) -> None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": tc.skipTest("AMD CDNA3 HIP renderer required")
  t = getattr(Device[dev], "target", None)
  if t is None or t[0] != 9 or not isinstance(Device[dev].renderer, HIPRenderer): tc.skipTest("AMD CDNA3 HIP renderer required")

def _make_glm53_hf_dir(tmp:pathlib.Path, *, n_blk:int=3, leading_dense:int=1, dim:int=64, dense_inter:int=64, moe_inter:int=64,
                       n_heads:int=4, q_lora:int=64, kv_lora:int=64, nope:int=32, rope:int=32, v_head:int=32,
                       n_exp:int=4, k_exp:int=2, idx_h:int=2, idx_d:int=32, idx_topk:int=4, vocab:int=32,
                       ctx:int=32, block_size:int=32, n_mtp:int=0, seed:int=42) -> tuple[dict, dict[str, Tensor]]:
  rng = np.random.default_rng(seed)
  indexer_types = ["full" if (i == 0 or i == 1) else "shared" for i in range(n_blk)]
  cfg = {
    "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "dtype": "bfloat16",
    "num_hidden_layers": n_blk, "hidden_size": dim, "intermediate_size": dense_inter, "moe_intermediate_size": moe_inter,
    "first_k_dense_replace": leading_dense, "num_attention_heads": n_heads, "num_key_value_heads": n_heads,
    "q_lora_rank": q_lora, "kv_lora_rank": kv_lora, "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "v_head_dim": v_head,
    "head_dim": nope, "qk_head_dim": nope + rope, "rms_norm_eps": 1e-5, "vocab_size": vocab, "max_position_embeddings": ctx,
    "n_routed_experts": n_exp, "num_experts_per_tok": k_exp, "n_shared_experts": 1, "norm_topk_prob": True,
    "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "rope_interleave": True, "indexer_rope_interleave": True,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "index_n_heads": idx_h, "index_head_dim": idx_d, "index_topk": idx_topk, "indexer_types": indexer_types,
    "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [block_size, block_size]},
    **({"num_nextn_predict_layers": n_mtp} if n_mtp > 0 else {}),
  }
  (tmp / "config.json").write_text(json.dumps(cfg))
  st: dict[str, Tensor] = {}
  ref: dict[str, Tensor] = {}

  def _bf16(hf_k:str, g_k:str, shape:tuple[int, ...], scale:float=0.05, ones:bool=False):
    arr = np.ones(shape, np.float32) if ones else rng.normal(0.0, scale, shape).astype(np.float32)
    t = Tensor(arr, device="CPU").cast(dtypes.bfloat16).realize()
    st[hf_k], ref[g_k] = t, t

  def _f32(hf_k:str, g_k:str, shape:tuple[int, ...], scale:float=0.05):
    t = Tensor(rng.normal(0.0, scale, shape).astype(np.float32), device="CPU").realize()
    st[hf_k], ref[g_k] = t, t

  def _fp8(hf_k:str, g_k:str, shape:tuple[int, ...], scale:float=0.05):
    arr = rng.normal(0.0, scale, shape).astype(np.float32)
    n, k = shape
    bn, bk = (n + block_size - 1) // block_size, (k + block_size - 1) // block_size
    padded = np.zeros((bn * block_size, bk * block_size), np.float32)
    padded[:n, :k] = arr
    blks = padded.reshape(bn, block_size, bk, block_size)
    sc = np.maximum(np.max(np.abs(blks), axis=(1, 3)), 1e-4) / 224.0
    q = np.clip(blks / sc[:, None, :, None], -224.0, 224.0).reshape(bn * block_size, bk * block_size)[:n, :k]
    wt = Tensor(q, device="CPU").cast(dtypes.fp8e4m3).realize()
    sct = Tensor(sc.astype(np.float32), device="CPU").realize()
    st[hf_k], st[hf_k + "_scale_inv"] = wt, sct
    ref[g_k], ref[g_k + "_scale_inv"] = wt, sct

  _bf16("model.embed_tokens.weight", "token_embd.weight", (vocab, dim), 0.1)
  _bf16("model.norm.weight", "output_norm.weight", (dim,), ones=True)
  _bf16("lm_head.weight", "output.weight", (vocab, dim), 0.05)

  for i in range(n_blk + n_mtp):
    is_mtp = i >= n_blk
    hp, gp = f"model.layers.{i}.", f"blk.{i}."
    _bf16(hp + "input_layernorm.weight", gp + "attn_norm.weight", (dim,), ones=True)
    _bf16(hp + "post_attention_layernorm.weight", gp + "ffn_norm.weight", (dim,), ones=True)
    _fp8(hp + "self_attn.q_a_proj.weight", gp + "attn_q_a.weight", (q_lora, dim))
    _bf16(hp + "self_attn.q_a_layernorm.weight", gp + "attn_q_a_norm.weight", (q_lora,), ones=True)
    _fp8(hp + "self_attn.q_b_proj.weight", gp + "attn_q_b.weight", (n_heads * (nope + rope), q_lora))
    _fp8(hp + "self_attn.kv_a_proj_with_mqa.weight", gp + "attn_kv_a_mqa.weight", (kv_lora + rope, dim))
    _bf16(hp + "self_attn.kv_a_layernorm.weight", gp + "attn_kv_a_norm.weight", (kv_lora,), ones=True)
    _fp8(hp + "self_attn.kv_b_proj.weight", gp + "attn_k_b.weight", (n_heads * (nope + v_head), kv_lora))
    _fp8(hp + "self_attn.o_proj.weight", gp + "attn_output.weight", (dim, n_heads * v_head))
    if is_mtp or indexer_types[i] == "full":
      _fp8(hp + "self_attn.indexer.wq_b.weight", gp + "indexer.attn_q_b.weight", (idx_h * idx_d, q_lora))
      _fp8(hp + "self_attn.indexer.wk.weight", gp + "indexer.attn_k.weight", (idx_d, dim))
      _bf16(hp + "self_attn.indexer.weights_proj.weight", gp + "indexer.proj.weight", (idx_h, dim))
      _bf16(hp + "self_attn.indexer.k_norm.weight", gp + "indexer.k_norm.weight", (idx_d,), ones=True)
      _bf16(hp + "self_attn.indexer.k_norm.bias", gp + "indexer.k_norm.bias", (idx_d,), 0.01)
    if is_mtp:
      _bf16(hp + "enorm.weight", gp + "enorm.weight", (dim,), ones=True)
      _bf16(hp + "hnorm.weight", gp + "hnorm.weight", (dim,), ones=True)
      _bf16(hp + "eh_proj.weight", gp + "eh_proj.weight", (dim, 2 * dim), 0.05)
      _bf16(hp + "shared_head.norm.weight", gp + "shared_head.norm.weight", (dim,), ones=True)
    if not is_mtp and i < leading_dense:
      _fp8(hp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", (dense_inter, dim))
      _fp8(hp + "mlp.up_proj.weight", gp + "ffn_up.weight", (dense_inter, dim))
      _fp8(hp + "mlp.down_proj.weight", gp + "ffn_down.weight", (dim, dense_inter))
    else:
      _bf16(hp + "mlp.gate.weight", gp + "ffn_gate_inp.weight", (n_exp, dim))
      _f32(hp + "mlp.gate.e_score_correction_bias", gp + "exp_probs_b.bias", (n_exp,), 0.02)
      for p_nm, sh in (("gate", (moe_inter, dim)), ("up", (moe_inter, dim)), ("down", (dim, moe_inter))):
        ws, scs = [], []
        for e in range(n_exp):
          hk = hp + f"mlp.experts.{e}.{p_nm}_proj.weight"
          _fp8(hk, f"__tmp_{e}", sh)
          ws.append(ref.pop(f"__tmp_{e}"))
          scs.append(ref.pop(f"__tmp_{e}_scale_inv"))
        ref[gp + f"ffn_{p_nm}_exps.weight"] = Tensor.stack(*ws).realize()
        ref[gp + f"ffn_{p_nm}_exps.weight_scale_inv"] = Tensor.stack(*scs).realize()
      _fp8(hp + "mlp.shared_experts.gate_proj.weight", gp + "ffn_gate_shexp.weight", (moe_inter, dim))
      _fp8(hp + "mlp.shared_experts.up_proj.weight", gp + "ffn_up_shexp.weight", (moe_inter, dim))
      _fp8(hp + "mlp.shared_experts.down_proj.weight", gp + "ffn_down_shexp.weight", (dim, moe_inter))
  safe_save(st, str(tmp / "model.safetensors"))
  return cfg, ref

class TestGlm53(unittest.TestCase):
  def test_glm53_spec_smoke(self):
    with tempfile.TemporaryDirectory() as td:
      cfg, ref = _make_glm53_hf_dir(pathlib.Path(td), n_blk=3, leading_dense=1, dim=32, dense_inter=32, moe_inter=32,
                                    n_heads=2, q_lora=32, kv_lora=32, nope=16, rope=16, v_head=16,
                                    n_exp=4, k_exp=2, idx_h=2, idx_d=16, idx_topk=4, vocab=16, ctx=16, block_size=16)
      c = Glm53Config.from_kv(cfg, max_context=16)
      lg = glm53_spec(Tensor([[1, 5, 11, 3, 7, 13]], dtype=dtypes.int32, device="CPU"), ref, c).numpy()
      self.assertEqual(lg.shape, (1, 6, 16))
      self.assertTrue(np.isfinite(lg).all())

  def test_run_uop_mismatch_guard(self):
    _require_cdna3(self)
    dev = Tensor.empty(1).device
    k = GK.cdna_bf16_hw_gemv_dec(16, 512, dtypes.float32)
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 1, 16), dtypes.float32, device=dev),),
                  Tensor.zeros(1, 1, 512, dtype=dtypes.float32, device=dev),
                  Tensor.zeros(16, 512, dtype=dtypes.bfloat16, device=dev))
    with self.assertRaises(AssertionError):
      ops.run_uop(k, (UOp.alloc((1, 1, 16), dtypes.float32, device=dev),),
                  Tensor.zeros(1, 1, 256, dtype=dtypes.bfloat16, device=dev),
                  Tensor.zeros(16, 512, dtype=dtypes.bfloat16, device=dev))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_slop2_matches_spec_and_slop1(self):
    if not Device.DEFAULT.startswith("AMD"): self.skipTest("requires AMD/MOCKKFD device")
    with tempfile.TemporaryDirectory() as td:
      tmp = pathlib.Path(td)
      cfg, ref = _make_glm53_hf_dir(tmp, ctx=32, idx_topk=4, n_mtp=1)
      ctx, prompt = 32, [1, 5, 11, 23, 3, 17, 7, 29]
      with Context(SLOP=2):
        m0, _ = Transformer.from_hf(tmp, max_context=ctx, shard=1, n_draft=0)
        self.assertTrue(m0.spec_jit is None and m0.n_draft == 0 and "blk.3.eh_proj.weight" not in m0.weights)
        m_k2, _ = Transformer.from_hf(tmp, max_context=ctx, shard=1, n_draft=2)
        self.assertTrue(m_k2.spec_jit is not None and m_k2.n_draft == 2)
        m2, _ = Transformer.from_hf(tmp, max_context=ctx, shard=1)
        assert m2.spec_jit is not None and m2.n_draft == 4
        m2.warmup()
        self.assertEqual(m2.spec_jit.cnt, 2)
        g2 = m2.generate(list(prompt), chunk_size=ctx, temperature=0.0)
        toks2 = list(prompt) + [next(g2) for _ in range(6)]
        if m2.spec_jit is not None and m2.spec_jit.captured is not None and Device["AMD"].arch.startswith("gfx94"):
          from tinygrad.helpers import ansistrip
          from tinygrad.uop.ops import Ops
          knames: set[str] = set()
          for u in m2.spec_jit.captured.src[0].toposort():
            if u.op is Ops.CALL:
              if u.arg and u.arg.hcq: knames.update(ansistrip(k[1]) for k in u.arg.hcq.kernels)
              elif u.src and u.src[0].op is Ops.PROGRAM: knames.add(ansistrip(u.src[0].src[0].arg.name))
          for req in ("cdna_draft_samp_p1", "cdna_ver_p1", "cdna_ver_p3"):
            self.assertTrue(any(k.startswith(req) for k in knames), f"captured spec_jit missing {req}: {sorted(knames)[:20]}")
      with Context(SLOP=1):
        m1, _ = Transformer.from_hf(tmp, max_context=ctx, shard=1)
        g1 = m1.generate(list(prompt), chunk_size=ctx, temperature=0.0)
        toks1 = list(prompt) + [next(g1) for _ in range(6)]
      self.assertEqual(toks2, toks1, f"SLOP=2 MTP mismatch vs SLOP=1: {toks2} vs {toks1}")
      c = Glm53Config.from_kv(cfg, max_context=ctx)
      ref_lg = glm53_spec(Tensor([toks2[:-1]], dtype=dtypes.int32, device="CPU"), ref, c)[0].numpy()
      for step_i, tok in enumerate(toks2[len(prompt):], start=len(prompt) - 1):
        self.assertEqual(tok, int(np.argmax(ref_lg[step_i])), f"step {step_i} spec mismatch")

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_slop2_shard2_matches_shard1(self):
    if not Device.DEFAULT.startswith("AMD"): self.skipTest("requires AMD/MOCKKFD device")
    with tempfile.TemporaryDirectory() as td:
      tmp = pathlib.Path(td)
      _make_glm53_hf_dir(tmp, ctx=32, idx_topk=4, seed=7)
      prompt = [2, 9, 4, 15, 6, 21, 8, 27]
      with Context(SLOP=2):
        m1, _ = Transformer.from_hf(tmp, max_context=32, shard=1)
        t1 = list(prompt)
        for _ in range(3): t1.append(next(m1.generate(list(t1), chunk_size=32, temperature=0.0)))
        m2, _ = Transformer.from_hf(tmp, max_context=32, shard=2)
        t2 = list(prompt)
        for _ in range(3): t2.append(next(m2.generate(list(t2), chunk_size=32, temperature=0.0)))
      self.assertEqual(t2, t1, f"shard=2 mismatch vs shard=1: {t2} vs {t1}")

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_l1_redlines_and_adversarial_kernels(self):
    _require_cdna3(self)
    dev, rng = Tensor.empty(1).device, np.random.default_rng(77)

    # 1. Redline #2: cdna_sharded_embed OOB indices (-1, V_loc) + vtok masking -> exact 0.0
    V_loc, D, T_pad = 16, 256, 4
    w_emb = Tensor(rng.normal(0.0, 1.0, (V_loc, D)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    toks = Tensor([[-1, 0, V_loc - 1, 2]], dtype=dtypes.int32, device=dev)
    v_off = Tensor([0], dtype=dtypes.int32, device=dev)
    (e_out,) = ops.run_uop(GK.cdna_sharded_embed(V_loc, D, T_pad, dtypes.bfloat16, dtypes.bfloat16),
                           (UOp.alloc((1, T_pad, D), dtypes.bfloat16, device=dev),), w_emb, toks, v_off, 3)
    e_np, w_np = e_out.float().numpy()[0], w_emb.float().numpy()
    np.testing.assert_array_equal(e_np[0], np.zeros(D, dtype=np.float32))
    np.testing.assert_array_equal(e_np[1], w_np[0])
    np.testing.assert_array_equal(e_np[2], w_np[V_loc - 1])
    np.testing.assert_array_equal(e_np[3], np.zeros(D, dtype=np.float32))

    # 2. Redline #4: cdna_moe_topk sentinel/NaN/inf/negative-bias extremes
    E, K = 16, 4
    lg = np.full((1, 4, E), np.nan, dtype=np.float32)
    lg[0, 0, [3, 7]] = [1.5, -0.5]                  # < K finite logits -> exhausted slots must emit sel=-1, prob=0
    lg[0, 1] = np.full(E, -np.inf, dtype=np.float32)
    lg[0, 1, [3, 7]] = [1.0, np.inf]                # ±inf logits must be rejected in both sigmoid & softmax
    lg[0, 2, :] = np.nan                            # all NaN -> all sel=-1, prob=0
    lg[0, 3] = np.linspace(-1.0, 1.0, E)            # valid negative bias <= -1e30 preserved
    bias = np.zeros(E, dtype=np.float32)
    bias[0] = -2e30
    for use_sig in (1, 0):
      k_rt = GK.cdna_moe_topk(E, K, 4, 2.5, dtypes.float32, dtypes.float32, 1, 1, use_sig)
      sel, prob = ops.run_uop(k_rt, (UOp.alloc((1, 4, K), dtypes.int32, device=dev),
                                     UOp.alloc((1, 4, K), dtypes.float32, device=dev)),
                              Tensor(lg, device=dev), Tensor(bias, device=dev), 4)
      s_np, p_np = sel.numpy()[0], prob.numpy()[0]
      self.assertEqual(set(s_np[0, :2].tolist()), {3, 7})
      self.assertEqual(s_np[0, 2:].tolist(), [-1, -1])
      np.testing.assert_array_equal(p_np[0, 2:], np.zeros(2, dtype=np.float32))
      self.assertEqual(s_np[1].tolist(), [3, -1, -1, -1])
      np.testing.assert_array_equal(p_np[1, 1:], np.zeros(3, dtype=np.float32))
      self.assertEqual(s_np[2].tolist(), [-1, -1, -1, -1])
      np.testing.assert_array_equal(p_np[2], np.zeros(K, dtype=np.float32))
      self.assertEqual(len(set(s_np[3].tolist())), K)
      self.assertTrue(np.isfinite(p_np).all())

    # 3. Redline #4 & #8: cdna_idx_topk_dec_p1/p2/emit (short, ties, -inf, full sort)
    N_phys, K_sel, G = 512, 256, 2
    sc_np = rng.normal(0.0, 2.0, (1, 1, 1, N_phys)).astype(np.float32)
    sc_np[0, 0, 0, 10:30] = 5.0  # ties
    sc_np[0, 0, 0, 50:70] = -np.inf
    sc_t = Tensor(sc_np, device=dev).realize()
    for sp in (100, 450):
      (wh1,) = ops.run_uop(GK.cdna_idx_topk_dec_p1(N_phys, G), (UOp.alloc((1, G, 256), dtypes.uint32, device=dev),), sc_t, sp)
      wh2, wgt, meta = ops.run_uop(GK.cdna_idx_topk_dec_p2(N_phys, K_sel, G),
                                   (UOp.alloc((1, G, 256), dtypes.uint32, device=dev), UOp.alloc((1, G), dtypes.uint32, device=dev),
                                    UOp.alloc((1, 2), dtypes.uint32, device=dev)), wh1, sc_t, sp)
      (idx_o,) = ops.run_uop(GK.cdna_idx_topk_dec_emit(N_phys, K_sel, G),
                             (UOp.alloc((1, 1, 1, K_sel), dtypes.int32, device=dev),), wh2, wgt, meta, sc_t, sp)
      got = idx_o.numpy().reshape(-1)
      if sp + 1 <= K_sel:
        self.assertEqual(got[:sp + 1].tolist(), list(range(sp + 1)))
        self.assertTrue((got[sp + 1:] == -1).all())
      else:
        valid = got[got >= 0]
        self.assertEqual(len(valid), K_sel)
        self.assertEqual(len(set(valid.tolist())), K_sel)
        self.assertTrue(((valid >= 0) & (valid <= sp)).all())
        self.assertTrue(np.isfinite(sc_np[0, 0, 0, valid]).all())
    # Negative start_pos must emit all -1 on fast path (even when start_pos + tok >= 0) & 0 in cdna_indexer_q_rope
    sc5 = Tensor(np.zeros((1, 1, 5, N_phys), dtype=np.float32), device=dev).realize()
    (wh1_n,) = ops.run_uop(GK.cdna_idx_topk_dec_p1(N_phys, G, T_v=5), (UOp.alloc((5, G, 256), dtypes.uint32, device=dev),), sc5, -3)
    wh2_n, wgt_n, meta_n = ops.run_uop(GK.cdna_idx_topk_dec_p2(N_phys, K_sel, G, T_v=5),
                                       (UOp.alloc((5, G, 256), dtypes.uint32, device=dev), UOp.alloc((5, G), dtypes.uint32, device=dev),
                                        UOp.alloc((5, 2), dtypes.uint32, device=dev)), wh1_n, sc5, -3)
    (idx_n,) = ops.run_uop(GK.cdna_idx_topk_dec_emit(N_phys, K_sel, G, T_v=5),
                           (UOp.alloc((1, 1, 5, K_sel), dtypes.int32, device=dev),), wh2_n, wgt_n, meta_n, sc5, -3)
    self.assertTrue((idx_n.numpy() == -1).all())
    (iq_neg,) = ops.run_uop(GK.cdna_indexer_q_rope(16, 64, 32, 8, 32, dtypes.bfloat16),
                            (Tensor.zeros(1, 16, 8, 64, dtype=dtypes.bfloat16, device=dev),),
                            Tensor.ones(1, 8, 16 * 64, dtype=dtypes.bfloat16, device=dev),
                            rope_freqs(32, 32, 10000.0, device=dev), -5, 8)
    self.assertEqual(float(iq_neg.float().abs().sum().item()), 0.0)

    # 4. Redline #8: cdna_mla_qa_bf16_kv_prep_dec exact parity + negative/OOB start_pos no-op
    q_lora, kv_lora, rope, n_p = 256, 256, 64, 32
    qa_in = Tensor(rng.normal(0.0, 0.5, (1, 1, q_lora)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    qw_in = Tensor(rng.normal(1.0, 0.1, (q_lora,)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    kva_in = Tensor(rng.normal(0.0, 0.5, (1, 1, kv_lora + rope)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    kvw_in = Tensor(rng.normal(1.0, 0.1, (kv_lora,)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    frq = rope_freqs(rope, n_p, 10000.0, device=dev).realize()
    ck = Tensor.zeros(1, 1, n_p, kv_lora + rope, dtype=dtypes.bfloat16, device=dev).realize()
    k_qk = GK.cdna_mla_qa_bf16_kv_prep_dec(q_lora, kv_lora, rope, n_p, n_p, 1e-5,
                                           dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, True)
    qh, ck1 = ops.run_uop(k_qk, (UOp.alloc((1, 1, q_lora), dtypes.bfloat16, device=dev), ck), qa_in, qw_in, kva_in, kvw_in, frq, 7)
    Tensor.realize(qh, ck1)
    qa_ref = rmsnorm(qa_in, qw_in, 1e-5).cast(dtypes.bfloat16)
    ck_ref = rmsnorm(kva_in[..., :kv_lora], kvw_in, 1e-5).cast(dtypes.bfloat16).cat(
      apply_rope(kva_in[..., kv_lora:].reshape(1, 1, 1, rope), frq[7:8], True).cast(dtypes.bfloat16).reshape(1, 1, rope), dim=-1)
    np.testing.assert_allclose(qh.float().numpy(), qa_ref.float().numpy(), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(ck1[0, 0, 7].float().numpy(), ck_ref.float().numpy().reshape(-1), rtol=2e-2, atol=2e-2)
    snap = ck1.float().numpy().copy()
    for bad_p in (-3, n_p):
      _, ck_b = ops.run_uop(k_qk, (UOp.alloc((1, 1, q_lora), dtypes.bfloat16, device=dev), ck1), qa_in, qw_in, kva_in, kvw_in, frq, bad_p)
      np.testing.assert_array_equal(ck_b.float().numpy(), snap)

    # 5. cdna_bf16_hw_gemv_dec (split-K N=16 & multi-row N=256)
    for N_b, K_b, odt in ((16, 2048, dtypes.bfloat16), (256, 512, dtypes.float32)):
      if DEV.interface.startswith("MOCK") and N_b == 256: continue
      xb = Tensor(rng.normal(0.0, 0.5, (1, 1, K_b)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
      wb = Tensor(rng.normal(0.0, 0.2, (N_b, K_b)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
      (ob,) = ops.run_uop(GK.cdna_bf16_hw_gemv_dec(N_b, K_b, odt), (UOp.alloc((1, 1, N_b), odt, device=dev),), xb, wb)
      ref_b = (xb.float() @ wb.float().T).cast(odt)
      np.testing.assert_allclose(ob.float().numpy(), ref_b.float().numpy(), rtol=2e-2, atol=2e-2)

    # 6. cdna_draft_sample & cdna_verify_draft (greedy ties, extreme -inf/NaN sentinels, temp>0 stats/randomness & no u==1 spike)
    V_s, V_t = 1029, 6
    lg_d_np = rng.normal(0.0, 2.0, (1, V_t - 1, V_s)).astype(np.float32)
    lg_v_np = lg_d_np.copy()
    lg_v_np[0, 2, :] = rng.normal(0.0, 2.0, (V_s,)).astype(np.float32)
    lg_v_np = np.concatenate([lg_v_np, rng.normal(0.0, 2.0, (1, 1, V_s)).astype(np.float32)], axis=1)
    # Force exact greedy tie at slots 0..1 (lowest index 0 must win!) + extreme -3e30/-2e30 + NaN at slot 3
    lg_v_np[0, 0, :] = -5.0
    lg_v_np[0, 0, 0] = lg_v_np[0, 0, 1] = 5.0
    lg_d_np[0, 0, :] = -5.0
    lg_d_np[0, 0, 0] = 5.0
    lg_v_np[0, 3, :] = -3e30
    lg_v_np[0, 3, 7] = -2e30
    lg_v_np[0, 3, 2] = np.nan
    ctr = Tensor.zeros(1, dtype=dtypes.uint32, device=dev).realize()
    for temp_val in (0.0, 1.0):
      t_t = Tensor([temp_val], dtype=dtypes.float32, device=dev).realize()
      dtoks, dsts = [Tensor([[7]], dtype=dtypes.int32, device=dev)], []
      for k in range(V_t - 1):
        lg_k = Tensor(lg_d_np[:, k, :], device=dev).realize()
        gm, gi, gs, ggv, ggi = ops.run_uop(
          GK.cdna_draft_sample_p1(V_s, 256, k),
          (UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.int32, device=dev),
           UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.float32, device=dev),
           UOp.alloc((256,), dtypes.int32, device=dev)), lg_k, t_t, ctr)
        dt_k, ds_k = ops.run_uop(
          GK.cdna_draft_sample_p2(256),
          (UOp.alloc((1, 1), dtypes.int32, device=dev), UOp.alloc((1, 2), dtypes.float32, device=dev)),
          gm, gi, gs, ggv, ggi, t_t)
        dtoks.append(dt_k)
        dsts.append(ds_k)
      lg_vt, lg_dt = Tensor(lg_v_np, device=dev).realize(), Tensor(lg_d_np, device=dev).realize()
      d_stc, toks_vc = Tensor.stack(*dsts, dim=1).contiguous(), Tensor.cat(*dtoks, dim=1).contiguous()
      vgm, vgi, vgs = ops.run_uop(
        GK.cdna_verify_draft_p1(V_t, V_s, 256),
        (UOp.alloc((V_t, 256), dtypes.float32, device=dev), UOp.alloc((V_t, 256), dtypes.int32, device=dev),
         UOp.alloc((V_t, 256), dtypes.float32, device=dev)), lg_vt, t_t)
      tst, targ = ops.run_uop(
        GK.cdna_verify_draft_p2(V_t, 256),
        (UOp.alloc((V_t, 2), dtypes.float32, device=dev), UOp.alloc((V_t,), dtypes.int32, device=dev)),
        vgm, vgi, vgs, t_t)
      rgv, rgi = ops.run_uop(
        GK.cdna_verify_draft_res_p1(V_t, V_s, 256),
        (UOp.alloc((V_t, 256), dtypes.float32, device=dev), UOp.alloc((V_t, 256), dtypes.int32, device=dev)),
        lg_vt, lg_dt, tst, d_stc, t_t, ctr)
      ores, ctr = ops.run_uop(
        GK.cdna_verify_draft_p3(V_t, V_s, 256),
        (UOp.alloc((1, V_t + 1), dtypes.int32, device=dev), ctr),
        targ, tst, d_stc, rgv, rgi, lg_vt, lg_dt, toks_vc, t_t)
      res_n = ores.numpy()[0].tolist()
      if temp_val == 0.0:
        exp_t = [int(np.nanargmax(lg_v_np[0, t])) for t in range(V_t)]
        exp_d = [int(np.nanargmax(lg_d_np[0, t])) for t in range(V_t - 1)]
        exp_acc = 0
        for a, b in zip(exp_t[:-1], exp_d):
          if a == b: exp_acc += 1
          else: break
        self.assertEqual(res_n[:V_t], exp_t)
        self.assertEqual(res_n[V_t], exp_acc)
        self.assertEqual(res_n[0], 0)
        self.assertEqual(res_n[3], 7)
      else:
        self.assertTrue(all(0 <= x < V_s for x in res_n[:V_t]) and 0 <= res_n[V_t] <= V_t - 1)
    # Verify uniform temp=1.0 produces exact sum_exp==1024.0, genuine randomness, and zero u==1.0 Gumbel spike!
    V_u = 1024
    lg_unif = Tensor.zeros(1, V_u, dtype=dtypes.float32, device=dev).realize()
    t1 = Tensor([1.0], dtype=dtypes.float32, device=dev).realize()
    picked = set()
    for seed_i in range(6):
      gm, gi, gs, ggv, ggi = ops.run_uop(
        GK.cdna_draft_sample_p1(V_u, 256, 0),
        (UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.int32, device=dev),
         UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.float32, device=dev),
         UOp.alloc((256,), dtypes.int32, device=dev)), lg_unif, t1, Tensor([seed_i], dtype=dtypes.uint32, device=dev))
      dt_u, ds_u = ops.run_uop(
        GK.cdna_draft_sample_p2(256),
        (UOp.alloc((1, 1), dtypes.int32, device=dev), UOp.alloc((1, 2), dtypes.float32, device=dev)),
        gm, gi, gs, ggv, ggi, t1)
      picked.add(int(dt_u.item()))
      np.testing.assert_allclose(float(ds_u.numpy()[0, 1]), float(V_u), rtol=1e-4)
    self.assertGreater(len(picked), 3, f"temp=1.0 sampling collapsed to {picked}")
    # Regression test for old 24-bit u==1.0 spike (bad_ctr=0x2b6852c5, idx=5 -> logit=-10 must NOT beat logit=+10!)
    lg_spk = np.full((1, V_u), -10.0, dtype=np.float32)
    lg_spk[0, 0] = 10.0
    gm, gi, gs, ggv, ggi = ops.run_uop(
      GK.cdna_draft_sample_p1(V_u, 256, 0),
      (UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.int32, device=dev),
       UOp.alloc((256,), dtypes.float32, device=dev), UOp.alloc((256,), dtypes.float32, device=dev),
       UOp.alloc((256,), dtypes.int32, device=dev)),
      Tensor(lg_spk, device=dev), t1, Tensor([0x2b6852c5], dtype=dtypes.uint32, device=dev))
    dt_spk, _ = ops.run_uop(
      GK.cdna_draft_sample_p2(256),
      (UOp.alloc((1, 1), dtypes.int32, device=dev), UOp.alloc((1, 2), dtypes.float32, device=dev)),
      gm, gi, gs, ggv, ggi, t1)
    self.assertEqual(int(dt_spk.item()), 0)

    D_m = 1024
    e_m = Tensor(rng.normal(0.0, 0.5, (1, 1, D_m)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    h_m = Tensor(rng.normal(0.0, 0.5, (1, 1, D_m)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    ew_m = Tensor(rng.uniform(0.5, 1.5, (D_m,)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    hw_m = Tensor(rng.uniform(0.5, 1.5, (D_m,)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    ref_eh = rmsnorm(e_m, ew_m, 1e-5).cast(dtypes.bfloat16).cat(rmsnorm(h_m, hw_m, 1e-5).cast(dtypes.bfloat16), dim=-1).float().numpy()
    (eh_full,) = ops.run_uop(GK.cdna_mtp_eh_norm_cat(D_m, 1e-5, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16),
                             (UOp.alloc((1, 1, 2 * D_m), dtypes.bfloat16, device=dev),), e_m, h_m, ew_m, hw_m)
    np.testing.assert_allclose(eh_full.float().numpy(), ref_eh, rtol=3e-2, atol=3e-2)
    eh_parts = [ops.run_uop(GK.cdna_mtp_eh_norm_cat(D_m, 1e-5, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, k_loc=512),
                            (UOp.alloc((1, 1, 512), dtypes.bfloat16, device=dev),),
                            e_m, h_m, ew_m, hw_m, Tensor([r * 512], dtype=dtypes.int32, device=dev))[0].float().numpy() for r in range(4)]
    np.testing.assert_allclose(np.concatenate(eh_parts, axis=-1), ref_eh, rtol=3e-2, atol=3e-2)

  def test_cdna3_elf_audit_and_zero_dead_kernels(self):
    _require_cdna3(self)
    # Every cdna_* kernel in kernels.py must be referenced in __init__.py (no dead kernels)
    pkg = pathlib.Path(GK.__file__).resolve().parent
    defs = set(re.findall(r"^def (cdna_\w+)\(", (pkg / "kernels.py").read_text(), re.M))
    used = set(re.findall(r"GK\.(cdna_\w+)\(", (pkg / "__init__.py").read_text()))
    self.assertEqual(defs, used, f"Unused/missing kernels: unused={defs - used}, missing={used - defs}")

    # Compile real GLM-5.3 dims to gfx942 ELF: verify priv_sz==0, lds<=65536
    ren, comp = Device["AMD"].renderer, Device["AMD"].compiler
    real_kerns = [
      GK.cdna_fp8_hw_gemv_dec(6144, 2048, 128, 128, dtypes.bfloat16),
      GK.cdna_fp8_hw_pair_gemv_dec(2048, 576, 6144, 128, 128, dtypes.bfloat16),
      GK.cdna_fp8_hw_dual_silu_dec(3072, 6144, 128, 128, dtypes.bfloat16),
      GK.cdna_fp8_hw_moe_shexp_gu_dec(256, 8, 256, 6144, 128, 128, dtypes.bfloat16),
      GK.cdna_fp8_hw_moe_shexp_down_dec(256, 8, 6144, 256, 128, 128, dtypes.float32, dtypes.bfloat16, dtypes.bfloat16),
      GK.cdna_mla_qa_bf16_kv_prep_dec(2048, 512, 64, 67584, 67584, 1e-5, dtypes.bfloat16, dtypes.bfloat16,
                                      dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, True),
      GK.cdna_mla_qb_hw_dec(8, 2048, 192, 64, 512, 67584, 128, 128, dtypes.bfloat16, True),
      GK.cdna_mla_kb_hw_dec(8, 512, 192, 64, 128, 64, dtypes.bfloat16),
      GK.cdna_mla_combine_vb_bf16_dec(8, 512, 256, 128, 64, 128),
      GK.cdna_bf16_hw_gemv_dec(19360, 6144, dtypes.float32),
      GK.cdna_xgmi_va_ar_rmsnorm_dec(8, 6144, 1e-5, dtypes.bfloat16, 1),
      GK.cdna_idx_topk_dec_p1(67584, 66),
      GK.cdna_idx_topk_dec_p2(67584, 2048, 66),
      GK.cdna_idx_topk_dec_emit(67584, 2048, 66),
      GK.cdna_idx_topk_pf(2048, 67584, 2048),
      GK.cdna_xgmi_va_ar_rmsnorm_dec(8, 6144, 1e-5, dtypes.bfloat16, 1, T_v=5),
      GK.cdna_mla_combine_vb_bf16_dec(8, 512, 256, 32, 64, 128, T_v=5),
      GK.cdna_fp8_hw_moe_shexp_gu_dec(256, 8, 256, 6144, 128, 128, dtypes.bfloat16, T_v=5),
      GK.cdna_fp8_hw_moe_shexp_down_dec(256, 8, 6144, 256, 128, 128, dtypes.float32, dtypes.bfloat16, dtypes.bfloat16, T_v=5),
      GK.cdna_draft_sample_p1(154880, 256, 0),
      GK.cdna_draft_sample_p2(256),
      GK.cdna_verify_draft_p1(5, 154880, 256),
      GK.cdna_verify_draft_p2(5, 256),
      GK.cdna_verify_draft_res_p1(5, 154880, 256),
      GK.cdna_verify_draft_p3(5, 154880, 256),
      GK.cdna_mtp_eh_norm_cat(6144, 1e-5, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, dtypes.bfloat16, k_loc=1536),
    ]
    for u in real_kerns:
      prg = to_program(u, ren)
      hip_src = prg.src[2].arg
      elf = comp.compile(hip_src)
      _, secs, _ = elf_loader(elf)
      ro = next((s.content for s in secs if s.name == ".rodata"), b"")
      lds, priv = struct.unpack_from("<II", ro, 0)
      self.assertEqual(priv, 0, f"{prg.src[0].arg.name} spilled priv_sz={priv}B")
      self.assertLessEqual(lds, 65536, f"{prg.src[0].arg.name} exceeded LDS={lds}B")
      # Redline #6: no deep nested parens in serialized Estimates (<= 200)
      est_s = repr(prg.src[0].arg.estimates)
      d, md = 0, 0
      for ch in est_s:
        d += (ch == "(") - (ch == ")")
        if d > md: md = d
      self.assertLessEqual(md, 200, f"{prg.src[0].arg.name} Estimates paren depth={md} > 200")
      # Verify greedy-skip loop actually encloses exp2 in sampling p1 kernels (never hoisted!)
      kname = prg.src[0].arg.name
      if kname.startswith(("cdna_draft_samp_p1", "cdna_ver_p1", "cdna_ver_res_p1")):
        self.assertIn("__builtin_amdgcn_exp2f", hip_src[hip_src.find("for (int Lidx2"):],
                      f"{kname}: exp2 hoisted outside is_samp loop!")

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "MOCKKFD emu bug in v_cvt_pk_f32_fp8")
  def test_l1_real_gpu_hw_fp8_kernels(self):
    _require_cdna3(self)
    dev, rng = Tensor.empty(1).device, np.random.default_rng(101)
    H_loc, q_lora, nope, rope, kv_lora, N_phys = 8, 2048, 192, 64, 512, 64
    hd = nope + rope
    x_qa = Tensor(rng.normal(0.0, 0.5, (1, 1, q_lora)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    wqb_f = rng.normal(0.0, 0.1, (H_loc * hd, q_lora)).astype(np.float32)
    sqb_f = np.maximum(np.abs(wqb_f.reshape(H_loc * hd // 128, 128, q_lora // 128, 128)).max((1, 3)), 1e-4) / 224.0
    wqb_q = Tensor(np.clip(wqb_f / np.repeat(np.repeat(sqb_f, 128, 0), 128, 1), -224, 224), device=dev).cast(
      dtypes.fp8e4m3fnuz).reshape(1, H_loc * hd, q_lora).realize()
    sqb_t = Tensor(sqb_f.astype(np.float32), device=dev).reshape(1, H_loc * hd // 128, q_lora // 128).realize()
    wkb_f = rng.normal(0.0, 0.1, (H_loc, kv_lora, nope)).astype(np.float32)
    skb_f = np.maximum(np.abs(wkb_f.reshape(H_loc, kv_lora // 128, 128, nope // 64, 64)).max((2, 4)), 1e-4) / 224.0
    wkb_q = Tensor(np.clip(wkb_f / np.repeat(np.repeat(skb_f, 128, 1), 64, 2), -224, 224), device=dev).cast(dtypes.fp8e4m3fnuz).realize()
    skb_t = Tensor(skb_f.astype(np.float32), device=dev).realize()
    frq = rope_freqs(rope, N_phys, 10000.0, device=dev).realize()
    for inter in (True, False):
      qn, qf_r = ops.run_uop(GK.cdna_mla_qb_hw_dec(H_loc, q_lora, nope, rope, kv_lora, N_phys, 128, 128, dtypes.bfloat16, inter),
                             (UOp.alloc((H_loc, 1, nope), dtypes.bfloat16, device=dev),
                              UOp.alloc((1, H_loc, 1, kv_lora + rope), dtypes.bfloat16, device=dev)),
                             x_qa, wqb_q, sqb_t, frq, 11)
      (qf,) = ops.run_uop(GK.cdna_mla_kb_hw_dec(H_loc, kv_lora, nope, rope, 128, 64, dtypes.bfloat16), (qf_r,), qn, wkb_q, skb_t)
      Tensor.realize(qn, qf)
      wqb_deq = wqb_q[0].float() * Tensor(np.repeat(np.repeat(sqb_f, 128, 0), 128, 1), device=dev)
      q_ref = (x_qa[0, 0].float() @ wqb_deq.T).reshape(1, H_loc, 1, hd)
      qn_ref = q_ref[..., :nope].cast(dtypes.bfloat16).reshape(H_loc, 1, nope)
      qr_ref = apply_rope(q_ref[..., nope:], frq[11:12], inter).cast(dtypes.bfloat16)
      wkb_deq = wkb_q.float() * Tensor(np.repeat(np.repeat(skb_f, 128, 1), 64, 2), device=dev)
      qf_ref = (qn_ref.float() @ wkb_deq.transpose(-1, -2)).reshape(1, H_loc, 1, kv_lora).cast(dtypes.bfloat16).cat(qr_ref, dim=-1)
      np.testing.assert_allclose(qn.float().numpy(), qn_ref.float().numpy(), rtol=5e-2, atol=5e-2)
      np.testing.assert_allclose(qf.float().numpy(), qf_ref.float().numpy(), rtol=5e-2, atol=5e-2)
    # Redline #4: _fp8_typedef_zero must never poison cross-outputs when weight byte 0 is 0x80 (FP8 NaN)
    x0 = Tensor.zeros(1, 1, 1024, dtype=dtypes.bfloat16, device=dev).realize()
    w0_u8 = np.zeros((1, 128, 1024), dtype=np.uint8)
    w0_u8[:, :, 0] = 0x80
    w0_q = Tensor(w0_u8, device=dev).bitcast(dtypes.fp8e4m3fnuz).realize()
    w1_q = Tensor.zeros(1, 128, 1024, dtype=dtypes.fp8e4m3fnuz, device=dev).realize()
    sc1 = Tensor.ones(1, 1, 8, dtype=dtypes.float32, device=dev).realize()
    po0, po1 = ops.run_uop(GK.cdna_fp8_hw_pair_gemv_dec(128, 128, 1024, 128, 128, dtypes.bfloat16),
                           (UOp.alloc((1, 1, 128), dtypes.bfloat16, device=dev), UOp.alloc((1, 1, 128), dtypes.bfloat16, device=dev)),
                           x0, w0_q, sc1, w1_q, sc1)
    self.assertTrue(np.isfinite(po1.float().numpy()).all())
    self.assertEqual(float(po1.float().abs().max().item()), 0.0)

if __name__ == "__main__":
  unittest.main()
