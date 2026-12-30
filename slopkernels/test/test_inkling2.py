from __future__ import annotations
import math, unittest
from unittest.mock import patch
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, UOp, dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import DEV, ansistrip, unwrap
from tinygrad.llm import ops
from tinygrad.renderer import Estimates
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import KernelInfo, Ops
from tinygrad.uop.uir import parse_uir, render_uir
from tinygrad.llm.model import Transformer
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import inkling2 as inkling2_mod
from slopkernels.models.inkling2 import kernels as IK
from slopkernels.specs.inkling2 import Inkling2Config, inkling2_spec
from slopkernels.specs.ops import finalize_logits, rmsnorm

def _amd_rdna_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _fake_gguf_builders(rng:np.random.Generator):
  entries, w_ref = {}, {}
  def add_q(name:str, shape:tuple[int, ...], scale:float=0.015):
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    raw = np.zeros((rows * cols // 32, 34), dtype=np.uint8)
    raw[:, :2] = np.array([scale], dtype=np.float16).view(np.uint8)
    q = rng.integers(-40, 40, size=(rows * cols // 32, 32), dtype=np.int8)
    raw[:, 2:] = q.view(np.uint8)
    w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(scale))).reshape(shape), device="CPU").realize()
    entries[name] = (Tensor(raw.reshape(-1), device="CPU"), shape, 8)
  def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08, keep_f32:bool=False, bf16:bool=False):
    arr = rng.normal(mean, std, shape).astype(np.float32)
    if bf16:
      u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      w_ref[name] = Tensor((u16.astype(np.uint32) << 16).view(np.float32).astype(np.float16).astype(np.float32), device="CPU").realize()
      entries[name] = (Tensor(u16.view(np.uint8).reshape(-1), device="CPU"), shape, 30)
      return
    ref_arr = arr if keep_f32 else arr.astype(np.float16).astype(np.float32)
    w_ref[name] = Tensor(ref_arr, device="CPU").realize()
    entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU"), shape, 0)
  return entries, w_ref, add_q, add_f

def _make_inkling2_entries(rng:np.random.Generator, ctx:int=128, smoke:bool=False):
  D, H, H_kv, D_h, H_ffn, V, PV = 64, 2, 1, 64, 32, 60, 64
  n_exp, k_exp, rel_len, extent, sw, conv_k = (4 if smoke else 20), 2, 16, 16, 16, 4
  swa_pat, (loop_start, loop_end, loop_count, gate_rank) = (([True, False], (1, 2, 2, 16)) if smoke else
                                                            ([True, False, True, False, True], (2, 4, 2, 16)))
  n_blk = len(swa_pat)
  kv = {
    "general.architecture": "inkling2_loop",
    "inkling2_loop.block_count": n_blk,
    "inkling2_loop.embedding_length": D,
    "inkling2_loop.feed_forward_length": H_ffn,
    "inkling2_loop.expert_feed_forward_length": H_ffn,
    "inkling2_loop.attention.head_count": [H] * n_blk,
    "inkling2_loop.attention.head_count_kv": [H_kv] * n_blk,
    "inkling2_loop.attention.key_length": D_h,
    "inkling2_loop.attention.value_length": D_h,
    "inkling2_loop.attention.layer_norm_rms_epsilon": 1e-6,
    "inkling2_loop.attention.sliding_window": sw,
    "inkling2_loop.attention.sliding_window_pattern": swa_pat,
    "inkling2_loop.attention.relative_length": rel_len,
    "inkling2_loop.attention.relative_extent": extent,
    "inkling2_loop.attention.qk_clip": 22.627416610717773,
    "inkling2_loop.attention.relative_clip": 8.0,
    "inkling2_loop.attention.log_scale_floor": 4,
    "inkling2_loop.attention.log_scale_alpha": 0.1,
    "inkling2_loop.shortconv.l_cache": conv_k,
    "inkling2_loop.attn_res.block_size": 1 if smoke else 2,
    "inkling2_loop.expert_count": n_exp,
    "inkling2_loop.expert_used_count": k_exp,
    "inkling2_loop.expert_weights_scale": 2.0,
    "inkling2_loop.activation.situ_beta": 4.0,
    "inkling2_loop.activation.situ_linear_beta": 25.0,
    "inkling2_loop.logit_scale": 1.0,
    "inkling2_loop.final_logit_softcapping": 30.0,
    "inkling2_loop.loop.start": loop_start,
    "inkling2_loop.loop.end": loop_end,
    "inkling2_loop.loop.count": loop_count,
    "inkling2_loop.loop.gate_rank": gate_rank,
    "inkling2_loop.context_length": ctx,
    "inkling2_loop.vocab_size": PV,
    "inkling2_loop.vocab_size_unpadded": V,
    "tokenizer.ggml.tokens": [str(i) for i in range(V)],
  }
  entries, w_ref, add_q, add_f = _fake_gguf_builders(rng)
  for k in ("token_embd.weight", "output.weight"): add_q(k, (PV, D))
  add_f("token_embd_norm.weight", (D,))
  add_f("output_norm.weight", (D,))
  add_f("output_res_query.weight", (D,), 0.0, 0.2)
  for i in range(n_blk):
    p, is_swa = f"blk.{i}.", swa_pat[i]
    if i > 0: add_f(p + "attn_res_query.weight", (D,) if is_swa else (3, D), 0.0, 0.2)
    add_f(p + "ffn_res_query.weight", (D,), 0.0, 0.2)
    if is_swa: add_f(p + "attn_norm.weight", (D,))
    else:
      for k in ("attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"): add_f(p + k + ".weight", (D,))
      for k in ("attn_k_conv_proj", "attn_v_conv_proj"): add_f(p + k + ".weight", (H_kv * conv_k, D), 0.0, 0.1, bf16=True)
    add_f(p + "ffn_norm.weight", (D,))
    for k, sh in (("attn_q", (H * D_h, D)), ("attn_k", (H_kv * D_h, D)), ("attn_v", (H_kv * D_h, D)),
                  ("attn_gate", (H * D_h, D)), ("attn_output", (D, H * D_h)), ("attn_rel", (H * rel_len, D))):
      add_q(p + k + ".weight", sh)
    add_f(p + "attn_sink_proj.weight", (H, D), 0.0, 0.1, bf16=True)
    add_f(p + "attn_q_clip.weight", (H, D_h), 1.0, 0.1)
    add_f(p + "attn_rel_clip.weight", (H, rel_len), 1.0, 0.1)
    add_f(p + "attn_rel_bias.weight", (sw if is_swa else extent, rel_len), 0.0, 0.1)
    for k, ch in (("attn_k_conv", H_kv * D_h), ("attn_v_conv", H_kv * D_h), ("attn_post_conv", D), ("ffn_post_conv", D)):
      add_f(p + k + ".weight", (ch, conv_k), 0.0, 0.1)
    add_f(p + "ffn_gate_inp.weight", (n_exp, D), 0.0, 0.15)
    add_f(p + "exp_probs_b.bias", (n_exp,), 0.0, 0.5)
    add_q(p + "ffn_gate_up_exps.weight", (n_exp, 2 * H_ffn, D))
    add_q(p + "ffn_down_exps.weight", (n_exp, D, H_ffn))
    if i < n_blk - 1:
      add_f(p + "ffn_gate_up_exps.scale", (n_exp,), 1.0, 0.1, keep_f32=True)
      add_f(p + "ffn_down_exps.scale", (n_exp,), 1.0, 0.1, keep_f32=True)
    if loop_start <= i < loop_end:
      add_f(p + "loop_msg_query.weight", (4, D), 0.0, 0.2)
      for n in ("q", "k", "v", "ffn"):
        add_f(p + f"loop_{n}_ctrl_down.weight", (gate_rank, 2 * D), 0.0, 0.1)
        add_f(p + f"loop_{n}_ctrl_forget.weight", (D, gate_rank), 0.0, 0.1)
        add_f(p + f"loop_{n}_ctrl_gain.weight", (D, gate_rank), 0.0, 0.1)
  return kv, entries, w_ref

def _make_dflash_entries(rng:np.random.Generator, D:int=64, V:int=60, ctx:int=24, targets:tuple[int, ...]=(0, 2, 3)):
  H, H_kv, D_h, H_ffn, R, n_blk, block_size, sw = 2, 1, 64, 64, 32, 2, 8, 17
  kv = {
    "general.architecture": "dflash", "dflash.block_count": n_blk, "dflash.block_size": block_size,
    "dflash.embedding_length": D, "dflash.feed_forward_length": H_ffn,
    "dflash.attention.head_count": H, "dflash.attention.head_count_kv": H_kv, "dflash.attention.key_length": D_h,
    "dflash.attention.layer_norm_rms_epsilon": 1e-6, "dflash.attention.sliding_window": sw,
    "dflash.attention.sliding_window_pattern": [True, False], "dflash.rope.dimension_count": D_h,
    "dflash.rope.freq_base": 1000000.0, "dflash.context_length": ctx, "dflash.target_layers": list(targets),
  }
  entries, _, add_q, add_f = _fake_gguf_builders(rng)
  add_f("token_embd_norm.weight", (D,))
  add_f("output_norm.weight", (D,))
  add_f("mask_embd.weight", (block_size - 1, D), 0.0, 0.1, bf16=True)
  add_f("markov_ctx_norm.weight", (D,))
  add_f("markov_ctx_mix.weight", (len(targets),), 0.25, 0.1)
  add_f("markov_w1.weight", (V, R), 0.0, 0.1, bf16=True)
  add_f("markov_w2.weight", (V, R), 0.0, 0.1, bf16=True)
  add_f("markov_w2.bias", (V,), 0.0, 0.05)
  add_f("joint_proj.weight", (3 * R, 2 * R + 2 * D), 0.0, 0.1, bf16=True)
  add_f("joint_proj.bias", (3 * R,), 0.0, 0.05)
  for j in range(n_blk):
    p, proj = f"blk.{j}.", (add_q if j == 0 else lambda n, sh: add_f(n, sh, 0.0, 0.08, bf16=True))
    add_f(p + "ctx_mix.weight", (len(targets),), 0.25, 0.1)
    for k in ("ctx_norm", "attn_norm", "ffn_norm"): add_f(p + k + ".weight", (D,))
    for k in ("attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"): add_f(p + k + ".weight", (D_h,))
    for k, sh in (("attn_q", (H * D_h, D)), ("attn_k", (H_kv * D_h, D)), ("attn_v", (H_kv * D_h, D)),
                  ("attn_k_ctx", (H_kv * D_h, D)), ("attn_v_ctx", (H_kv * D_h, D)), ("attn_output", (D, H * D_h)),
                  ("ffn_gate", (H_ffn, D)), ("ffn_up", (H_ffn, D)), ("ffn_down", (D, H_ffn))):
      proj(p + k + ".weight", sh)
  return kv, entries

def _spy_logits(vocab_size:int):
  orig, buf = inkling2_mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
  def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
    st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
    return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
  return patch.object(inkling2_mod, "sample", _s), buf

class TestInkling2(unittest.TestCase):
  def test_inkling2_spec_smoke(self):
    kv, _, w_ref = _make_inkling2_entries(np.random.default_rng(42), ctx=16, smoke=True)
    cfg = Inkling2Config.from_kv(kv, w_ref, max_context=16)
    with Context(DEV="CPU"):
      out = inkling2_spec(Tensor([[1, 2, 3, 4]], dtype=dtypes.int32, device="CPU"), w_ref, cfg).numpy()
    self.assertEqual(out.shape, (1, 4, 64))
    self.assertTrue(np.isfinite(out[:, :, :cfg.vocab_size]).all())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_jits_equiv_to_spec(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    ctx = 128
    kv, entries, w_ref = _make_inkling2_entries(np.random.default_rng(42), ctx=ctx)
    cfg = Inkling2Config.from_kv(kv, w_ref, max_context=ctx)
    spy, lg_buf = _spy_logits(cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", return_value=(kv, entries)), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx)
      assert isinstance(model, LLMRunner)
      self.assertTrue(model.recurrent)
      self.assertEqual((sorted(model.jits), model.ring, len(model.caches)), ([1, 32], 64, 7 * 5))

      # 1) multi-chunk prefill (40 = 32 + 8) + 4 greedy decode steps
      prompt = [int(x) for x in np.random.default_rng(7).integers(0, cfg.vocab_size, size=40)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))

      # 2) prefix extension reuse across ring wraparound (44 -> 70 > ring=64)
      self.assertEqual(model.get_start_pos(got + [1]), len(got) - 1)
      ext = [int(x) for x in np.random.default_rng(13).integers(0, cfg.vocab_size, size=26)]
      seq = list(got) + ext
      gen2 = model.generate(seq, temperature=0.0)
      for i in range(3):
        tok = next(gen2)
        checks.append((len(got) + len(ext) - 1 + i, tok, lg_buf.numpy()[0].copy()))

      # 3) divergence -> start_pos == 0 reset must match first run
      self.assertEqual(model.get_start_pos(prompt[:10]), 0)
      reset_toks = list(prompt)
      reset_gen = model.generate(reset_toks, temperature=0.0)
      reset_tok = next(reset_gen)
      reset_lg = lg_buf.numpy()[0].copy()

      # 4) cs=1 sequential stepping from start_pos == 0
      short = prompt[:6]
      self.assertEqual(model.get_start_pos(short), 0)
      cs1_toks = list(short)
      cs1_tok = next(model.generate(cs1_toks, chunk_size=1, temperature=0.0))
      cs1_lg = lg_buf.numpy()[0].copy()

      self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

    ref_lg = inkling2_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    for pos, tok, got_lg in checks:
      atol = max(5e-2, 2.5e-2 * float(np.max(np.abs(ref_lg[pos]))))
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=atol)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)

    # verify start_pos==0 reset matches spec and first run
    np.testing.assert_allclose(reset_lg, checks[0][2], rtol=1e-5, atol=1e-5)
    self.assertEqual(reset_tok, checks[0][1])

    # verify cs=1 sequential matches spec
    np.testing.assert_allclose(cs1_lg, ref_lg[len(short) - 1], rtol=2e-2, atol=5e-2)
    self.assertLess(float(ref_lg[len(short) - 1].max() - ref_lg[len(short) - 1, cs1_tok]), 0.05)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_dflash_equiv_to_slop1(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    ctx, n_draft = 72, 3
    kv, entries, _ = _make_inkling2_entries(np.random.default_rng(11), ctx=ctx, smoke=True)
    dkv, dentries = _make_dflash_entries(np.random.default_rng(17), ctx=ctx, targets=(0, 2, 3))
    prompt = [int(x) for x in np.random.default_rng(23).integers(0, 60, size=56)]
    with Context(DEV="CPU", SLOP=1):
      base_m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx)
      base_gen = base_m.generate(list(prompt), temperature=0.0)
      base_toks = [next(base_gen) for _ in range(12)]
    # Steer markov_w1 -> joint_proj -> markov_w2 to exercise full (n=3), partial (n=1), and zero (n=0) draft acceptance
    V, R, D = 60, 32, 64
    w1, w2, jp = np.zeros((V, R), np.float32), np.zeros((V, R), np.float32), np.zeros((3 * R, 2 * R + 2 * D), np.float32)
    for slot, (src_t, dst_t) in enumerate(((base_toks[0], base_toks[1]), (base_toks[1], base_toks[2]))):
      w1[src_t, slot], jp[2 * R + slot, R + slot], w2[dst_t, slot] = 10.0, 10.0, 80.0
    for nm, arr in (("markov_w1.weight", w1), ("markov_w2.weight", w2), ("joint_proj.weight", jp)):
      u16 = (arr.view(np.uint32) >> 16).astype(np.uint16)
      dentries[nm] = (Tensor(u16.view(np.uint8).reshape(-1), device="CPU"), arr.shape, 30)

    def _trace_spec(m:LLMRunner):
      rec, orig = [], m.spec_jit
      assert orig is not None
      def _wrap(*args):
        res = orig(*args)
        rec.append(tuple(map(int, res.flatten().data())))
        return res
      m.spec_jit = _wrap  # type: ignore[assignment]
      return rec, orig

    with Context(SLOP=2):
      m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx, draft=(dict(dkv), dict(dentries)), n_draft=n_draft)
      assert isinstance(m, LLMRunner) and m.spec_jit is not None
      self.assertEqual((sorted(m.jits), m.ring, len(m.caches)), ([1, 32], 64, 3 * 5 + 2 + 1))
      m.warmup()
      self.assertEqual(m.spec_jit.cnt, 2)
      rec_buf, orig_jit = _trace_spec(m)
      gen = m.generate(list(prompt), temperature=0.0)
      got = [next(gen) for _ in range(12)]
      got_rec = list(rec_buf)
      self.assertGreaterEqual(orig_jit.cnt, 5)
      prev_cnt = orig_jit.cnt
      sgen = m.generate(list(prompt), temperature=0.7)
      samp = [next(sgen) for _ in range(4)]
      self.assertGreater(orig_jit.cnt, prev_cnt)
      self.assertTrue(all(0 <= t < V for t in samp))
      # Redline #5: Captured spec_jit kernel audit (confirm every major Tier 2 kernel fired & E_* count capped)
      names: list[str] = []
      for u in unwrap(orig_jit.captured).src[0].toposort():
        if u.op is Ops.CALL:
          if u.arg and u.arg.hcq: names.extend(ansistrip(k[1]) for k in u.arg.hcq.kernels)
          elif u.src and u.src[0].op is Ops.PROGRAM: names.append(ansistrip(u.src[0].src[0].arg.name))
      fired = set(names)
      for req in ("moe_route_topk", "moe_gate_up_situ", "moe_down_weighted", "post_conv_res", "kv_conv_norm_cache",
                  "dflash_markov_part", "dflash_markov_comb", "dflash_verify_p1", "dflash_verify_c1", "dflash_verify_p2",
                  "dflash_verify_final", "q8_multi_sdot4_5", "q8_multi_sdot4_3", "q8_multi_sdot4_2", "q8_multi_sdot4_1",
                  "rmsnorm_q8_1", "q_clip_scale", "rel_clip_proj"):
        self.assertIn(req, fired, f"expected Tier 2 kernel {req} missing from spec_jit: {sorted(fired)}")
      n_e = sum(1 for n in names if n == "E" or n.startswith("E_"))
      self.assertLessEqual(n_e, 60, f"too many stray E_* kernels in spec_jit ({n_e}): unrealized weight copies?")
    with Context(DEV="CPU", SLOP=1):
      ref_m, _ = Transformer.from_gguf((dict(kv), dict(entries)), max_context=ctx, draft=(dict(dkv), dict(dentries)), n_draft=n_draft)
      ref_rec, _ = _trace_spec(ref_m)
      ref_gen = ref_m.generate(list(prompt), temperature=0.0)
      ref = [next(ref_gen) for _ in range(12)]
    self.assertEqual(got, base_toks)
    self.assertEqual(got, ref)
    self.assertEqual([(r[:r[-1] + 1], r[-1]) for r in got_rec], [(r[:r[-1] + 1], r[-1]) for r in ref_rec])
    self.assertTrue({0, 1, n_draft}.issubset({r[-1] for r in got_rec}), f"expected full/partial/zero acceptance, got {got_rec}")

  def test_inkling2_kernels_compile_and_uir_depth(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    ren = Device[dev].renderer
    ks = [
      IK.moe_route_topk(4, 128, 8, 2.5, True, scores_dt=dtypes.float32, bias_dt=dtypes.bfloat16),
      IK.moe_route_topk(4, 128, 8, 2.5, False, scores_dt=dtypes.float32, bias_dt=dtypes.float32),
      IK.moe_gate_up_situ(128 * 2304 * 2304 * 18 // 32, 40, 128, 1152, 2304, 4, 8, 5.0, 20.0, True, scale_dt=dtypes.float32),
      IK.moe_gate_up_situ(128 * 2304 * 2304 * 34 // 32, 8, 128, 1152, 2304, 4, 8, 5.0, 20.0, False, scale_dt=dtypes.float32),
      IK.moe_down_weighted(128 * 2304 * 1152 * 18 // 32, 40, 128, 2304, 1152, 4, 8, True,
                           x_dt=dtypes.float32, scale_dt=dtypes.float32),
      IK.post_conv_res(8, 2304, 4, 32, 8, 4, False, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, st_dt=dtypes.float32, res_dt=dtypes.float32),
      IK.post_conv_res(4, 2304, 3, 16, 1, 3, True, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, st_dt=dtypes.float32, res_dt=dtypes.float32),
      IK.kv_conv_norm_cache(4, 8, 128, 3, 16, 1024, 1024, True, 10.0, 1e-6, xk_dt=dtypes.float32, xv_dt=dtypes.float32,
                            tk_dt=dtypes.float32, tv_dt=dtypes.half, wk_dt=dtypes.bfloat16, wv_dt=dtypes.half,
                            kst_dt=dtypes.float32, vst_dt=dtypes.float32, kv_dt=dtypes.half),
      IK.kv_conv_norm_cache(4, 8, 128, 3, 16, 1024, 0, False, 10.0, 1e-6, xk_dt=dtypes.float32, xv_dt=dtypes.float32,
                            tk_dt=dtypes.float32, tv_dt=dtypes.float32, wk_dt=dtypes.bfloat16, wv_dt=dtypes.bfloat16,
                            kst_dt=dtypes.float32, vst_dt=dtypes.float32, kv_dt=dtypes.half),
      IK.dflash_markov_head(201024, 200058, 256, scale=1.0, softcap=30.0,
                            w_dt=dtypes.bfloat16, b_dt=dtypes.bfloat16, m_dt=dtypes.float32, l_dt=dtypes.float32),
      IK.dflash_verify(3, 201024, 200058, scale=1.0, softcap=30.0, l_dt=dtypes.float32),
      IK.q8_multi_sdot4(4, 2304, (3072, 1024, 1024, 3072, 384), tuple(o * 2304 * 34 // 32 for o in (3072, 1024, 1024, 3072, 384))),
      IK.q8_multi_sdot4(4, 2304, (3072, 384, 3072), tuple(o * 2304 * 34 // 32 for o in (3072, 384, 3072)), rpw=2),
      IK.rmsnorm_f32(4, 2304, 1e-6, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, emit_q8=True),
      IK.q_clip_scale(4, 24, 128, 10.0, False, 0.2, 512, q_dt=dtypes.float32, w_dt=dtypes.bfloat16),
      IK.rel_clip_proj(4, 24, 16, 1024, 10.0, False, 0.2, 512, rq_dt=dtypes.float32, wc_dt=dtypes.bfloat16, wb_dt=dtypes.bfloat16),
    ]
    # Redline #6: every inner kernel has concrete int estimates and survives 48-layer parse_uir round-trip
    tot = Estimates()
    for ku in ks:
      inner = [x.src[0] for x in ku.toposort() if x.op is Ops.CALL and x.src[0].op is Ops.SINK]
      for s in (inner or [ku]):
        prg = to_program(s, ren)
        est = prg.src[0].arg.estimates
        self.assertIsInstance(est.ops, int)
        self.assertIsInstance(est.mem, int)
        tot = (tot + est).simplify()
        # Redline #8: verify signed start_pos lower-bound guard is not folded away in rendered HIP
        if prg.src[0].arg.name in ("post_conv_res", "kv_conv_norm_cache"):
          hip_src = prg.src[2].arg
          self.assertTrue("-1<start_pos" in hip_src or "start_pos_<0" in hip_src or "start_pos<0" in hip_src,
                          f"missing start_pos<0 guard in {prg.src[0].arg.name}")
    uir_txt = render_uir(UOp.sink(arg=KernelInfo("inkling2_48l", estimates=tot)), color=False)
    self.assertEqual(parse_uir(uir_txt).arg.estimates, tot)

    # Redline #1: run_uop must reject dtype and byte-size mismatches
    kr = IK.rmsnorm_f32(2, 64, 1e-6, x_dt=dtypes.float32, w_dt=dtypes.bfloat16)
    with self.assertRaises(AssertionError):
      ops.run_uop(kr, (UOp.alloc((2, 64), dtypes.float32, device=dev),),
                  Tensor.zeros(2, 64, dtype=dtypes.half, device=dev), Tensor.ones(64, dtype=dtypes.bfloat16, device=dev))
    with self.assertRaises(AssertionError):
      ops.run_uop(kr, (UOp.alloc((2, 64), dtypes.float32, device=dev),),
                  Tensor.zeros(4, 64, dtype=dtypes.float32, device=dev), Tensor.ones(64, dtype=dtypes.bfloat16, device=dev))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_inkling2_kernels_l1_adversarial(self):
    if _amd_rdna_target() is None: self.skipTest("AMD RDNA3/4 HIP renderer required")
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    rng = np.random.default_rng(123)

    # 1) Redline #4: moe_route_topk NaN / <K finite / -2e30 bias / no duplicates
    T, E, K_e = 4, 16, 4
    sc = np.full((1, T, E), np.nan, dtype=np.float32)
    sc[0, 0, :2] = [1.0, -2.0]              # < K finite logits -> 2 valid + 2 exhausted
    sc[0, 1, :] = np.nan                     # all NaN -> all exhausted
    sc[0, 2, :] = np.linspace(-3.0, 3.0, E)  # normal with -2e30 bias
    sc[0, 3, :5] = [np.inf, -np.inf, 0.5, 0.5, 0.5]
    bias = np.zeros((E,), dtype=np.float32)
    bias[3] = -2e30
    bias[5] = np.nan
    k_rt = IK.moe_route_topk(T, E, K_e, 2.0, True, scores_dt=dtypes.float32, bias_dt=dtypes.float32)
    probs, tidx, texp, toff, tcnt, ttot = ops.run_uop(
      k_rt, (UOp.alloc((T * K_e,), dtypes.float32, device=dev), UOp.alloc((T * K_e,), dtypes.int32, device=dev),
             UOp.alloc((min(T * K_e, E),), dtypes.int32, device=dev), UOp.alloc((min(T * K_e, E),), dtypes.int32, device=dev),
             UOp.alloc((min(T * K_e, E),), dtypes.int32, device=dev), UOp.alloc((1,), dtypes.int32, device=dev)),
      Tensor(sc, device=dev), Tensor(bias, device=dev))
    p_np = probs.numpy().reshape(T, K_e)
    self.assertTrue(np.isfinite(p_np).all())
    self.assertEqual(float(p_np[0, 2]), 0.0)
    self.assertEqual(float(p_np[0, 3]), 0.0)
    self.assertTrue(np.all(p_np[1] == 0.0))
    n_tot = int(ttot.numpy()[0])
    self.assertGreater(n_tot, 0)
    exps = texp.numpy()[:n_tot]
    self.assertEqual(len(exps), len(set(exps.tolist())))  # 0 duplicate expert tiles

    # 2) Redline #8 & #1: negative start_pos no-op + mixed dtypes in post_conv_res & kv_conv_norm_cache
    st_init = np.arange(1 * 16 * 64, dtype=np.float32).reshape(1, 16, 64)
    st_buf = Tensor(st_init.copy(), device=dev).realize()
    x_in = Tensor(rng.normal(size=(4, 64)).astype(np.float32), device=dev)
    w_in = Tensor(rng.normal(size=(64, 3)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    res_in = Tensor(rng.normal(size=(1, 4, 2, 64)).astype(np.float16), device=dev)
    kp = IK.post_conv_res(4, 64, 3, 16, 1, 2, False, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, st_dt=dtypes.float32, res_dt=dtypes.half)
    y_neg, st_after = ops.run_uop(kp, (UOp.alloc((1, 4, 2, 64), dtypes.float32, device=dev), st_buf), x_in, w_in, res_in, -5)
    self.assertTrue(np.isfinite(y_neg.numpy()).all())
    np.testing.assert_array_equal(st_after.numpy(), st_init)  # state untouched on start_pos < 0

    kv_init = np.full((2, 1, 2, 32, 64), 3.0, dtype=np.float16)
    kv_buf = Tensor(kv_init.copy(), device=dev).realize()
    kst_b = Tensor(np.zeros((1, 16, 128), dtype=np.float32), device=dev).realize()
    vst_b = Tensor(np.zeros((1, 16, 128), dtype=np.float32), device=dev).realize()
    xk = Tensor(rng.normal(size=(1, 4, 128)).astype(np.float32), device=dev)
    xv = Tensor(rng.normal(size=(1, 4, 128)).astype(np.float16), device=dev)
    wk = Tensor(rng.normal(size=(128, 3)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    wv = Tensor(rng.normal(size=(128, 3)).astype(np.float16), device=dev)
    tk = Tensor(rng.normal(size=(1, 4, 6)).astype(np.float32), device=dev)
    tv = Tensor(rng.normal(size=(1, 4, 6)).astype(np.float16), device=dev)
    kkv = IK.kv_conv_norm_cache(4, 2, 64, 3, 16, 32, 0, True, 10.0, 1e-6, xk_dt=dtypes.float32, xv_dt=dtypes.half,
                                tk_dt=dtypes.float32, tv_dt=dtypes.half, wk_dt=dtypes.bfloat16, wv_dt=dtypes.half,
                                kst_dt=dtypes.float32, vst_dt=dtypes.float32, kv_dt=dtypes.half)
    kv_after, _, _ = ops.run_uop(kkv, (kv_buf, kst_b, vst_b), xk, xv, wk, wv, tk, tv, -3)
    np.testing.assert_array_equal(kv_after.numpy(), kv_init)  # kv_cache untouched on start_pos < 0

    # 3) rmsnorm_f32(emit_q8=True) parity vs reference rmsnorm & _quant_q8_1
    xr = Tensor(rng.normal(size=(4, 256)).astype(np.float32), device=dev)
    wr = Tensor(rng.normal(1.0, 0.2, size=(256,)).astype(np.float32), device=dev).cast(dtypes.bfloat16).realize()
    krq = IK.rmsnorm_f32(4, 256, 1e-6, x_dt=dtypes.float32, w_dt=dtypes.bfloat16, emit_q8=True)
    yr, xqr, xdsr = ops.run_uop(krq, (UOp.alloc((4, 256), dtypes.float32, device=dev),
                                      UOp.alloc((4, 8, 8), dtypes.uint32, device=dev),
                                      UOp.alloc((4, 8, 3), dtypes.float32, device=dev)), xr, wr)
    y_ref = rmsnorm(xr, wr, 1e-6).realize()
    np.testing.assert_allclose(yr.numpy(), y_ref.numpy(), rtol=1e-4, atol=1e-4)
    xq_ref, xds_ref = ops.run_uop(IK._quant_q8_1(4, 256), (UOp.alloc((4, 8, 8), dtypes.uint32, device=dev),
                                                          UOp.alloc((4, 8, 3), dtypes.float32, device=dev)), y_ref)
    np.testing.assert_allclose(xdsr.numpy(), xds_ref.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(xqr.numpy(), xq_ref.numpy())

    # 4) Redline #2 & #4: dflash_verify OOB draft_tokens + lossless temp>0 distribution check
    V, PV, nd = 64, 64, 3
    lg = np.full((1, nd + 1, PV), -10.0, dtype=np.float32)
    lg[0, :, 0], lg[0, :, 1] = 2.0, 2.0 + math.log(3.0)  # target: P(0)=0.25, P(1)=0.75
    dcol = np.full((nd, V), -10.0, dtype=np.float32)
    dcol[:, 0], dcol[:, 1] = 2.0 + math.log(3.0), 2.0    # biased draft: Q(0)=0.75, Q(1)=0.25
    dlse = np.log(np.exp(dcol - dcol.max(-1, keepdims=True)).sum(-1)) + dcol.max(-1)
    kv_k = IK.dflash_verify(nd, PV, V, scale=1.0, softcap=0.0, l_dt=dtypes.float32)
    # OOB draft tokens (-1, V, V+99) must not crash and must return valid token in [0, V)
    oob_out = ops.run_uop(kv_k, (UOp.alloc((1, nd + 2), dtypes.int32, device=dev),),
                          Tensor(lg, device=dev), Tensor(dcol, device=dev), Tensor(dlse.astype(np.float32), device=dev),
                          Tensor([[0, -1, V, V + 99]], dtype=dtypes.int32, device=dev),
                          Tensor([1.0], dtype=dtypes.float32, device=dev),
                          Tensor([1, 2], dtype=dtypes.uint32, device=dev), Tensor([3, 4], dtype=dtypes.uint32, device=dev))[0].numpy()[0]
    self.assertTrue(0 <= int(oob_out[0]) < V and int(oob_out[-1]) == 0)
    # Lossless temp=1.0 verification: draft draws from Q(0)=0.75, Q(1)=0.25 -> accepted+resampled tok0 must follow P(1)=0.75
    lg_t, dcol_t, dlse_t, temp_t = (Tensor(lg, device=dev).realize(), Tensor(dcol, device=dev).realize(),
                                    Tensor(dlse.astype(np.float32), device=dev).realize(), Tensor([1.0], dtype=dtypes.float32, device=dev).realize())
    @TinyJit
    def _draw_v(dt_in:Tensor, s0:Tensor, s1:Tensor) -> Tensor:
      return ops.run_uop(kv_k, (UOp.alloc((1, nd + 2), dtypes.int32, device=dev),), lg_t, dcol_t, dlse_t, dt_in, temp_t, s0, s1)[0]
    n_draws, cnt1 = 256, 0
    for s_i in range(n_draws):
      d0 = 0 if rng.random() < 0.75 else 1
      res = _draw_v(Tensor([[0, d0, 0, 0]], dtype=dtypes.int32, device=dev),
                    Tensor([s_i + 1, 7], dtype=dtypes.uint32, device=dev), Tensor([s_i * 3 + 11, 13], dtype=dtypes.uint32, device=dev))
      cnt1 += int(int(res.numpy()[0, 0]) == 1)
    # Expected P(1) = 0.75, stderr = sqrt(0.75*0.25/256) = 0.027 -> 5*stderr = 0.135
    self.assertAlmostEqual(cnt1 / n_draws, 0.75, delta=0.135)

    # 5) q8_multi_sdot4 (5-out & 3-out rpw=2) accuracy vs float matmul
    def _mk_q8(shape:tuple[int, ...], sc:float=0.02):
      rows, cols = int(np.prod(shape[:-1])), shape[-1]
      raw = np.zeros((rows * cols // 32, 34), dtype=np.uint8)
      raw[:, :2] = np.array([sc], dtype=np.float16).view(np.uint8)
      q = rng.integers(-60, 60, size=(rows * cols // 32, 32), dtype=np.int8)
      raw[:, 2:] = q.view(np.uint8)
      return Tensor(raw.reshape(-1), device=dev).realize(), (q.astype(np.float32) * np.float32(np.float16(sc))).reshape(shape)
    Tm, Dm, outs5 = 4, 64, (32, 16, 16, 32, 8)
    xm_np = rng.normal(size=(Tm, Dm)).astype(np.float32)
    xqm, xdsm = ops.run_uop(IK._quant_q8_1(Tm, Dm), (UOp.alloc((Tm, Dm // 32, 8), dtypes.uint32, device=dev),
                                                     UOp.alloc((Tm, Dm // 32, 3), dtypes.float32, device=dev)), Tensor(xm_np, device=dev))
    ws5 = [_mk_q8((o, Dm)) for o in outs5]
    k5 = IK.q8_multi_sdot4(Tm, Dm, outs5, tuple(int(w[0].numel()) for w in ws5), rpw=1)
    got5 = ops.run_uop(k5, tuple(UOp.alloc((1, Tm, o), dtypes.float32, device=dev) for o in outs5), xqm, xdsm, *(w[0] for w in ws5))
    for g, (_, wf) in zip(got5, ws5):
      np.testing.assert_allclose(g.numpy()[0], xm_np @ wf.T, rtol=3e-2, atol=5e-2)
    k3 = IK.q8_multi_sdot4(Tm, Dm, outs5[:3], tuple(int(w[0].numel()) for w in ws5[:3]), rpw=2)
    got3 = ops.run_uop(k3, tuple(UOp.alloc((1, Tm, o), dtypes.float32, device=dev) for o in outs5[:3]), xqm, xdsm, *(w[0] for w in ws5[:3]))
    for g, (_, wf) in zip(got3, ws5[:3]):
      np.testing.assert_allclose(g.numpy()[0], xm_np @ wf.T, rtol=3e-2, atol=5e-2)

    # 6) moe_gate_up_situ + moe_down_weighted accuracy AND exhausted-slot NaN-buffer non-leakage (P1 #3)
    Em, Km, Hm = 8, 2, 32
    gu_raw, gu_f = _mk_q8((Em, 2 * Hm, Dm))
    dn_raw, dn_f = _mk_q8((Em, Dm, Hm))
    gu_sc_np, dn_sc_np = rng.uniform(0.8, 1.2, (Em,)).astype(np.float32), rng.uniform(0.8, 1.2, (Em,)).astype(np.float32)
    r_np = rng.normal(size=(1, Tm, Em)).astype(np.float32)
    r_np[0, 0, 1:] = np.nan  # tok0 has only 1 finite logit < Km=2 -> slot 1 exhausted (prob=0.0, sel=-1)
    k_rt2 = IK.moe_route_topk(Tm, Em, Km, 2.0, False, scores_dt=dtypes.float32, bias_dt=dtypes.float32)
    pr2, ti2, te2, to2, tc2, tt2 = ops.run_uop(
      k_rt2, (UOp.alloc((Tm * Km,), dtypes.float32, device=dev), UOp.alloc((Tm * Km,), dtypes.int32, device=dev),
              UOp.alloc((min(Tm * Km, Em),), dtypes.int32, device=dev), UOp.alloc((min(Tm * Km, Em),), dtypes.int32, device=dev),
              UOp.alloc((min(Tm * Km, Em),), dtypes.int32, device=dev), UOp.alloc((1,), dtypes.int32, device=dev)),
      Tensor(r_np, device=dev), Tensor.zeros(1, dtype=dtypes.float32, device=dev))
    lut_d = ops._iq_lut(8, dev)
    k_gu = IK.moe_gate_up_situ(int(gu_raw.numel()), 8, Em, Hm, Dm, Tm, Km, 4.0, 25.0, True, scale_dt=dtypes.float32)
    act_out = ops.run_uop(k_gu, (UOp.alloc((Tm * Km, Hm), dtypes.float32, device=dev),),
                          gu_raw, xqm, xdsm, Tensor(gu_sc_np, device=dev), lut_d, ti2, te2, to2, tc2, tt2)[0]
    dn_poison = Tensor(np.full((Tm * Km, Dm), np.nan, dtype=np.float32), device=dev).realize()
    k_dn = IK.moe_down_weighted(int(dn_raw.numel()), 8, Em, Dm, Hm, Tm, Km, True, x_dt=dtypes.float32, scale_dt=dtypes.float32)
    dn_out = ops.run_uop(k_dn, (dn_poison,), dn_raw, act_out, pr2, Tensor(dn_sc_np, device=dev), lut_d, ti2, te2, to2, tc2, tt2)[0]
    # Verify non-exhausted tok1..3 match float SiTU MoE reference
    dn_np = dn_out.numpy().reshape(Tm, Km, Dm)
    for t_i in range(1, Tm):
      sc_t = 1.0 / (1.0 + np.exp(-r_np[0, t_i]))
      top_e = np.argsort(-sc_t, kind="stable")[:Km]
      w_p = sc_t[top_e] / sc_t[top_e].sum() * 2.0
      ref_sum = np.zeros(Dm, dtype=np.float32)
      for ki, e_id in enumerate(top_e):
        gu_v = (xm_np[t_i] @ gu_f[e_id].T) * gu_sc_np[e_id]
        g_v, u_v = gu_v[:Hm], gu_v[Hm:]
        act_v = np.tanh(g_v / 4.0) * 4.0 / (1.0 + np.exp(-g_v)) * np.tanh(u_v / 25.0) * 25.0
        ref_sum += (act_v @ dn_f[e_id].T) * dn_sc_np[e_id] * w_p[ki]
      got_sum = dn_np[t_i].sum(0)
      cos = float(np.dot(got_sum, ref_sum) / (np.linalg.norm(got_sum) * np.linalg.norm(ref_sum) + 1e-12))
      self.assertGreater(cos, 0.9995)
      np.testing.assert_allclose(got_sum, ref_sum, rtol=5e-2, atol=max(8e-2, 2e-2 * float(np.max(np.abs(ref_sum)))))
    # Feed NaN-poisoned dn_out (slot 1 untouched NaN!) + pr2 into post_conv_res -> 0 NaNs in output or conv state!
    fp_st = Tensor.zeros(1, 16, Dm, dtype=dtypes.float32, device=dev).realize()
    w_pc = Tensor(rng.normal(0.0, 0.1, (Dm, 3)).astype(np.float32), device=dev)
    res_pc = Tensor.zeros(1, Tm, 2, Dm, dtype=dtypes.float32, device=dev)
    k_pcr = IK.post_conv_res(Tm, Dm, 3, 16, Km, 2, False, x_dt=dtypes.float32, w_dt=dtypes.float32, st_dt=dtypes.float32, res_dt=dtypes.float32)
    pc_y, fp_after = ops.run_uop(k_pcr, (UOp.alloc((1, Tm, 2, Dm), dtypes.float32, device=dev), fp_st), dn_out, w_pc, res_pc, 0, pr2)
    self.assertTrue(np.isfinite(pc_y.numpy()).all(), "NaN leaked from exhausted MoE slot into post_conv_res output!")
    self.assertTrue(np.isfinite(fp_after.numpy()).all(), "NaN leaked from exhausted MoE slot into conv ring state!")

    # 7) Redline #2/#4: dflash_markov_head & dflash_verify all-NaN -> valid 0 (never OOB 0x7fffffff) + markov temp=1.0 distribution
    Vm, Rm = 256, 32
    km_h = IK.dflash_markov_head(Vm, Vm, Rm, scale=1.0, softcap=0.0,
                                 w_dt=dtypes.float32, b_dt=dtypes.float32, m_dt=dtypes.float32, l_dt=dtypes.float32)
    z_w, z_b, z_m = (Tensor.zeros(Vm, Rm, device=dev).realize(), Tensor.zeros(Vm, device=dev).realize(),
                     Tensor.zeros(1, Rm, device=dev).realize())
    nan_lg = Tensor(np.full((1, Vm), np.nan, dtype=np.float32), device=dev)
    for t_val in (0.0, 1.0):
      tok_nan, _, lse_nan = ops.run_uop(km_h, (UOp.alloc((1,), dtypes.int32, device=dev), UOp.alloc((Vm,), dtypes.float32, device=dev),
                                               UOp.alloc((1,), dtypes.float32, device=dev)),
                                        z_w, z_b, z_m, nan_lg, Tensor([t_val], dtype=dtypes.float32, device=dev),
                                        Tensor([1, 2], dtype=dtypes.uint32, device=dev), Tensor([3, 4], dtype=dtypes.uint32, device=dev))
      self.assertEqual(int(tok_nan.numpy()[0]), 0)
      self.assertTrue(np.isfinite(lse_nan.numpy()).all())
    # Verify all-NaN on dflash_verify at temp=0 and temp=1 -> valid 0
    nan_vlg = Tensor(np.full((1, nd + 1, PV), np.nan, dtype=np.float32), device=dev)
    for t_val in (0.0, 1.0):
      vo = ops.run_uop(kv_k, (UOp.alloc((1, nd + 2), dtypes.int32, device=dev),), nan_vlg, dcol_t, dlse_t,
                       Tensor([[0, 0, 0, 0]], dtype=dtypes.int32, device=dev), Tensor([t_val], dtype=dtypes.float32, device=dev),
                       Tensor([1, 2], dtype=dtypes.uint32, device=dev), Tensor([3, 4], dtype=dtypes.uint32, device=dev))[0].numpy()[0]
      self.assertTrue(all(0 <= int(x) < V for x in vo[:nd + 1]))
    # Statistical temp=1.0 check on dflash_markov_head: P(tok==0)=0.8, P(tail)=0.2
    lg_m = np.zeros((1, Vm), dtype=np.float32)
    lg_m[0, 0] = math.log(4.0 * (Vm - 1))
    lg_mt, t1 = Tensor(lg_m, device=dev).realize(), Tensor([1.0], dtype=dtypes.float32, device=dev).realize()
    @TinyJit
    def _draw_m(s0:Tensor, s1:Tensor) -> Tensor:
      return ops.run_uop(km_h, (UOp.alloc((1,), dtypes.int32, device=dev), UOp.alloc((Vm,), dtypes.float32, device=dev),
                                UOp.alloc((1,), dtypes.float32, device=dev)), z_w, z_b, z_m, lg_mt, t1, s0, s1)[0]
    tail = 0
    for s_i in range(256):
      tk_m = _draw_m(Tensor([s_i + 1, 17], dtype=dtypes.uint32, device=dev), Tensor([s_i * 5 + 3, 29], dtype=dtypes.uint32, device=dev))
      tail += int(int(tk_m.numpy()[0]) != 0)
    self.assertAlmostEqual(tail / 256, 0.2, delta=0.125)

if __name__ == "__main__":
  unittest.main()
