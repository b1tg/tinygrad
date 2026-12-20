import itertools, pathlib, tempfile, unittest
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType as Q, GGML_QUANT_SIZES
from tinygrad import Device, Tensor, Variable, nn
from tinygrad.helpers import DEV
from tinygrad.llm.model import Transformer, TransformerConfig, DFlashConfig, SSMConfig, Linear, ExpertWeights, amd_custom_kernels_supported
from tinygrad.llm.gguf import gguf_load, gguf_parse, gguf_shard, ggml_data_to_tensor
from test.helpers import needs_devices

DEVICES = (Device.DEFAULT, f"{Device.DEFAULT}:1")

def write_gguf(writer:GGUFWriter):
  writer.write_header_to_file()
  writer.write_kv_data_to_file()
  writer.write_tensors_to_file()
  writer.close()

def random_data(shape:tuple[int, ...], typ:Q, seed=0) -> np.ndarray:
  # the data of a tensor as a GGUF stores it, every byte < 0x3c: any fp16 scale read from a block is finite
  rng = np.random.default_rng(seed)
  if typ == Q.F32: return rng.normal(size=shape).astype(np.float32)
  block, size = GGML_QUANT_SIZES[typ]
  return rng.integers(0, 0x3c, (*shape[:-1], shape[-1]//block*size), dtype=np.uint8)

class TestGGUFShard(unittest.TestCase):
  @needs_devices(2)
  def test_shards(self):
    # name: (shape, type, sharded axis)
    tensors = {'rows': ((8, 1024), Q.Q4_K, 0), 'cols': ((8, 1024), Q.Q6_K, 1), 'experts_rows': ((4, 8, 512), Q.Q4_K, 1),
               'experts_cols': ((4, 8, 512), Q.Q8_0, 2), 'vector': ((8,), Q.F32, 0), 'copied': ((8, 512), Q.Q4_K, None)}
    with tempfile.TemporaryDirectory() as folder:
      writer = GGUFWriter(path:=pathlib.Path(folder)/'model.gguf', 'test')
      for name, (shape, typ, _) in tensors.items(): writer.add_tensor(name, random_data(shape, typ), raw_dtype=typ)
      write_gguf(writer)
      full = gguf_load(path)[1]
      out = gguf_shard(gguf_parse(path)[1], DEVICES, {name: axis for name, (_, _, axis) in tensors.items() if axis is not None})
      for name, (_, _, axis) in tensors.items():
        with self.subTest(name=name):
          self.assertEqual((out[name].device, out[name].uop.axis), (DEVICES, axis))
          np.testing.assert_array_equal(out[name].to(Device.DEFAULT).numpy(), full[name].numpy())

  @needs_devices(4)
  def test_repeat(self):
    # two row blocks (KV heads) over four devices: device i holds block i//2, the blocks must divide the rows and the devices
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(4))
    entry = (Tensor(random_data((8, 512), Q.Q4_K).reshape(-1), device='CPU'), (8, 512), Q.Q4_K)
    full, out = gguf_shard({'w': entry}, (Device.DEFAULT,))['w'].numpy(), gguf_shard({'w': entry}, devices, {'w': 0}, {'w': 2})['w']
    self.assertEqual((out.device, out.uop.axis), (devices, 0))
    np.testing.assert_array_equal(out.to(Device.DEFAULT).numpy(), full.reshape(2, 4, 512).repeat(2, 0).reshape(16, 512))
    with self.assertRaises(ValueError): gguf_shard({'w': entry}, devices, {'w': 0}, {'w': 3})

  def test_split_quantization_block(self):
    # two devices would each get one and a half Q4_K blocks of every row
    data = Tensor(random_data((8, 768), Q.Q4_K).reshape(-1), device='CPU')
    with self.assertRaises(ValueError): gguf_shard({'w': (data, (8, 768), Q.Q4_K)}, DEVICES, {'w': 1})

  @needs_devices(2)
  def test_quantized_shards(self):
    # the shards are still recognized as packed quantized weights, and keep the direction of their split
    if Tensor.empty(1, device=DEVICES[0]).uop.contiguous_view() is None: self.skipTest("requires buffer views")
    for typ, axis in itertools.product((Q.Q8_0, Q.Q4_K, Q.Q6_K, Q.IQ4_XS), (0, 1, None)):
      with self.subTest(typ=typ.name, axis=axis):
        data = Tensor(random_data((8, 1024), typ).reshape(-1), device='CPU')
        layer = Linear(1024, 8, bias=False)
        layer.set_quantized(gguf_shard({'w': (data, (8, 1024), typ)}, DEVICES, {} if axis is None else {'w': axis})['w'].half())
        self.assertEqual((layer.ggml_type, layer.shard_axis), (typ, axis))

@needs_devices(2)
class TestTensorParallel(unittest.TestCase):
  def test_moe(self):
    # Small feature dimensions still exercise both expert shard axes and top-2 routing over four experts.
    with tempfile.TemporaryDirectory() as folder:
      config = TransformerConfig(num_blocks=1, dim=8, hidden_dim=8, n_heads=4, n_kv_heads=4, norm_eps=1e-5,
        vocab_size=32, head_dim=2, v_head_dim=2, rope_theta=10000, rope_dim=2, max_context=16,
        num_experts=4, num_experts_per_tok=2)
      writer = GGUFWriter(path:=pathlib.Path(folder)/'model.gguf', 'deepseek2')
      for key,value in {'context_length':16, 'embedding_length':8, 'expert_feed_forward_length':8, 'block_count':1,
                        'attention.head_count':4, 'attention.head_count_kv':4, 'attention.key_length':2,
                        'rope.dimension_count':2, 'expert_count':4, 'expert_used_count':2}.items(): writer.add_uint32('deepseek2.'+key, value)
      writer.add_float32('deepseek2.rope.freq_base', 10000)
      writer.add_float32('deepseek2.attention.layer_norm_rms_epsilon', 1e-5)
      writer.add_array('tokenizer.ggml.tokens', [str(i) for i in range(32)])
      rng = np.random.default_rng(42)
      for name,weight in nn.state.get_state_dict(Transformer(config)).items():
        value = rng.normal(1, .1, weight.shape) if name.endswith('norm.weight') else rng.normal(0, .2, weight.shape)
        writer.add_tensor(name, value.astype(np.float32))
      write_gguf(writer)
      single, parallel = Transformer.from_gguf(path, 16, realize=True)[0], Transformer.from_gguf(path, 16, realize=True, shard=2)[0]
      block = parallel.blk[0]
      self.assertEqual((block.ffn_gate_exps.weight.uop.axis, block.ffn_up_exps.weight.uop.axis, block.ffn_down_exps.weight.uop.axis), (1, 1, 2))
      x = Tensor(rng.normal(size=(1, 4, config.dim)).astype(np.float32)).realize()
      ref = single.blk[0]._feed_forward(x).numpy()
      out = parallel.blk[0]._feed_forward(x.shard(DEVICES)).to(Device.DEFAULT).numpy()
      np.testing.assert_allclose(out, ref, atol=2e-3, rtol=2e-3)

  def test_moe_ep_fallback_without_slopkernels(self):
    # Down-projection dim=256 with Q4_K (block=256) cannot split across 2 devices -> ep=True; with SLOP=0 it must replicate instead of asserting.
    from tinygrad import Context
    with tempfile.TemporaryDirectory() as folder:
      config = TransformerConfig(num_blocks=1, dim=256, hidden_dim=256, n_heads=4, n_kv_heads=4, norm_eps=1e-5,
        vocab_size=32, head_dim=64, v_head_dim=64, rope_theta=10000, rope_dim=64, max_context=16,
        num_experts=4, num_experts_per_tok=2)
      writer = GGUFWriter(path:=pathlib.Path(folder)/'model.gguf', 'deepseek2')
      for key,value in {'context_length':16, 'embedding_length':256, 'expert_feed_forward_length':256, 'block_count':1,
                        'attention.head_count':4, 'attention.head_count_kv':4, 'attention.key_length':64,
                        'rope.dimension_count':64, 'expert_count':4, 'expert_used_count':2}.items(): writer.add_uint32('deepseek2.'+key, value)
      writer.add_float32('deepseek2.rope.freq_base', 10000)
      writer.add_float32('deepseek2.attention.layer_norm_rms_epsilon', 1e-5)
      writer.add_array('tokenizer.ggml.tokens', [str(i) for i in range(32)])
      rng = np.random.default_rng(7)
      for name,weight in nn.state.get_state_dict(Transformer(config)).items():
        if name.endswith('_exps.weight'): writer.add_tensor(name, random_data(weight.shape, Q.Q4_K, seed=7), raw_dtype=Q.Q4_K)
        else:
          value = rng.normal(1, .1, weight.shape) if name.endswith('norm.weight') else rng.normal(0, .05, weight.shape)
          writer.add_tensor(name, value.astype(np.float32))
      write_gguf(writer)
      with Context(SLOP=0):
        single, parallel = Transformer.from_gguf(path, 16)[0], Transformer.from_gguf(path, 16, shard=2)[0]
        block = parallel.blk[0]
        self.assertEqual((block.ffn_gate_exps.weight.uop.axis, block.ffn_up_exps.weight.uop.axis, block.ffn_down_exps.weight.uop.axis),
                         (None, None, None))
        x = Tensor(rng.normal(size=(1, 2, config.dim)).astype(np.float32)).realize()
        ref = single.blk[0]._feed_forward(x).numpy()
        out = parallel.blk[0]._feed_forward(x.shard(DEVICES)).to(Device.DEFAULT).numpy()
        np.testing.assert_allclose(out, ref, atol=2e-2, rtol=2e-2)
      # Already-split axis-0 experts must also fall back cleanly if the provider rejects or errors on moe_linear.
      from unittest.mock import patch
      if amd_custom_kernels_supported(DEVICES[0]):
        p_ep = Transformer.from_gguf(path, 16, shard=2)[0]
        self.assertEqual(p_ep.blk[0].ffn_gate_exps.weight.uop.axis, 0)
        with patch("tinygrad.llm.ops._get_kernel", return_value=None):
          np.testing.assert_allclose(p_ep.blk[0]._feed_forward(x.shard(DEVICES)).to(Device.DEFAULT).numpy(), ref, atol=2e-2, rtol=2e-2)

  def test_axis0_biased_experts_and_sharded_kda(self):
    # 1. Biased axis-0 split experts must not count projection bias once per device.
    E, O, I = shape = (4, 8, 256)
    raw = Tensor(np.zeros((E, O, I // 256 * 144), dtype=np.uint8).reshape(-1), device='CPU')
    layer = ExpertWeights(E, I, O, bias=True)
    layer.weight = gguf_shard({'w': (raw, shape, Q.Q4_K)}, DEVICES, {'w': 0})['w'].half()
    layer.bias = Tensor.ones(E, O).shard(DEVICES).realize()
    sel = Tensor(np.array([[[0, 2]]], dtype=np.int32)).shard(DEVICES).realize()
    x = Tensor.ones(1, 1, 1, I, dtype='float16').shard(DEVICES).realize()
    got = layer(sel, x)
    if got.ndim == 5: got = got.sum(0)
    np.testing.assert_allclose(got.to(Device.DEFAULT).numpy(), 1.0, rtol=1e-4, atol=1e-4)

  def test_quantized_linear(self):
    # the AMD kernels on the packed shards: decode (1 token) and WMMA (16 tokens), output and input features split
    if not amd_custom_kernels_supported(DEVICES[0]): self.skipTest("needs the AMD custom kernels")
    for typ, axis, tokens in itertools.product((Q.Q4_K, Q.Q6_K), (0, 1), (1, 16)):
      with self.subTest(typ=typ.name, axis=axis, tokens=tokens):
        data = random_data((64, 1024), typ).reshape(-1)
        layer = Linear(1024, 64, bias=False)
        layer.set_quantized(gguf_shard({'w': (Tensor(data, device='CPU'), (64, 1024), typ)}, DEVICES, {'w': axis})['w'].half())
        self.assertEqual(layer.ggml_type, typ)
        x = np.random.default_rng(1).normal(size=(1, tokens, 1024)).astype(np.float16)
        w = ggml_data_to_tensor(Tensor(data, device='CPU'), 64*1024, typ).reshape(64, 1024).float().numpy()
        ref = x.astype(np.float32) @ w.T
        got = layer(Tensor(x).shard(DEVICES, 2 if axis == 1 else None)).float().to(Device.DEFAULT).numpy()
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-2*np.abs(ref).max())

  def test_quantized_experts(self):
    # the moe decode kernel on the packed shards: gate/up split the output features, down splits the input features
    if not amd_custom_kernels_supported(DEVICES[0]): self.skipTest("needs the AMD custom kernels")
    E, O, I = shape = (4, 8, 512)
    typ = Q.Q4_K
    data = random_data(shape, typ).reshape(-1)
    w = ggml_data_to_tensor(Tensor(data, device='CPU'), E*O*I, typ).reshape(shape).float().numpy()
    sel, T = np.array([[[3, 1], [0, 2]]], dtype=np.int32), Variable('T', 1, 2).bind(1)
    for axis in (0, 1, 2):
      with self.subTest(axis=axis):
        layer = ExpertWeights(E, I, O)
        layer.weight = gguf_shard({'w': (Tensor(data, device='CPU'), shape, typ)}, DEVICES, {'w': axis})['w'].half()
        x = np.random.default_rng(1).normal(size=(1, 2, 1 if axis == 1 else 2, I)).astype(np.float16)
        ref = np.stack([w[e] @ x[0, 0, j % x.shape[2]].astype(np.float32) for j, e in enumerate(sel[0, 0])])
        got = layer(Tensor(sel).shard(DEVICES)[:, :T], Tensor(x).shard(DEVICES, 3 if axis == 2 else None)[:, :T])
        got = got.pad_to(got.max_shape).float().to(Device.DEFAULT).numpy()
        if axis == 0: got = got.sum(0)
        self.assertEqual(layer.ggml_type, typ)
        np.testing.assert_allclose(got[0, 0], ref, rtol=2e-2, atol=2e-2*np.abs(ref).max())

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "too heavy for mock GPUs")
  def test_model(self):
    rng = np.random.default_rng(42)
    # Keep GQA, partial RoPE, gated attention and replicated SSM state; custom kernels have separate tests.
    config = TransformerConfig(num_blocks=2, dim=8, hidden_dim=8, n_heads=4, n_kv_heads=2, norm_eps=1e-5, vocab_size=16, head_dim=4,
      v_head_dim=4, rope_theta=10000, rope_dim=2, max_context=4, qk_norm=4, attn_output_gate=True, ssm=SSMConfig(2, 2, 2, 4, 8, silu_gate=True),
      ssm_layers=(True, False))
    with tempfile.TemporaryDirectory() as folder:
      writer = GGUFWriter(path:=pathlib.Path(folder)/'model.gguf', 'qwen35')
      for key,value in {'context_length':4, 'embedding_length':8, 'feed_forward_length':8, 'block_count':2, 'full_attention_interval':2,
                        'ssm.conv_kernel':2, 'ssm.state_size':2, 'ssm.group_count':2, 'ssm.time_step_rank':4, 'ssm.inner_size':8,
                        'attention.head_count':4, 'attention.head_count_kv':2, 'attention.key_length':4, 'rope.dimension_count':2}.items():
        writer.add_uint32('qwen35.'+key, value)
      writer.add_float32('qwen35.rope.freq_base', 10000)
      writer.add_float32('qwen35.attention.layer_norm_rms_epsilon', 1e-5)
      writer.add_array('tokenizer.ggml.tokens', [str(i) for i in range(16)])
      for name,weight in nn.state.get_state_dict(Transformer(config)).items():
        value = -rng.random(weight.shape) if name.endswith('ssm_a') else rng.normal(1, .1, weight.shape) if 'norm' in name else \
                rng.normal(0, .5 if 'token_embd' in name else .05, weight.shape)
        writer.add_tensor(name.replace('ffn_norm', 'post_attention_norm'), value.astype(np.float16))
      write_gguf(writer)
      parallel = Transformer.from_gguf(path, 4, realize=True, shard=2)[0]
      # Greedy outputs from the unsharded model with these seeded weights. Check initial and cached decode;
      # generation/JIT replay have separate tests, and need not compile a second model here.
      temperature = Tensor([0.0]).realize()
      for pos, expected in enumerate((0, 3)):
        x, start_pos = Tensor([[pos+1]]).realize(), Variable('start_pos', 0, 3).bind(pos)
        self.assertEqual(parallel.forward(x, temperature, start_pos).item(), expected)
      # the kv cache is sharded on its heads, the gated deltanet is copied to every device
      self.assertEqual(parallel.blk[1].cache_kv.uop.axis, 2)
      for t in (parallel.blk[0].attn_qkv.weight, parallel.blk[0].recurrent_state): self.assertEqual((t.device, t.uop.axis), (DEVICES, None))

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "too heavy for mock GPUs")
  def test_dflash(self):
    # GGUF loading, shard_map, head_count_kv % shard guard, n_draft defaults + n_draft=1, and sharded spec_step for DFlash2 & DSpark.
    rng = np.random.default_rng(7)
    base = dict(num_blocks=1, dim=4, hidden_dim=4, n_heads=2, n_kv_heads=2, norm_eps=1e-5, vocab_size=8,
                head_dim=2, v_head_dim=2, rope_theta=10000.0, rope_dim=2, max_context=8, qk_norm=2)
    df_cfg = DFlashConfig(TransformerConfig(**base), (0, 1), 3, n_draft=2, mask_token_id=7,
                          conv_kernel=2, conv_group_size=2, selector_rank=2, selector_top_k=3)
    sp_cfg = DFlashConfig(TransformerConfig(**base), (0, 1), 4, markov_rank=2, n_draft=3)
    with tempfile.TemporaryDirectory() as folder:
      tpath, dpath, spath = pathlib.Path(folder)/'t.gguf', pathlib.Path(folder)/'d.gguf', pathlib.Path(folder)/'s.gguf'
      tw = GGUFWriter(tpath, 'llama')
      for k, v in {'context_length':8, 'embedding_length':4, 'feed_forward_length':4, 'block_count':1,
                   'attention.head_count':2, 'attention.head_count_kv':2, 'attention.key_length':2, 'rope.dimension_count':2}.items():
        tw.add_uint32('llama.'+k, v)
      tw.add_float32('llama.rope.freq_base', 10000.0)
      tw.add_float32('llama.attention.layer_norm_rms_epsilon', 1e-5)
      tw.add_array('tokenizer.ggml.tokens', [str(i) for i in range(8)])
      for name, w in nn.state.get_state_dict(Transformer(TransformerConfig(**base))).items():
        tw.add_tensor(name, (rng.normal(1, 0.1, w.shape) if 'norm' in name else rng.normal(0, 0.3, w.shape)).astype(np.float32))
      write_gguf(tw)
      for path, dcfg, extra in (
        (dpath, df_cfg, {'block_size':3, 'conv_kernel_size':2, 'conv_group_size':2, 'selector_rank':2, 'selector_top_k':3}),
        (spath, sp_cfg, {'block_size':4})):
        dw = GGUFWriter(path, 'dflash')
        for k, v in ({'block_count':1, 'feed_forward_length':4, 'attention.head_count':2, 'attention.head_count_kv':2,
                      'attention.key_length':2, 'rope.dimension_count':2} | extra).items(): dw.add_uint32('dflash.'+k, v)
        dw.add_float32('dflash.rope.freq_base', 10000.0)
        dw.add_float32('dflash.attention.layer_norm_rms_epsilon', 1e-5)
        dw.add_array('dflash.target_layers', [0, 1])
        if dcfg.mask_token_id is not None: dw.add_uint32('tokenizer.ggml.mask_token_id', dcfg.mask_token_id)
        for name, w in nn.state.get_state_dict(Transformer(TransformerConfig(**base, dflash=dcfg))).items():
          if not name.startswith('dflash.'): continue
          dw.add_tensor(name.removeprefix('dflash.'),
                        (rng.normal(1, 0.1, w.shape) if 'norm' in name else rng.normal(0, 0.3, w.shape)).astype(np.float32))
        write_gguf(dw)
      with self.assertRaises(AssertionError): Transformer.from_gguf(tpath, 8, shard=4, draft=dpath)
      temp = Tensor([0.0]).realize()
      p_df = Transformer.from_gguf(tpath, 8, realize=True, shard=2, draft=dpath)[0]
      self.assertEqual((p_df.config.dflash.n_draft, p_df.config.dflash.mask_token_id, p_df.config.dflash.conv_group_size), (2, 7, 2))
      b = p_df.dflash.blk[0]
      self.assertEqual([w.weight.uop.axis for w in (b.attn_q, b.attn_output, b.ffn_gate, b.ffn_down)], [0, 1, 0, 1])
      for t in (b.attn_conv_proj.weight, p_df.dflash.fc.weight, p_df.dflash.selector_predecessor.weight):
        self.assertEqual((t.device, t.uop.axis), (DEVICES, None))
      # Greedy outputs from the unsharded model with these seeded weights
      self.assertEqual(p_df.forward(Tensor([[1, 2]]).realize(), temp, 0).item(), 7)
      self.assertEqual(b.cache_kv.uop.axis, 2)
      np.testing.assert_array_equal(p_df._spec_step(Variable('a', 0, 7).bind(7), Variable('p', 1, 5).bind(2), temp).numpy(), [[6, 1, 0, 0]])
      p_df1 = Transformer.from_gguf(tpath, 8, realize=True, draft=dpath, n_draft=1)[0]
      Tensor.realize(*p_df1.dflash.cache_ctx([Tensor.ones(1, 2, 4), Tensor.ones(1, 2, 4)], (0,)))
      dt1, dp1 = p_df1.dflash(Variable('a', 0, 7).bind(7), Variable('p', 1, 5).bind(2), temp, p_df1.token_embd, p_df1.output)
      Tensor.realize(dt1, dp1)
      self.assertEqual((dt1.shape, dp1.shape, int(dt1.numpy()[0, 0])), ((1, 2), (1, 1, 8), 7))
      p_sp = Transformer.from_gguf(tpath, 8, realize=True, shard=2, draft=spath)[0]
      self.assertEqual((p_sp.config.dflash.n_draft, p_sp.dflash.blk[0].attn_k_ctx.weight.uop.axis, p_sp.dflash.blk[0].attn_v_ctx.weight.uop.axis),
                       (3, 0, 0))
      self.assertEqual(p_sp.forward(Tensor([[1, 2]]).realize(), temp, 0).item(), 7)
      np.testing.assert_array_equal(p_sp._spec_step(Variable('a', 0, 7).bind(7), Variable('p', 1, 5).bind(2), temp).numpy(), [[6, 0, 0, 1, 0]])

if __name__ == '__main__': unittest.main()
