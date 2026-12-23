from __future__ import annotations
import functools, hashlib, os, pathlib, time
from typing import Callable, Protocol
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.engine.jit import jit_load, jit_save
from tinygrad.helpers import BEAM, CACHELEVEL, DEBUG, DEV, cache_dir, getenv, round_up, source_key
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import Ops
from slopkernels.specs.ops import finalize_logits, linear

def prefill_sizes(max_context:int, chunk_sizes:tuple[int, ...]|None) -> tuple[tuple[int, ...], int, int]:
  default_cs: tuple[int, ...] = ((64, 256) if max_context >= 512 else (32,) if max_context >= 32 else ())
  cs_list = tuple(sorted(set(chunk_sizes if chunk_sizes is not None else default_cs)))
  assert all(cs >= 32 and cs % 32 == 0 and cs <= max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  return cs_list, max_context + max(cs_list, default=1) - 1, round_up(max_context, 64)

def embed(w:Tensor, idx:Tensor) -> Tensor:
  if w.uop.axis is None: return w[idx]
  return (Tensor.arange(w.shape[0]) == idx.unsqueeze(-1)).unsqueeze(-1).where(w, 0).sum(-2, dtype=w.dtype)

def kv_update(cache:Tensor, kv:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or kv.max_shape[3] == 1: return Tensor(cache.uop.after(cache[:, :, :, p:p + kv.shape[3]].uop.store(kv.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(kv.shape[3])).reshape(1, 1, 1, ring, 1)
  vp = kv.cast(cache.dtype).pad_to((*kv.shape[:3], ring, kv.shape[4]))
  rolled = vp.cat(vp, dim=3)[:, :, :, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def make_lin(weights:dict[str, Tensor]) -> Callable[[str, Tensor], Tensor]:
  packed = {k: (fp[0], fp[1], int(w.shape[1]), int(w.shape[0]), w.uop.axis)
            for k, w in weights.items() if w.ndim == 2 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  def _lin(key:str, x:Tensor) -> Tensor:
    if (p := packed.get(key)) is not None:
      if (o := ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], shard_axis=p[4])) is not None: return o
    elif (o := ops.linear_dense(weights[key], x)) is not None: return o
    return linear(x, weights[key])
  return _lin

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  logits = finalize_logits(lg, vocab_size, scale, softcap) / temperature.float().maximum(1e-12)
  gumbel = logits - Tensor.rand_like(logits).maximum(1e-12).log().neg().log()
  return (ret if (ret := ops.argmax(gumbel, keepdim=True)) is not None else gumbel.argmax(-1, keepdim=True)).cast(dtypes.int32)

@functools.cache
def _slop_src_key() -> str:
  root = pathlib.Path(__file__).resolve().parents[1]
  files = [root / "__init__.py", *(p for sub in ("src", "models", "specs") for p in sorted((root / sub).rglob("*.py")))]
  return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()

def _buf_refs(weights:dict[str, Tensor], states:dict[str, Tensor]) -> dict[str, Tensor]:
  refs: dict[str, Tensor] = {}
  for prefix, d in (("w", weights), ("s", states)):
    for k, t in d.items():
      for i, b in enumerate(u for u in t.uop.toposort() if u.op is Ops.BUFFER): refs[f"{prefix}.{k}.{i}"] = Tensor(b)
  return refs

class ModelConfig(Protocol):
  @property
  def max_context(self) -> int: ...

def cached_runner(arch:str, cfg:ModelConfig, cs_list:tuple[int, ...], step:Callable, weights:dict[str, Tensor], states:dict[str, Tensor],
                  sw:int=0, ring:int=0, recurrent:bool=False) -> LLMRunner:
  refs = _buf_refs(weights, states)
  if CACHELEVEL >= 1:
    dev = weights["token_embd.weight"].device
    key_obj = (arch, cfg, dev, DEV.interface, ops.amd_target(dev), cs_list, sw, ring, recurrent, getenv("JITBEAM", BEAM.value),
               source_key(), _slop_src_key(),
               tuple((k, w.dtype, w.shape, w.uop.axis) for k, w in sorted(weights.items())),
               tuple((k, t.dtype, t.shape, t.device) for k, t in sorted(refs.items())))
    digest = hashlib.sha256(repr(key_obj).encode()).hexdigest()[:16]
    cpath = pathlib.Path(cache_dir) / "llm_jits" / f"{arch}_{digest}.safetensors"
    if cpath.is_file():
      try:
        t0 = time.perf_counter()
        loaded = jit_load(str(cpath), refs=refs)
        if DEBUG >= 1: print(f"loaded cached JIT {cpath.name} in {time.perf_counter() - t0:.2f}s")
        return LLMRunner({int(k): v for k, v in loaded.items()}, weights, cfg.max_context, sw, ring, recurrent)
      except Exception as e:
        if DEBUG >= 1: print(f"failed to load cached JIT {cpath.name}: {e}, rebuilding")
        cpath.unlink(missing_ok=True)
  else: cpath = None

  jits = {cs: TinyJit(step) for cs in (1, *cs_list)}
  def _save():
    if cpath is None: return
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_suffix(f".{os.getpid()}.tmp")
    t0 = time.perf_counter()
    jit_save({str(cs): j for cs, j in jits.items()}, str(tmp), refs=refs)
    os.replace(tmp, cpath)
    if DEBUG >= 1: print(f"saved cached JIT {cpath.name} ({cpath.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s")
  return LLMRunner(jits, weights, cfg.max_context, sw, ring, recurrent, on_captured=_save if cpath is not None else None)
