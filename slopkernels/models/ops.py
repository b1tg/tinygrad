from __future__ import annotations
import functools
from tinygrad import Tensor, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.llm.ops import amd_target
from slopkernels import get

@functools.cache
def _get_kernel(name:str, **params:int|float) -> UOp|None:
  return None if (u := get(name)) is None else u.specialize(**params)

def run_multi(name:str, outs:tuple[tuple[tuple[int, ...], DType], ...], device:str|tuple[str, ...]|None,
              *args:Tensor|UOp|int, **params:int|float) -> tuple[Tensor, ...]|None:
  if (kern := _get_kernel(name, **params)) is None: return None
  bufs = tuple(UOp.alloc(sh, dt, device=device) for sh, dt in outs)
  call = kern.call(*bufs, *(a.uop if isinstance(a, Tensor) else UOp.const(a) if isinstance(a, int) else a for a in args))
  return tuple(Tensor(b.after(call)) for b in bufs)

def res_norm(x:Tensor, sub:Tensor, w:Tensor, eps:float, T:int|UOp, *, out_f16:bool=False, last_only:bool=False) -> tuple[Tensor, Tensor]|None:
  if not ((target := amd_target(x.device)) is not None and x.ndim == 3 and isinstance(x.numel(), int) and int(x.shape[0]) == 1
          and all(t.uop.axis is None for t in (x, sub, w)) and (D := int(x.shape[2])) % 4 == 0): return None
  T_pad, h_rows, h_dt = int(x.shape[1]), (1 if last_only else int(x.shape[1])), (dtypes.half if out_f16 else dtypes.float32)
  res = run_multi(f"amd_res_norm_{'f16' if out_f16 else 'f32'}", (((h_rows, D), dtypes.float32), ((h_rows, D), h_dt)), x.device,
                  x.reshape(T_pad, D).float().contiguous(), sub.reshape(T_pad, D).float().contiguous(), w.float().contiguous(), T,
                  tokens=T_pad, dim=D, last_only=int(last_only), eps=eps, arch=target[0])
  return None if res is None else (res[0].reshape(1, h_rows, D), res[1].reshape(1, h_rows, D))

def gdn_ab(x:Tensor, w_alpha:Tensor, w_beta:Tensor, dt_bias:Tensor, ssm_a:Tensor, T:int|UOp) -> tuple[Tensor, Tensor]|None:
  if not ((target := amd_target(x.device)) is not None and x.ndim == 3 and isinstance(x.numel(), int) and int(x.shape[0]) == 1
          and x.dtype in (dtypes.half, dtypes.float32) and all(t.uop.axis is None for t in (x, w_alpha, w_beta, dt_bias, ssm_a))
          and (D := int(x.shape[2])) % 8 == 0): return None
  T_pad, H_v = int(x.shape[1]), int(w_alpha.shape[0])
  res = run_multi(f"amd_gdn_ab_{'f16' if x.dtype == dtypes.half else 'f32'}",
                  (((1, H_v, T_pad), dtypes.float32), ((1, H_v, T_pad, 1), dtypes.float32)), x.device,
                  x.reshape(T_pad, D).contiguous(), w_alpha.half().contiguous(), w_beta.half().contiguous(),
                  dt_bias.float().contiguous(), ssm_a.float().contiguous(), T, tokens=T_pad, H_v=H_v, D=D, arch=target[0])
  return None if res is None else (res[0], res[1])

def gdn_conv_qknorm(conv_state:Tensor, qkv:Tensor, conv_w:Tensor, pos:int|UOp, T:int|UOp, *,
                    n_k_heads:int, n_v_heads:int, head_dim:int) -> tuple[Tensor, Tensor, Tensor]|None:
  if not ((target := amd_target(qkv.device)) is not None and qkv.ndim == 3 and isinstance(qkv.numel(), int) and int(qkv.shape[0]) == 1
          and all(t.uop.axis is None for t in (conv_state, qkv, conv_w))
          and head_dim % 32 == 0 and 32 <= head_dim <= 256 and 2 <= (K_conv := int(conv_w.shape[-1])) <= 16): return None
  T_pad, conv_ch = int(qkv.shape[1]), (2 * n_k_heads + n_v_heads) * head_dim
  if int(qkv.shape[2]) != conv_ch: return None
  res = run_multi("amd_gdn_conv_qknorm",
                  (((1, n_k_heads, T_pad, head_dim), dtypes.float32), ((1, n_k_heads, T_pad, head_dim), dtypes.float32),
                   ((1, n_v_heads, T_pad, head_dim), dtypes.float32)), qkv.device,
                  conv_state, qkv.reshape(T_pad, conv_ch).float().contiguous(), conv_w.flatten(1).float().contiguous(), pos, T,
                  tokens=T_pad, H_k=n_k_heads, H_v=n_v_heads, D_h=head_dim, K_conv=K_conv, arch=target[0])
  return None if res is None else (res[0], res[1], res[2])

def gdn_norm_gate(core:Tensor, out_gate:Tensor, w_norm:Tensor, eps:float, T:int|UOp, *, out_f16:bool=False) -> Tensor|None:
  if not ((target := amd_target(core.device)) is not None and core.ndim == 4 and isinstance(core.numel(), int) and int(core.shape[0]) == 1
          and all(t.uop.axis is None for t in (core, out_gate, w_norm))
          and (D_v := int(core.shape[3])) % 32 == 0 and 32 <= D_v <= 256): return None
  H_v, T_pad, dt = int(core.shape[1]), int(core.shape[2]), (dtypes.half if out_f16 else dtypes.float32)
  o = run_multi(f"amd_gdn_norm_gate_{'f16' if out_f16 else 'f32'}", (((T_pad, H_v * D_v), dt),), core.device,
                core.float().contiguous(), out_gate.reshape(T_pad, H_v * D_v).float().contiguous(), w_norm.float().contiguous(), T,
                tokens=T_pad, H_v=H_v, D_v=D_v, eps=eps, arch=target[0])
  return None if o is None else o[0].reshape(1, T_pad, H_v * D_v)
