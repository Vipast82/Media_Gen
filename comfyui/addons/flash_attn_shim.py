"""The three flash-attn functions Direct3D-V3 calls, on PyTorch's own attention (installed by media-gen).

flash-attn has no build for this ComfyUI's torch / CUDA, so Direct3D-V3's sparse_atten.py imports this module in its
place when `import flash_attn` fails. PyTorch 2.10+ has varlen_attn (FlashAttention 2 inside torch) for the
variable-length calls; when it is missing or refuses the inputs, sequences are grouped by length and each group goes
through scaled_dot_product_attention (same result, a little slower). Shapes follow flash-attn:
  flash_attn_varlen_kvpacked_func(q [Tq, H, D], kv [Tk, 2, H, D], cu_q, cu_k, max_q, max_k) -> [Tq, H, D]
  flash_attn_varlen_qkvpacked_func(qkv [T, 3, H, D], cu, max_len) -> [T, H, D]
  flash_attn_qkvpacked_func(qkv [B, N, 3, H, D]) -> [B, N, H, D]
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

log = logging.getLogger("ComfyUI-Direct3D-V3.flash_attn_shim")

try:
    from torch.nn.attention.varlen import varlen_attn as _varlen_attn
except Exception:  # noqa: BLE001
    _varlen_attn = None

_STATE = {"varlen": _varlen_attn is not None, "told": False}
__version__ = "2.0.0-media-gen-shim"


def _no_extras(dropout_p, causal):
    if dropout_p:
        raise NotImplementedError("flash_attn shim: dropout is not supported (inference only)")
    if causal:
        raise NotImplementedError("flash_attn shim: causal attention is not supported")


def _grouped_sdpa(q, k, v, cu_q, cu_k, scale):
    """Variable-length attention by groups of equal (query, key) lengths: one batched SDPA call per group."""
    out = torch.empty_like(q)
    starts_q = cu_q[:-1].tolist()
    starts_k = cu_k[:-1].tolist()
    lens_q = (cu_q[1:] - cu_q[:-1]).tolist()
    lens_k = (cu_k[1:] - cu_k[:-1]).tolist()
    groups: dict = {}
    for i, key in enumerate(zip(lens_q, lens_k)):
        groups.setdefault(key, []).append(i)
    for (lq, lk), items in groups.items():
        if lq == 0:
            continue
        if lk == 0:
            out[[s for i in items for s in range(starts_q[i], starts_q[i] + lq)]] = 0
            continue
        sq = torch.tensor([starts_q[i] for i in items], device=q.device)
        sk = torch.tensor([starts_k[i] for i in items], device=q.device)
        iq = sq[:, None] + torch.arange(lq, device=q.device)          # [n, lq]
        ik = sk[:, None] + torch.arange(lk, device=q.device)          # [n, lk]
        o = F.scaled_dot_product_attention(q[iq].transpose(1, 2), k[ik].transpose(1, 2), v[ik].transpose(1, 2),
                                           scale=scale)               # [n, H, lq, D]
        out[iq.reshape(-1)] = o.transpose(1, 2).reshape(-1, *q.shape[1:]).to(out.dtype)
    return out


def _varlen(q, k, v, cu_q, cu_k, max_q, max_k, scale):
    if _STATE["varlen"] and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        try:
            out = _varlen_attn(q.contiguous(), k.contiguous(), v.contiguous(), cu_q.to(torch.int32),
                               cu_k.to(torch.int32), int(max_q), int(max_k), scale=scale)
            if not _STATE["told"]:
                _STATE["told"] = True
                log.info("flash_attn shim: using torch varlen_attn")
            return out[0] if isinstance(out, tuple) else out
        except Exception as exc:  # noqa: BLE001
            _STATE["varlen"] = False
            log.warning("flash_attn shim: torch varlen_attn refused the inputs (%s); using grouped SDPA", exc)
    return _grouped_sdpa(q, k, v, cu_q, cu_k, scale)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                                    softmax_scale=None, causal=False, **_):
    _no_extras(dropout_p, causal)
    k, v = kv.unbind(1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale)


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None, causal=False,
                                     **_):
    _no_extras(dropout_p, causal)
    q, k, v = qkv.unbind(1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, softmax_scale)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **_):
    _no_extras(dropout_p, causal)
    q, k, v = qkv.unbind(2)                                            # [B, N, H, D] each
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale)
    return o.transpose(1, 2)
