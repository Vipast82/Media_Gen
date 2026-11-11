"""
Make SoulX-Singer's diffusion decoder run on current transformers.

SoulX's soulxsinger/models/modules/llama.py was written for transformers 4.41, where every LlamaAttention
built its own rotary embedding and returned three values. From transformers 4.48 on, attention takes the
rotary (cos, sin) as a required `position_embeddings` argument and returns two values, so SoulX fails with
"LlamaAttention.forward() missing 1 required positional argument: 'position_embeddings'".

Pinning transformers back to 4.41 conflicts with the other SoulX dependencies (nemo, funasr), so instead this
replaces the decoder layer's forward with one that computes the same rotary embedding 4.41 used (head_dim from
the layer's own config, rope_theta 10000, no scaling) and accepts either return shape. Same math as before.
"""
from __future__ import annotations

import inspect


def patch() -> bool:
    """Patch SoulX's LlamaNARDecoderLayer if this transformers needs it. Returns True when patched."""
    from transformers.models.llama import modeling_llama as ml
    from soulxsinger.models.modules import llama as sx

    params = inspect.signature(ml.LlamaAttention.forward).parameters
    if "position_embeddings" not in params or getattr(sx.LlamaNARDecoderLayer, "_mg_patched", False):
        return False

    def forward(self, hidden_states, cond_embedding, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False, **_):
        rope = getattr(self, "_mg_rope", None)
        if rope is None or rope.inv_freq.device != hidden_states.device:
            # the layer's own config (hidden 1024 / 16 heads); the parent model's config has the wrong head size
            rope = ml.LlamaRotaryEmbedding(self.self_attn.config, device=hidden_states.device)
            object.__setattr__(self, "_mg_rope", rope)       # plain attribute: not a submodule, not in state_dict
        if position_ids is None:
            import torch
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        cos_sin = rope(hidden_states, position_ids)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states, cond_embedding=cond_embedding)
        out = self.self_attn(hidden_states=hidden_states, position_embeddings=cos_sin,
                             attention_mask=attention_mask)
        attn_out = out[0] if isinstance(out, tuple) else out
        attn_weights = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states, cond_embedding=cond_embedding)
        hidden_states = residual + self.mlp(hidden_states)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_weights,)
        if use_cache:
            outputs += (None,)
        return outputs

    sx.LlamaNARDecoderLayer.forward = forward
    sx.LlamaNARDecoderLayer._mg_patched = True
    return True
