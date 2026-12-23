
"""
JOJO Mini — Decoder-only Transformer from random initialization.

This is JOJO's own model. Weights are initialized randomly.
No pretrained generative LLM is used as the foundation.

Optimized with KV caching for faster autoregressive generation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JojoConfig:
    vocab_size: int = 8000
    n_positions: int = 256
    n_embd: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_inner: Optional[int] = None
    activation: str = "gelu"
    resid_pdrop: float = 0.1
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self):
        if self.n_inner is None:
            self.n_inner = 4 * self.n_embd
        assert self.n_embd % self.n_head == 0

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def num_parameters(self, include_embeddings: bool = True) -> int:
        emb = self.vocab_size * self.n_embd if include_embeddings else 0
        attn = self.n_layer * (4 * self.n_embd * self.n_embd)
        ffn = self.n_layer * (2 * self.n_embd * self.n_inner)
        ln = self.n_layer * 2 * self.n_embd
        return emb + attn + ffn + ln


class CausalSelfAttention(nn.Module):
    def __init__(self, config: JojoConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_embd = config.n_embd

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

        mask = torch.tril(
            torch.ones(config.n_positions, config.n_positions)
        )
        self.register_buffer(
            "bias",
            mask.view(1, 1, config.n_positions, config.n_positions),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        past_length = 0

        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_length = past_k.size(-2)

            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)

        total_length = past_length + T

        if total_length > self.bias.size(-1):
            raise ValueError(
                f"Cached sequence length {total_length} exceeds "
                f"maximum {self.bias.size(-1)}"
            )

        present = (k, v) if use_cache else None

        att = (q @ k.transpose(-2, -1)) * (
            1.0 / math.sqrt(self.head_dim)
        )

        causal_mask = self.bias[
            :, :, past_length:total_length, :total_length
        ]

        att = att.masked_fill(causal_mask == 0, float("-inf"))

        if attention_mask is not None:
            if attention_mask.size(-1) != total_length:
                raise ValueError(
                    "attention_mask length must match cached key length"
                )

            att = att.masked_fill(
                attention_mask[:, None, None, :] == 0,
                float("-inf"),
            )

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        if use_cache:
            return y, present

        return y


class MLP(nn.Module):
    def __init__(self, config: JojoConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.n_inner)
        self.c_proj = nn.Linear(config.n_inner, config.n_embd)
        self.dropout = nn.Dropout(config.resid_pdrop)
        self.act = nn.GELU() if config.activation == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config: JojoConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(
            config.n_embd,
            eps=config.layer_norm_epsilon,
        )
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(
            config.n_embd,
            eps=config.layer_norm_epsilon,
        )
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        if use_cache:
            attn_output, present = self.attn(
                self.ln_1(x),
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                use_cache=True,
            )
        else:
            attn_output = self.attn(
                self.ln_1(x),
                attention_mask=attention_mask,
            )
            present = None

        x = x + attn_output
        x = x + self.mlp(self.ln_2(x))

        if use_cache:
            return x, present

        return x


class JojoLMHeadModel(nn.Module):
    """
    JOJO Mini Language Model.
    Decoder-only Transformer with optional tied embeddings and KV cache.
    """

    def __init__(self, config: JojoConfig):
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(
            [Block(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(
            config.n_embd,
            eps=config.layer_norm_epsilon,
        )
        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(
                mean=0.0,
                std=self.config.initializer_range,
            )
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[tuple] = None,
        use_cache: bool = False,
    ) -> dict:
        B, T = input_ids.size()

        past_length = 0
        if past_key_values is not None:
            past_length = past_key_values[0][0].size(-2)

        total_length = past_length + T

        if total_length > self.config.n_positions:
            raise ValueError(
                f"Sequence length {total_length} exceeds "
                f"maximum {self.config.n_positions}"
            )

        pos = torch.arange(
            past_length,
            total_length,
            dtype=torch.long,
            device=input_ids.device,
        ).unsqueeze(0)

        tok_emb = self.wte(input_ids)
        pos_emb = self.wpe(pos)
        x = self.drop(tok_emb + pos_emb)

        presents = [] if use_cache else None

        for i, block in enumerate(self.h):
            layer_past = (
                past_key_values[i]
                if past_key_values is not None
                else None
            )

            if use_cache:
                x, present = block(
                    x,
                    attention_mask=attention_mask,
                    past_key_value=layer_past,
                    use_cache=True,
                )
                presents.append(present)
            else:
                x = block(
                    x,
                    attention_mask=attention_mask,
                )

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            if (shift_labels != -100).any():
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            else:
                loss = logits.sum() * 0.0

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": tuple(presents) if use_cache else None,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError(
                "input_ids must have shape (batch, non-empty sequence)"
            )

        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive or None")

        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be in the interval (0, 1]")

        was_training = self.training
        self.eval()

        try:
            if eos_token_id is None:
                eos_token_id = self.config.eos_token_id

            generated = input_ids
            past_key_values = None

            for _ in range(max_new_tokens):
                cache_length = (
                    past_key_values[0][0].size(-2)
                    if past_key_values is not None
                    else 0
                )

                # Rebuild the cache when the context window is full.
                if (
                    past_key_values is None
                    or cache_length >= self.config.n_positions
                ):
                    idx_cond = generated[:, -self.config.n_positions:]
                    outputs = self(
                        idx_cond,
                        use_cache=True,
                    )
                else:
                    # Process only the newest token.
                    idx_cond = generated[:, -1:]
                    outputs = self(
                        idx_cond,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )

                past_key_values = outputs["past_key_values"]
                logits = outputs["logits"][:, -1, :] / temperature

                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)

                    logits = logits.masked_fill(
                        logits < values[:, [-1]],
                        float("-inf"),
                    )

                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(
                        logits,
                        descending=True,
                    )

                    cumulative_probs = torch.cumsum(
                        torch.softmax(sorted_logits, dim=-1),
                        dim=-1,
                    )

                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = (
                        sorted_indices_to_remove[..., :-1].clone()
                    )
                    sorted_indices_to_remove[..., 0] = False

                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1,
                        sorted_indices,
                        sorted_indices_to_remove,
                    )

                    logits = logits.masked_fill(
                        indices_to_remove,
                        float("-inf"),
                    )

                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                generated = torch.cat(
                    [generated, next_token],
                    dim=1,
                )

                if (next_token == eos_token_id).all():
                    break

            return generated

        finally:
            self.train(was_training)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())

        if non_embedding:
            n -= self.wte.weight.numel()
            if not self.config.tie_word_embeddings:
                n -= self.lm_head.weight.numel()

        return n


def build_tiny_jojo() -> JojoLMHeadModel:
    """Factory for the default tiny experimental model (~2–3M params)."""
    config = JojoConfig(
        vocab_size=8000,
        n_positions=256,
        n_embd=256,
        n_layer=4,
        n_head=4,
        n_inner=1024,
    )
    return JojoLMHeadModel(config)
