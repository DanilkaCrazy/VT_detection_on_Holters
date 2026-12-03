"""Pure-PyTorch ECG-FM encoder that loads the public wanglab/ecg-fm checkpoint.

The checkpoint is a fairseq wav2vec2_cmsc model (90.9M params).  This module
reimplements only the inference path needed for embeddings: CNN feature
extractor, post-projection, positional conv, 12 post-LN transformer blocks and
final layer norm.  Quantizer/contrastive heads are intentionally not loaded.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TransposeLast(nn.Module):
    """Fairseq helper: LayerNorm is applied on the channel axis."""

    def forward(self, x):
        return x.transpose(1, 2)


class _Attention(nn.Module):
    def __init__(self, embed_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, key_padding_mask=None):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, -1).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.heads, -1).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.heads, -1).transpose(1, 2)
        scale = math.sqrt(q.size(-1))
        weights = torch.matmul(q, k.transpose(-1, -2)) / scale
        if key_padding_mask is not None:
            weights = weights.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = F.softmax(weights, dim=-1)
        context = torch.matmul(weights, v).transpose(1, 2).contiguous()
        return self.out_proj(context.view(batch, length, -1))


class _EncoderLayer(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, heads: int) -> None:
        super().__init__()
        self.self_attn = _Attention(embed_dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x, padding_mask=None):
        residual = x
        x = self.self_attn(x, padding_mask)
        x = self.self_attn_layer_norm(x + residual)
        residual = x
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return self.final_layer_norm(x + residual)


def _sinusoidal_positions(length: int, dim: int) -> torch.Tensor:
    positions = torch.arange(length, dtype=torch.float32)[:, None]
    indices = torch.arange(dim // 2, dtype=torch.float32)[None, :]
    angle = positions / (10000.0 ** (2 * indices / dim))
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class ECG_FM_Encoder(nn.Module):
    """Feature extractor only; returns one 768-d vector per input segment."""

    def __init__(self, embed_dim: int = 768, ffn_dim: int = 3072, heads: int = 12,
                 layers: int = 12, n_leads: int = 12, pool: str = "mean") -> None:
        super().__init__()
        self.feature_extractor = nn.ModuleList([
            nn.Sequential(nn.Conv1d(n_leads, 256, 2, stride=2, bias=False),
                          _TransposeLast(), nn.LayerNorm(256), _TransposeLast(), nn.GELU()),
            nn.Sequential(nn.Conv1d(256, 256, 2, stride=2, bias=False), nn.GELU()),
            nn.Sequential(nn.Conv1d(256, 256, 2, stride=2, bias=False), nn.GELU()),
            nn.Sequential(nn.Conv1d(256, 256, 2, stride=2, bias=False), nn.GELU()),
        ])
        self.layer_norm = nn.LayerNorm(256)
        self.post_extract_proj = nn.Linear(256, embed_dim)
        self.conv_pos = nn.Conv1d(embed_dim, embed_dim, 128, groups=16, bias=True)
        self.encoder_layers = nn.ModuleList(
            [_EncoderLayer(embed_dim, ffn_dim, heads) for _ in range(layers)]
        )
        self.encoder_layer_norm = nn.LayerNorm(embed_dim)
        self.embed_dim = embed_dim
        self.pool = pool
        self.out_dim = embed_dim * (2 if pool == "concat" else 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, leads, samples) -- 5 s at 500 Hz in the original model
        for block in self.feature_extractor:
            x = block(x)
        x = self.post_extract_proj(self.layer_norm(x.transpose(1, 2)))
        residual = x
        padded = F.pad(x.transpose(1, 2), (64, 63))
        conv = self.conv_pos(padded).transpose(1, 2)
        conv = conv[:, :x.size(1)]
        x = F.gelu(conv) + residual
        length = x.size(1)
        positions = _sinusoidal_positions(length, self.embed_dim).to(x.device)
        x = x + positions
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.encoder_layer_norm(x)
        if self.pool == "concat":
            return torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=-1)
        return x.mean(dim=1)

    @classmethod
    def from_checkpoint(cls, path: str | Path, pool: str = "mean") -> "ECG_FM_Encoder":
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        cfg = checkpoint["cfg"]["model"]
        model = cls(
            embed_dim=int(cfg["encoder_embed_dim"]),
            ffn_dim=int(cfg["encoder_ffn_embed_dim"]),
            heads=int(cfg["encoder_attention_heads"]),
            layers=int(cfg["encoder_layers"]),
            n_leads=int(cfg["in_d"]),
            pool=pool,
        )
        state = checkpoint["model"]
        target = {}
        # feature extractor
        for block_index in range(4):
            target[f"feature_extractor.{block_index}.0.weight"] = (
                state[f"feature_extractor.conv_layers.{block_index}.0.weight"])
            if block_index == 0:
                target[f"feature_extractor.{block_index}.2.weight"] = (
                    state["feature_extractor.conv_layers.0.2.weight"])
                target[f"feature_extractor.{block_index}.2.bias"] = (
                    state["feature_extractor.conv_layers.0.2.bias"])
        target["layer_norm.weight"] = state["layer_norm.weight"]
        target["layer_norm.bias"] = state["layer_norm.bias"]
        for suffix in ("weight", "bias"):
            target[f"post_extract_proj.{suffix}"] = state[f"post_extract_proj.{suffix}"]
        # weight-normalised positional conv
        weight_v = state["conv_pos.pos_conv.0.weight_v"]
        weight_g = state["conv_pos.pos_conv.0.weight_g"]
        normalised = weight_v / weight_v.norm(dim=(1, 2), keepdim=True).clamp(min=1e-12)
        target["conv_pos.weight"] = normalised * weight_g
        target["conv_pos.bias"] = state["conv_pos.pos_conv.0.bias"]
        for layer_index in range(model.embed_dim and len(model.encoder_layers)):
            prefix = f"encoder.layers.{layer_index}."
            local = f"encoder_layers.{layer_index}."
            for role in ("k_proj", "v_proj", "q_proj", "out_proj"):
                for suffix in ("weight", "bias"):
                    target[local + f"self_attn.{role}.{suffix}"] = (
                        state[prefix + f"self_attn.{role}.{suffix}"])
            for suffix in ("weight", "bias"):
                target[local + f"self_attn_layer_norm.{suffix}"] = (
                    state[prefix + f"self_attn_layer_norm.{suffix}"])
                target[local + f"fc1.{suffix}"] = state[prefix + f"fc1.{suffix}"]
                target[local + f"fc2.{suffix}"] = state[prefix + f"fc2.{suffix}"]
                target[local + f"final_layer_norm.{suffix}"] = (
                    state[prefix + f"final_layer_norm.{suffix}"])
        for suffix in ("weight", "bias"):
            target[f"encoder_layer_norm.{suffix}"] = state[f"encoder.layer_norm.{suffix}"]
        model.load_state_dict(target, strict=True)
        model.eval()
        return model
