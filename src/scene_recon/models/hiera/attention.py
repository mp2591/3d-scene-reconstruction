"""Attention building blocks of the Hiera transformer decoder.

The decoder works on the samples of each ray, ordered from near to far, as
Hiera works on the tokens of an image: first attention within small local
groups (``LocalRayAttention``), then pooling and attention across the whole,
shorter ray (``PooledRayAttention``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class AttentionBlock(nn.Module):
    """A pre-norm transformer block: multi-head self-attention, then an MLP, each with a residual.

    Attention is written out instead of calling
    ``F.scaled_dot_product_attention``: the decoder attends over very many
    short sequences (one per group of samples), a shape for which some fused
    GPU kernels fail once the batch exceeds 65,535 sequences.
    """

    def __init__(self, width: int, num_heads: int, mlp_ratio: float) -> None:
        """
        Args:
            width: Channels of every token.
            num_heads: Attention heads; must divide ``width``.
            mlp_ratio: Hidden width of the MLP, relative to ``width``.
        """
        super().__init__()
        if width % num_heads:
            raise ValueError(f"width ({width}) must be a multiple of num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.norm_attention = nn.LayerNorm(width)
        self.to_query_key_value = nn.Linear(width, 3 * width)
        self.to_output = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width)
        hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x: Tokens, shape (N, L, width).
            mask: Shape (N, L), True where a token may be attended to. Every
                row needs at least one True. ``None``: every token may be.

        Returns:
            Shape (N, L, width).
        """
        query, key, value = self.to_query_key_value(self.norm_attention(x)).chunk(3, dim=-1)
        x = x + self.to_output(_multi_head_attention(query, key, value, self.num_heads, mask))
        return x + self.mlp(self.norm_mlp(x))


def _multi_head_attention(query: Tensor, key: Tensor, value: Tensor, num_heads: int, mask: Tensor | None) -> Tensor:
    batch_size, length, width = query.shape
    head_width = width // num_heads

    def split_heads(tokens: Tensor) -> Tensor:  # (N, L, width) -> (N, heads, L, head_width)
        return tokens.reshape(batch_size, length, num_heads, head_width).transpose(1, 2)

    q, k, v = split_heads(query), split_heads(key), split_heads(value)
    scores = q @ k.transpose(-2, -1) / math.sqrt(head_width)  # (N, heads, L, L)
    if mask is not None:
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
    attended = scores.softmax(dim=-1) @ v
    return attended.transpose(1, 2).reshape(batch_size, length, width)


def _check_depth(name: str, depth: int) -> None:
    if not isinstance(depth, int) or depth < 0:
        raise ValueError(f"{name} must be a whole number of blocks, 0 or more, got {depth!r}.")


def _pad_samples(tokens: Tensor, length: int) -> Tensor:
    """Tokens of shape (N, S, width) with zeros added after the last sample, up to ``length`` samples.

    Tokens that need no zeros come back as they are: padding by nothing would
    still copy them, which costs hundreds of MB per chunk of rays.
    """
    missing = length - tokens.shape[1]
    return F.pad(tokens, (0, 0, 0, missing)) if missing > 0 else tokens


class LocalRayAttention(nn.Module):
    """Attention within groups of neighbouring samples, as in Hiera's first stages.

    The samples of each ray are cut into groups of ``window_size``
    consecutive samples, and each sample attends only to the samples of its
    own group, as Hiera's first stages attend only within a mask unit of the
    image. A ray whose length is not a whole number of groups is padded at
    its far end; padding is never attended to and is cut off the output.
    """

    def __init__(self, width: int, num_heads: int, window_size: int, depth: int, mlp_ratio: float) -> None:
        """
        Args:
            width: Channels of every token.
            num_heads: Attention heads.
            window_size: Samples per group.
            depth: Attention blocks; 0 passes the tokens through unchanged.
            mlp_ratio: Hidden width of the blocks' MLPs, relative to ``width``.
        """
        super().__init__()
        if not isinstance(window_size, int) or window_size < 1:
            raise ValueError(f"window_size must be a whole number of samples, 1 or more, got {window_size!r}.")
        _check_depth("local_depth", depth)
        self.window_size = window_size
        self.blocks = nn.ModuleList(AttentionBlock(width, num_heads, mlp_ratio) for _ in range(depth))

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Args:
            tokens: Shape (N, S, width): N rays with S samples each, ordered near to far.

        Returns:
            Shape (N, S, width).
        """
        num_rays, num_samples, width = tokens.shape
        window = self.window_size
        num_windows = -(-num_samples // window)  # rounded up
        padded_length = num_windows * window

        groups = _pad_samples(tokens, padded_length).reshape(num_rays * num_windows, window, width)
        mask = None
        if padded_length > num_samples:
            # Padding only ever fills part of the last group, so every group keeps a real sample to attend to.
            is_real = torch.arange(padded_length, device=tokens.device) < num_samples
            mask = is_real.reshape(1, num_windows, window).expand(num_rays, -1, -1).reshape(-1, window)
        for block in self.blocks:
            groups = block(groups, mask=mask)
        return groups.reshape(num_rays, padded_length, width)[:, :num_samples]


class PooledRayAttention(nn.Module):
    """Pooling, then attention across the whole ray, as in Hiera's later stages.

    1. Pool: each pair of neighbouring samples is merged into one token by a
       learnt linear map of the pair, halving the length of the ray (Hiera
       pools its tokens between stages). An odd last sample is merged with
       zeros.
    2. Global attention: every merged token attends to every other merged
       token of its ray, ``depth`` blocks.
    3. Unpool: each merged token is copied back to the two samples it came
       from and combined with their own tokens, so every sample gets its own
       output.
    """

    def __init__(self, width: int, num_heads: int, depth: int, mlp_ratio: float) -> None:
        """
        Args:
            width: Channels of every token.
            num_heads: Attention heads.
            depth: Attention blocks across the merged ray.
            mlp_ratio: Hidden width of the blocks' MLPs, relative to ``width``.
        """
        super().__init__()
        _check_depth("global_depth", depth)
        self.merge_norm = nn.LayerNorm(2 * width)
        self.merge = nn.Linear(2 * width, width)
        self.blocks = nn.ModuleList(AttentionBlock(width, num_heads, mlp_ratio) for _ in range(depth))
        self.unpool_norm_sample = nn.LayerNorm(width)
        self.unpool_norm_merged = nn.LayerNorm(width)
        self.unpool = nn.Linear(2 * width, width)

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Args:
            tokens: Shape (N, S, width): N rays with S samples each, ordered near to far.

        Returns:
            Shape (N, S, width).
        """
        num_rays, num_samples, width = tokens.shape
        padded_length = num_samples + num_samples % 2
        pairs = _pad_samples(tokens, padded_length).reshape(num_rays, padded_length // 2, 2 * width)
        merged = self.merge(self.merge_norm(pairs))
        for block in self.blocks:
            merged = block(merged)
        unpooled = merged.repeat_interleave(2, dim=1)[:, :num_samples]
        return tokens + self.unpool(
            torch.cat([self.unpool_norm_sample(tokens), self.unpool_norm_merged(unpooled)], dim=-1)
        )
