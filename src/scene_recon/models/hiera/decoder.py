"""Transformer decoder: the pixelNeRF decoder with Hiera-style transformer blocks instead of MLP blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scene_recon.models.hiera.attention import LocalRayAttention, PooledRayAttention
from scene_recon.models.pixelnerf.decoders import positional_encoding
from scene_recon.registry import DECODERS


@DECODERS.register("hiera_transformer")
class HieraTransformerDecoder(nn.Module):
    """Predicts color and density for the samples on each ray.

    The structure follows the pixelNeRF MLP decoder (``pixelnerf_mlp``), but
    the MLP blocks are replaced by transformer blocks that attend to other
    samples on the same ray:

    1. An input layer maps the image feature, the encoded point position and
       the ray direction (both in the source camera frame) to ``width`` channels.
    2. ``local_depth`` local blocks run on each source view separately. The
       ray is split into windows of ``window_size`` neighboring samples, and
       each sample attends to all samples in its window (itself included),
       like the mask units in Hiera's early stages.
    3. The features are averaged over the source views, so any number of
       views works. As in pixelNeRF, views that cannot see the point are
       included in the average.
    4. Adjacent pairs of samples are pooled once into one token,
       ``global_depth`` attention blocks run across the whole pooled ray, and
       each pooled token is combined with the original features of its two
       samples, like the pooling in Hiera's later stages.
    5. An output layer predicts RGB (sigmoid) and density (softplus).

    Samples must be ordered from near to far along each ray. The same decoder
    is used for the coarse and fine passes.
    """

    def __init__(
        self,
        num_features: int,
        width: int,
        num_heads: int,
        num_frequencies: int,
        window_size: int,
        local_depth: int,
        global_depth: int,
        mlp_ratio: float,
    ) -> None:
        """
        Args:
            num_features: Size of the image feature for each point (set by the model).
            width: Number of channels per token.
            num_heads: Number of attention heads per block. Must divide ``width``.
            num_frequencies: Number of frequencies in the positional encoding.
            window_size: Number of samples per window in the local blocks.
            local_depth: Number of local blocks (per view, before averaging).
            global_depth: Number of global blocks (after averaging).
            mlp_ratio: Hidden size of each block's MLP relative to ``width``.
        """
        super().__init__()
        self.width = width
        self.num_frequencies = num_frequencies
        position_size = 3 + 3 * 2 * num_frequencies
        direction_size = 3
        self.input_layer = nn.Linear(num_features + position_size + direction_size, width)
        self.local = LocalRayAttention(width, num_heads, window_size, local_depth, mlp_ratio)
        self.pooled = PooledRayAttention(width, num_heads, global_depth, mlp_ratio)
        self.output_norm = nn.LayerNorm(width)
        self.output_layer = nn.Linear(width, 4)  # red, green, blue, density

    def forward(self, features: Tensor, points_camera: Tensor, directions_camera: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            features: Image features at each point, shape (B, V, R, S, num_features):
                B scenes, V source views, R rays, S samples per ray from near to far.
            points_camera: Points in each source camera's frame, shape (B, V, R, S, 3).
            directions_camera: Ray directions in each source camera's frame, shape (B, V, R, S, 3).

        Returns:
            ``(rgb, density)`` with shapes (B, R, S, 3) and (B, R, S).
        """
        if features.dim() != 5:
            raise ValueError(
                "hiera_transformer needs the points of each ray together, ordered from near to far: features "
                f"of shape (B, V, R, S, C), as pixel_aligned_nerf passes them. Got shape {tuple(features.shape)}."
            )
        batch_size, num_views, num_rays, num_samples, _ = features.shape
        encoded_points = positional_encoding(points_camera, self.num_frequencies)
        x = self.input_layer(torch.cat([features, encoded_points, directions_camera], dim=-1))

        x = self.local(x.reshape(-1, num_samples, self.width))  # each view and ray separately
        x = x.reshape(batch_size, num_views, num_rays, num_samples, self.width).mean(dim=1)  # average over views
        x = self.pooled(x.reshape(-1, num_samples, self.width))
        x = x.reshape(batch_size, num_rays, num_samples, self.width)

        raw = self.output_layer(self.output_norm(x))
        return torch.sigmoid(raw[..., :3]), F.softplus(raw[..., 3])
