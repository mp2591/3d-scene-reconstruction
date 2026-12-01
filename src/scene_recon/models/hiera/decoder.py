"""The Hiera transformer decoder: pixelNeRF's decoder with Hiera-style transformer blocks instead of MLP blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scene_recon.models.hiera.attention import LocalRayAttention, PooledRayAttention
from scene_recon.models.pixelnerf.decoders import positional_encoding
from scene_recon.registry import DECODERS


@DECODERS.register("hiera_transformer")
class HieraTransformerDecoder(nn.Module):
    """Predicts colour and density for the 3D points of each ray from what each source view shows.

    It follows the plan of pixelNeRF's decoder (``pixelnerf_mlp``): the same
    inputs, a few blocks on each source view alone, an average over the
    views, a few more blocks and one output layer. The difference is the
    blocks: transformer blocks that also look at the other samples of the
    point's ray, arranged as Hiera arranges its stages on an image.

    1. Input layer, as pixelNeRF's: the image feature at the point, the
       point's position (with sines and cosines) and the ray's direction,
       both in the source camera's frame, mapped to ``width`` channels.
    2. Local blocks (``local_depth``), each view on its own: every sample
       attends to the samples in its group of ``window_size`` neighbours
       along the ray, as Hiera's first stages attend within a mask unit.
    3. Average over the views, as pixelNeRF's, so any number of views works.
       Like pixelNeRF's, it includes views that cannot see the point.
    4. Pooled blocks (``global_depth``): neighbouring pairs of samples are
       merged into one token, the merged tokens attend across the whole ray,
       and each is copied back to its two samples, as Hiera pools its tokens
       and attends globally in its later stages.
    5. Output layer: red, green, blue (sigmoid) and density (softplus), as pixelNeRF's.

    The points of each ray must come ordered from near to far, as the
    renderer gives them. The same decoder serves both rendering passes.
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
            num_features: Size of the image feature vector for each point; set by the model.
            width: Channels of every token.
            num_heads: Attention heads in every block; must divide ``width``.
            num_frequencies: Sine and cosine frequencies that encode positions (as ``pixelnerf_mlp``).
            window_size: Samples per local group in the local blocks.
            local_depth: Blocks on each view alone, before the average.
            global_depth: Blocks across the pooled ray, after the average.
            mlp_ratio: Hidden width of every block's MLP, relative to ``width``.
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

        x = self.local(x.reshape(-1, num_samples, self.width))  # every view of every ray on its own
        x = x.reshape(batch_size, num_views, num_rays, num_samples, self.width).mean(dim=1)  # average over views
        x = self.pooled(x.reshape(-1, num_samples, self.width))
        x = x.reshape(batch_size, num_rays, num_samples, self.width)

        raw = self.output_layer(self.output_norm(x))
        return torch.sigmoid(raw[..., :3]), F.softplus(raw[..., 3])
