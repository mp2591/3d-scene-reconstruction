"""The Hiera-T image encoder, with its four stages fused into one feature map.

Hiera (Ryali et al., "Hiera: A Hierarchical Vision Transformer without the
Bells-and-Whistles", ICML 2023) is a vision transformer with no convolutions
apart from the patch embedding. The photo is cut into 4x4-pixel tokens that
pass through four stages of transformer blocks. In the first two stages each
token attends only to the tokens of its own mask unit (an 8x8-token, i.e.
32x32-pixel, square); the later stages attend across the whole photo.
Between stages the token grid halves in height and width (by max-pooling the
queries) while each token doubles its number of channels. Hiera-T was
pretrained as a masked autoencoder on ImageNet: 60% of the mask units of each
photo were hidden and the network learnt to fill them in.

This file re-implements the Hiera encoder with the module names of the
official code (``facebookresearch/hiera``, which ``timm`` also uses), so
official checkpoints load directly. All four stages are built by default:
their outputs (96, 192, 384 and 768 channels at 1/4, 1/8, 1/16 and 1/32 of
the photo's height and width) are resized to the 1/4 grid, stacked (1,440
channels) and turned into ``num_features`` channels by a 1x1 convolution, the
adapter. The fourth stage holds half of Hiera-T's weights and its most
abstract, whole-image features; on a 128x128 photo its grid is only 4x4.

Listing three ``stage_depths`` instead of four builds only the first three
stages (stacked to 672 channels): the encoder of the first HieraNeRF runs,
kept for comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from scene_recon.models.base import describe_pretrained_weights
from scene_recon.models.normalization import InputNormalization
from scene_recon.registry import ENCODERS, ConfigError

_PATCH_STRIDE = 4
"""Pixels per token along each axis."""

_Q_STRIDE = 2
"""How much the token grid shrinks along each axis between stages."""

_NUM_UNROLLS = 3
"""Number of unroll steps: one per stage transition of the four-stage Hiera.
It stays 3 when only three stages are built, because the token order it
produces is what the mask-unit attention of the pretrained weights works on."""

_MASK_UNIT_TOKENS = 8
"""Side of a mask unit in tokens at the first stage (8 tokens = 32 pixels)."""

_LAYER_NORM_EPS = 1e-6

IMAGE_SIZE_MULTIPLE = _PATCH_STRIDE * _Q_STRIDE**_NUM_UNROLLS
"""Image height and width must be multiples of this (32 pixels)."""


class DropPath(nn.Module):
    """Stochastic depth: drops a whole residual branch for random images during training."""

    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MaskUnitAttention(nn.Module):
    """Multi-head attention, either within each mask unit or across all tokens.

    The tokens arrive "unrolled" (see ``unroll``), so the tokens of one mask
    unit are those whose index has the same remainder modulo the number of
    mask units, and max-pooling the queries over the leading quarter-blocks
    of the sequence is a 2x2 max-pool in image space.
    """

    def __init__(
        self, dim: int, dim_out: int, heads: int, q_stride: int, window_size: int, use_mask_unit_attn: bool
    ) -> None:
        super().__init__()
        self.dim_out = dim_out
        self.heads = heads
        self.head_dim = dim_out // heads
        self.q_stride = q_stride
        self.window_size = window_size
        self.use_mask_unit_attn = use_mask_unit_attn
        self.qkv = nn.Linear(dim, 3 * dim_out)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_tokens, _ = x.shape
        num_windows = num_tokens // (self.q_stride * self.window_size) if self.use_mask_unit_attn else 1

        qkv = self.qkv(x).reshape(batch_size, -1, num_windows, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(3, 0, 4, 2, 1, 5)  # each (B, heads, windows, tokens per window, head_dim)
        if self.q_stride > 1:
            q = q.reshape(batch_size, self.heads, num_windows, self.q_stride, -1, self.head_dim).max(dim=3).values

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 3).reshape(batch_size, -1, self.dim_out)
        return self.proj(x)


class HieraBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        heads: int,
        mlp_ratio: float,
        drop_path: float,
        q_stride: int,
        window_size: int,
        use_mask_unit_attn: bool,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out
        self.norm1 = nn.LayerNorm(dim, eps=_LAYER_NORM_EPS)
        self.attn = MaskUnitAttention(dim, dim_out, heads, q_stride, window_size, use_mask_unit_attn)
        self.norm2 = nn.LayerNorm(dim_out, eps=_LAYER_NORM_EPS)
        self.mlp = Mlp(dim_out, int(dim_out * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

    def forward(self, x: Tensor) -> Tensor:
        x_norm = self.norm1(x)
        if self.dim != self.dim_out:
            # The residual path is projected and pooled like the queries.
            x = _max_pool_tokens(self.proj(x_norm), self.attn.q_stride)
        x = x + self.drop_path(self.attn(x_norm))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim_out: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim_out, kernel_size=7, stride=_PATCH_STRIDE, padding=3)

    def forward(self, images: Tensor) -> Tensor:
        return self.proj(images)  # (N, C, H / 4, W / 4)


class HieraBackbone(nn.Module):
    """The stages of Hiera (four, or the first three). Its parameter names match the official checkpoints."""

    def __init__(
        self,
        embed_dim: int = 96,
        num_heads: int = 1,
        stage_depths: Sequence[int] = (1, 2, 7, 2),
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        pretrain_image_size: int = 224,
    ) -> None:
        super().__init__()
        if len(stage_depths) not in (3, 4):
            raise ConfigError(
                "stage_depths must list the depths of Hiera's four stages, or of its first three, "
                f"got {stage_depths}."
            )
        if any(int(depth) < 1 for depth in stage_depths):
            raise ConfigError(f"Every stage needs at least one block, got stage_depths {stage_depths}.")
        if not 0.0 <= drop_path_rate < 1.0:  # also rejects NaN
            raise ConfigError(f"drop_path_rate must be at least 0 and below 1, got {drop_path_rate}.")
        num_stages = len(stage_depths)
        mask_unit_attention = (True, True, False, False)
        flat_q_stride = _Q_STRIDE**2

        self.stage_ends = [sum(stage_depths[: index + 1]) - 1 for index in range(num_stages)]
        # The first block of every stage after the first pools its queries.
        q_pool_blocks = [end + 1 for end in self.stage_ends[:-1]]
        depth = sum(stage_depths)

        self.patch_embed = PatchEmbed(embed_dim)
        self.pretrain_grid = pretrain_image_size // _PATCH_STRIDE
        self.pos_embed = nn.Parameter(torch.zeros(1, self.pretrain_grid**2, embed_dim))

        # In double precision, so a rate just below 1 does not round up to 1 (which would divide by zero).
        drop_path_rates = torch.linspace(0, drop_path_rate, depth, dtype=torch.float64).tolist()
        flat_mask_unit_size = _MASK_UNIT_TOKENS**2
        dim, heads, stage = embed_dim, num_heads, 0
        self.blocks = nn.ModuleList()
        self.stage_channels = []
        for index in range(depth):
            dim_out = dim
            # As in the official code, the kind of attention lags one block
            # behind the stage: the first block of a stage pools its queries
            # and still attends within mask units like the previous stage.
            use_mask_unit_attn = mask_unit_attention[stage]
            if index - 1 in self.stage_ends:
                dim_out = dim * 2
                heads = heads * 2
                stage += 1
                if index in q_pool_blocks:
                    flat_mask_unit_size //= flat_q_stride
            self.blocks.append(
                HieraBlock(
                    dim=dim,
                    dim_out=dim_out,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path_rates[index],
                    q_stride=flat_q_stride if index in q_pool_blocks else 1,
                    window_size=flat_mask_unit_size,
                    use_mask_unit_attn=use_mask_unit_attn,
                )
            )
            dim = dim_out
            if index in self.stage_ends:
                self.stage_channels.append(dim)
        self._pools_before_block = [sum(block <= index for block in q_pool_blocks) for index in range(depth)]

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(_init_weights)

    def forward(self, images: Tensor) -> list[Tensor]:
        """
        Args:
            images: Normalised images of shape (N, 3, H, W); H and W multiples of 32.

        Returns:
            The outputs of the stages, for Hiera-T of shapes (N, 96, H/4, W/4),
            (N, 192, H/8, W/8), (N, 384, H/16, W/16) and (N, 768, H/32, W/32);
            the last is left out when only three stages are built.
        """
        tokens = self.patch_embed(images)
        grid = (tokens.shape[-2], tokens.shape[-1])
        tokens = tokens.flatten(2).transpose(1, 2) + self._position_embedding(grid)
        tokens = unroll(tokens, grid)

        outputs = []
        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            if index in self.stage_ends:
                outputs.append(reroll(tokens, grid, self._pools_before_block[index]))
        return outputs

    def _position_embedding(self, grid: tuple[int, int]) -> Tensor:
        """The learnt position embedding, resized from the pretraining grid if needed."""
        if grid == (self.pretrain_grid, self.pretrain_grid):
            return self.pos_embed
        embedding = self.pos_embed.reshape(1, self.pretrain_grid, self.pretrain_grid, -1).permute(0, 3, 1, 2)
        embedding = F.interpolate(embedding, size=grid, mode="bicubic", align_corners=False)
        return embedding.flatten(2).transpose(1, 2)


@ENCODERS.register("hiera")
class HieraEncoder(nn.Module):
    """Hiera-T, with its stage outputs fused into one feature map per image.

    The output has ``num_features`` channels at 1/4 of the image's height and
    width. Image height and width must be multiples of 32 (128x128
    ShapeNet-SRN images give a 32x32 feature map).

    Parameters are split for the optimiser: ``backbone`` holds the pretrained
    Hiera weights, ``adapter`` the 1x1 convolution that is trained from scratch.
    """

    feature_offset = 1.5
    """Pixels by which the feature grid sits up and to the left of an even tiling of the image.

    The patch embedding (7x7 convolution, stride 4, padding 3) centres token j
    on pixel 4j, at image coordinate 4j + 0.5, where an even tiling would put
    it at 4j + 2. The later stages pool 2x2 blocks of tokens and are resized
    back onto this grid, so the fused map keeps it. Feature lookups pass this
    value to ``sample_features_at_pixels``.
    """

    def __init__(
        self,
        weights: str | None,
        num_features: int = 256,
        input_normalization: str = "imagenet",
        embed_dim: int = 96,
        num_heads: int = 1,
        stage_depths: Sequence[int] = (1, 2, 7, 2),
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        pretrain_image_size: int = 224,
    ) -> None:
        """
        Args:
            weights: Path to a Hiera checkpoint (see ``docs/hiera_nerf.md``), or
                ``None`` to start from random weights (tests only). Required, so
                that leaving it out of a config cannot start from random weights
                by accident.
            num_features: Channels of the output feature map.
            input_normalization: How images are normalised first. The official
                Hiera weights expect ``"imagenet"``.
            embed_dim: Channels of the first stage (96 for Hiera-T).
            num_heads: Attention heads of the first stage (1 for Hiera-T);
                doubled at each stage.
            stage_depths: Blocks in each stage: (1, 2, 7, 2) for Hiera-T. Three
                numbers, such as (1, 2, 7), build only the first three stages.
            mlp_ratio: Hidden width of each block's MLP, relative to its channels.
            drop_path_rate: Stochastic depth rate of the last block, rising linearly from 0.
            pretrain_image_size: Image size of the pretraining, which fixes the
                size of the stored position embedding (224 for the official weights).
        """
        super().__init__()
        self.num_features = num_features
        self.normalize = InputNormalization(input_normalization)
        self.backbone = HieraBackbone(
            embed_dim=embed_dim,
            num_heads=num_heads,
            stage_depths=stage_depths,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            pretrain_image_size=pretrain_image_size,
        )
        self.pretrained_weights = None
        if weights is not None:
            load_hiera_weights(self.backbone, weights)
            self.pretrained_weights = describe_pretrained_weights(weights, self.backbone)
        self.adapter = nn.Conv2d(sum(self.backbone.stage_channels), num_features, kernel_size=1)

    def forward(self, images: Tensor) -> Tensor:
        """
        Args:
            images: Shape (N, 3, H, W), values in [0, 1]; H and W multiples of 32.

        Returns:
            Feature maps of shape (N, num_features, H / 4, W / 4).
        """
        height, width = images.shape[-2:]
        if height % IMAGE_SIZE_MULTIPLE or width % IMAGE_SIZE_MULTIPLE:
            raise ValueError(
                f"The Hiera encoder needs image sides that are multiples of {IMAGE_SIZE_MULTIPLE} pixels "
                f"(whole mask units), got {height}x{width}."
            )
        stages = self.backbone(self.normalize(images))
        size = stages[0].shape[-2:]
        resized = [stages[0]] + [
            F.interpolate(stage, size=size, mode="bilinear", align_corners=False) for stage in stages[1:]
        ]
        return self.adapter(torch.cat(resized, dim=1))


# ------------------------------------------------------------------ token order


def unroll(tokens: Tensor, grid: tuple[int, int]) -> Tensor:
    """Reorder tokens from row-major order into Hiera's "unrolled" order.

    Each step moves the position within every 2x2 block to the front of the
    sequence. After the steps, token ``n`` has index
    ``n = s1 * N/4 + s2 * N/16 + s3 * N/64 + (row-major index in the 1/8 grid)``,
    where ``s1, s2, s3`` are its positions within the nested 2x2 blocks. So:

    * max-pooling over the four quarters of the sequence is a 2x2 max-pool of
      the image, and the result is unrolled the same way, one step fewer;
    * the tokens of one 8x8 mask unit are those with the same index modulo N/64.

    Args:
        tokens: Shape (B, H * W, C) in row-major order over ``grid``.
        grid: (H, W), both multiples of 8.

    Returns:
        Shape (B, H * W, C).
    """
    batch_size, num_tokens, channels = tokens.shape
    height, width = grid
    x = tokens.reshape(batch_size, height, width, channels)
    for _ in range(_NUM_UNROLLS):
        height, width = height // _Q_STRIDE, width // _Q_STRIDE
        x = x.reshape(-1, height, _Q_STRIDE, width, _Q_STRIDE, channels)
        x = x.permute(0, 2, 4, 1, 3, 5).flatten(0, 2)  # the 2x2 position joins the batch dimension
    return x.reshape(batch_size, num_tokens, channels)


def reroll(tokens: Tensor, grid: tuple[int, int], num_pools: int) -> Tensor:
    """Turn unrolled tokens back into an image-shaped feature map.

    Args:
        tokens: Shape (B, N, C), unrolled, after ``num_pools`` 2x2 poolings
            of a token grid of size ``grid`` (so N = H * W / 4**num_pools).
        grid: (H, W) of the token grid before any pooling.
        num_pools: Number of poolings so far.

    Returns:
        Shape (B, C, H / 2**num_pools, W / 2**num_pools).
    """
    batch_size, num_tokens, channels = tokens.shape
    scale = _Q_STRIDE**num_pools
    height, width = grid[0] // scale, grid[1] // scale
    # After pooling, token j stands for the block of the original token
    # unrolled to position j (the one with s1 = ... = s_k = 0).
    original = token_order(grid, tokens.device)[:num_tokens]
    cell = (original // grid[1]) // scale * width + (original % grid[1]) // scale
    feature_map = tokens[:, torch.argsort(cell)]
    return feature_map.transpose(1, 2).reshape(batch_size, channels, height, width)


def token_order(grid: tuple[int, int], device: torch.device | str | None = None) -> Tensor:
    """For each unrolled position, the row-major index of the token found there. Shape (H * W,)."""
    num_tokens = grid[0] * grid[1]
    indices = torch.arange(num_tokens, device=device).view(1, num_tokens, 1)
    return unroll(indices, grid).reshape(num_tokens)


def _max_pool_tokens(x: Tensor, stride: int) -> Tensor:
    """2x2 max-pool of unrolled tokens: the maximum over the four quarters of the sequence."""
    return x.reshape(x.shape[0], stride, -1, x.shape[-1]).max(dim=1).values


def _init_weights(module: nn.Module) -> None:
    """The initialisation of the official code, used when no checkpoint is loaded."""
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.constant_(module.bias, 0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0.02)
        nn.init.constant_(module.weight, 1.0)


# ------------------------------------------------------------------ pretrained weights


def load_hiera_weights(backbone: HieraBackbone, path: str | Path) -> None:
    """Load official Hiera weights into the backbone.

    Accepts a plain state dict (``model.state_dict()`` of the official or the
    ``timm`` Hiera) or an official checkpoint file, which stores it under
    ``"model_state"``. Keys the backbone does not have (the classification
    head, the masked-autoencoder decoder, and the fourth stage when only three
    are built) are ignored. Every key the backbone does have must be present
    with the right shape.

    With all four stages built, a file with more blocks than the backbone is
    refused: no Hiera has a fifth stage, so its fourth stage is longer than
    configured. With three stages, weights with a longer third stage (Hiera-S has 11 blocks there, Hiera-T
    7) have the same first ten blocks and would load as a truncated network,
    so the file must also show where its third stage ends: either it stops
    after the backbone's last block, or the next block's attention has the
    width of the fourth stage. Anything else is refused; see
    ``_check_third_stage_ends_with_the_backbone``.

    Raises:
        ConfigError: If the file is missing or does not fit the backbone.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Hiera weights not found: {path}. See docs/hiera_nerf.md for how to get them.")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - any unpickling failure gets the same advice
        raise ConfigError(
            f"Could not read Hiera weights from {path} ({error}). Save the bare state dict instead: "
            "torch.save(model.state_dict(), path)."
        ) from error

    state = checkpoint
    for key in ("model_state", "state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ConfigError(
            f"The Hiera weights in {path} are not a state dict (the file holds a {type(state).__name__}). "
            "Save one with torch.save(model.state_dict(), path)."
        )
    state = {str(key).removeprefix("module."): value for key, value in state.items()}

    expected = backbone.state_dict()
    missing = [key for key in expected if key not in state]
    if missing:
        raise ConfigError(
            f"The Hiera weights in {path} lack {len(missing)} entries the encoder needs "
            f"(e.g. {', '.join(missing[:3])}). Are they Hiera-T weights?"
        )
    not_tensors = [f"{key} ({type(state[key]).__name__})" for key in expected if not isinstance(state[key], Tensor)]
    if not_tensors:
        raise ConfigError(
            f"The Hiera weights in {path} have entries that are not a tensor: {', '.join(not_tensors[:3])}."
        )
    mismatched = [
        f"{key}: {tuple(state[key].shape)} instead of {tuple(value.shape)}"
        for key, value in expected.items()
        if state[key].shape != value.shape
    ]
    if mismatched:
        raise ConfigError(
            f"The Hiera weights in {path} do not fit the encoder's shape ({'; '.join(mismatched[:3])}). "
            "Check embed_dim, num_heads, stage_depths and pretrain_image_size."
        )
    _check_third_stage_ends_with_the_backbone(state, backbone, path)
    backbone.load_state_dict({key: state[key] for key in expected})


def _check_third_stage_ends_with_the_backbone(state: dict, backbone: HieraBackbone, path: Path) -> None:
    """Raise unless the file shows that its third stage ends where the backbone's does.

    Accepted: a file with no blocks after the backbone's last one, or one
    whose next block has the attention of the fourth stage's first block.
    With C channels in the third stage, that attention maps C channels to
    3 x 2C (queries, keys and values of twice the width); a third-stage
    block maps C to 3 x C. The weight decides, or the bias if the file has
    no weight entry. A file that shows neither, or shows something else
    (another shape, or an entry that is not a tensor), is refused rather
    than guessed at.

    A file that stops after the backbone's last block holds no such
    evidence, so it is accepted as it is: trimming the weights of another
    variant (such as Hiera-S) to the backbone's length would hide the
    difference. docs/hiera_nerf.md asks for complete files for this reason.
    """
    num_blocks = len(backbone.blocks)
    block_numbers = {_block_number(key) for key in state} - {None}
    if not any(number >= num_blocks for number in block_numbers):
        return  # the file stops where the backbone does
    if len(backbone.stage_channels) == 4:
        raise ConfigError(
            f"The Hiera weights in {path} have blocks after the encoder's last one (block {num_blocks - 1}), "
            "although the encoder builds all four of Hiera's stages, so their fourth stage is longer. "
            "Do they match the encoder's stage_depths?"
        )

    width = backbone.stage_channels[-1]
    weight_key, bias_key = f"blocks.{num_blocks}.attn.qkv.weight", f"blocks.{num_blocks}.attn.qkv.bias"
    if weight_key in state:
        evidence, stage_4_shape, stage_3_shape = state[weight_key], (3 * 2 * width, width), (3 * width, width)
    elif bias_key in state:
        evidence, stage_4_shape, stage_3_shape = state[bias_key], (3 * 2 * width,), (3 * width,)
    else:
        evidence = stage_4_shape = stage_3_shape = None
    shape = tuple(evidence.shape) if isinstance(evidence, Tensor) else None
    starts_stage_4 = shape is not None and shape == stage_4_shape
    continues_stage_3 = shape is not None and shape == stage_3_shape

    if continues_stage_3:
        raise ConfigError(
            f"The Hiera weights in {path} have a longer third stage than the encoder: their block {num_blocks} "
            "continues the third stage instead of starting the fourth. Do they match the encoder's stage_depths? "
            "(Hiera-S, for example, has 11 blocks in its third stage; Hiera-T has 7.)"
        )
    if not starts_stage_4:
        raise ConfigError(
            f"The Hiera weights in {path} have entries for blocks after the encoder's last one, but block "
            f"{num_blocks}'s attention does not show whether it starts the fourth stage, as the encoder expects, "
            "or continues the third. Save the complete state dict of the Hiera model that matches the encoder's "
            "settings with torch.save(model.state_dict(), path); for the default Hiera-T settings, the official "
            "file in docs/hiera_nerf.md works. Do not cut the file down to fewer blocks: that would also let "
            "the weights of a larger Hiera through."
        )


def _block_number(key: str) -> int | None:
    """The block a state-dict key belongs to ("blocks.10.attn.qkv.weight" -> 10), or None."""
    parts = key.split(".")
    if len(parts) > 2 and parts[0] == "blocks" and parts[1].isdigit():
        return int(parts[1])
    return None
