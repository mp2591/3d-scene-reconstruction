"""Training losses.

A loss takes the renders of every pass and the ground-truth colors, and
returns a dict of named scalar terms. ``"total"`` is back-propagated and the
other terms are only logged.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor

from scene_recon.models.base import LEVEL_COARSE, LEVEL_FINE
from scene_recon.registry import LOSSES
from scene_recon.structures import RenderOutput


@LOSSES.register("mse")
class PhotometricMSELoss:
    """Mean squared error between rendered and true pixel colors.

    Both the coarse and the fine render are supervised, as in NeRF.
    """

    def __init__(self, coarse_weight: float = 1.0, fine_weight: float = 1.0) -> None:
        self.level_weights = {LEVEL_COARSE: coarse_weight, LEVEL_FINE: fine_weight}

    def __call__(self, renders: dict[str, RenderOutput], target_rgb: Tensor) -> dict[str, Tensor]:
        """
        Args:
            renders: One ``RenderOutput`` per rendering pass, keyed by level name.
            target_rgb: Ground-truth colors of shape (B, R, 3).
        """
        terms = {f"mse_{level}": F.mse_loss(render.rgb, target_rgb) for level, render in renders.items()}
        terms["total"] = sum(self.level_weights[level] * terms[f"mse_{level}"] for level in renders)
        return terms
