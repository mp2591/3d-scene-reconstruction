"""Hiera-T and the Hiera transformer decoder.

* ``encoder.py``: the Hiera-T image encoder (registered as ``hiera``), whose
  four stages are fused into one feature map per image.
* ``attention.py``: the attention blocks along each ray, local and pooled.
* ``decoder.py``: the Hiera transformer decoder (``hiera_transformer``),
  pixelNeRF's decoder with these blocks instead of its MLP blocks.

Both plug into the ``pixel_aligned_nerf`` model, with any encoder or decoder.
See ``docs/hiera.md``.
"""
