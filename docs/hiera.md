# Hiera-T and the Hiera transformer decoder

Two parts that plug into `pixel_aligned_nerf`, the pixelNeRF-style model
(project each 3D point into the source views, read the image features
there, decode them into colour and density):

- **`hiera`**, the Hiera-T image encoder, pretrained as a masked autoencoder;
- **`hiera_transformer`**, a decoder that follows pixelNeRF's decoder but
  uses Hiera-style transformer blocks along each ray instead of its MLP
  blocks.

With ConvNeXt V2-T as the other encoder and pixelNeRF's MLP as the other
decoder, the comparison trains the four combinations:

| Model config | Encoder | Decoder |
|---|---|---|
| `configs/models/convnextv2_mlp.yaml` | ConvNeXt V2-T | pixelNeRF's MLP (`pixelnerf_mlp`) |
| `configs/models/hiera_mlp.yaml` | Hiera-T | pixelNeRF's MLP |
| `configs/models/convnextv2_transformer.yaml` | ConvNeXt V2-T | Hiera transformer (`hiera_transformer`) |
| `configs/models/hiera_transformer.yaml` | Hiera-T | Hiera transformer |

Code: [`src/scene_recon/models/hiera/`](../src/scene_recon/models/hiera/).

```bash
scene-recon check-model --config configs/hiera_transformer_smoke_test.yaml   # random weights, seconds
scene-recon train --config configs/hiera_transformer_smoke_test.yaml         # CPU, synthetic spheres
scene-recon train --config configs/hiera_transformer_srn_cars.yaml           # needs the weights below
```

## Pretrained weights

The encoder loads the official Hiera-T weights pretrained as a masked
autoencoder on ImageNet-1k (`mae_in1k`; 60% of the 32x32-pixel mask units of
each photo hidden). Download them once and save the state dict:

```python
from pathlib import Path

import torch

Path("weights").mkdir(exist_ok=True)
model = torch.hub.load("facebookresearch/hiera", model="hiera_tiny_224", pretrained=True, checkpoint="mae_in1k")
torch.save(model.state_dict(), "weights/hiera_tiny_224_mae_in1k.pth")
```

(`pip install hiera-transformer` provides the same models without Torch Hub.)
The official checkpoint file itself, with its weights under `"model_state"`,
loads too, so it can also be downloaded directly (661 MB) and saved under
the same name:

```bash
mkdir -p weights
curl --fail -L -o weights/download.part https://dl.fbaipublicfiles.com/hiera/mae_hiera_tiny_224.pth \
  && mv weights/download.part weights/hiera_tiny_224_mae_in1k.pth
```

(`--fail` and the temporary name keep an error page from replacing a good file.)

The `state_dict()` of the `timm` Hiera-T loads as well: it uses the same
parameter names. Entries the encoder does not have (the classification
head, the MAE decoder) are ignored; a missing or wrongly shaped entry stops
the run with an explanation. All four stages are pretrained in these files,
so the fourth stage starts from the weights too.

Use a complete file, as above. With all four stages built, a file of
another Hiera variant fails the shape check, and a file with more blocks
than the encoder is refused. With only three stages built
(`stage_depths: [1, 2, 7]`), the first ten blocks of Hiera-S have the same
shapes as Hiera-T's, so the encoder tells the two apart by block 10, the
first block of Hiera-T's fourth stage: its attention must have the fourth
stage's width (Hiera-S continues its third stage there). A file with block 10
but no such evidence is refused. A file cut down to blocks 0 to 9 holds no
evidence either way and is loaded as it is, so do not cut files down: that
would also let a larger Hiera through.

`configs/models/hiera_mlp.yaml` (and `hiera_transformer.yaml`, which builds
on it) load them from `weights/hiera_tiny_224_mae_in1k.pth`, relative to the
directory the command is run from (normally the repository root; `weights/`
is ignored by git). Change `model.encoder.weights` to load them from
elsewhere. If the file is missing, a run stops before training anything, so
a model can't silently start from random weights. For the same reason the
setting is required: an encoder section without `weights` is an error.
`weights: null` starts from random weights on purpose; it is meant for tests,
as in `configs/hiera_transformer_smoke_test.yaml`.

The file is also needed to evaluate or profile a trained run, and to resume
one: the model is built first, loading these weights, and the checkpoint's
weights then replace them. (The ConvNeXt V2 runs likewise need timm's
download, cached after the first time.)

## Encoder: Hiera-T (`hiera`)

| Step | What happens |
|---|---|
| Normalise | ImageNet mean and standard deviation, as the weights expect. |
| Tokens | A 7x7 convolution with stride 4: one 96-channel token per 4x4 pixels, plus the learnt position embedding (resized from the 56x56 grid of pretraining to the image's grid). |
| Stage 1 (1 block) | Attention within mask units: 8x8 tokens = 32x32 pixels. 96 channels, 1/4 resolution. |
| Stage 2 (2 blocks) | Queries max-pooled 2x2; attention within mask units. 192 channels, 1/8. |
| Stage 3 (7 blocks) | Pooled again. The first block, which pools, still attends within mask units (as in the official code, the kind of attention changes one block after the stage); the other six attend globally. 384 channels, 1/16. |
| Stage 4 (2 blocks) | Pooled again; global attention. 768 channels, 1/32 (4x4 on a 128x128 image). Half of Hiera-T's weights: its most abstract, whole-image features. |
| Fuse (adapter) | Stage 2, 3 and 4 outputs resized bilinearly to the 1/4 grid, stacked with stage 1 (1,440 channels), 1x1 convolution to `num_features`. |

`stage_depths: [1, 2, 7]` builds only stages 1 to 3 (stacked to 672
channels), the encoder of the first Hiera runs, for comparing the model with
and without the fourth stage.

Parameters of the four models (`num_features: 256`):

| Model | Encoder backbone | Adapter | Decoder | Total |
|---|---|---|---|---|
| `convnextv2_mlp` | 27,864,960 | 368,896 | 2,781,700 | 31,015,556 |
| `hiera_mlp` | 27,139,680 | 368,896 | 2,781,700 | 30,290,276 |
| `convnextv2_transformer` | 27,864,960 | 368,896 | 2,978,308 | 31,212,164 |
| `hiera_transformer` | 27,139,680 | 368,896 | 2,978,308 | 30,486,884 |

The network is a re-implementation with the module names of the official
code. It follows the official code's token order ("unrolling"), which makes
pooling and mask-unit attention cheap reshapes; `tests/test_hiera.py`
checks that this order pools correctly and forms 32x32-pixel mask units.

**Image sides must be multiples of 32** (whole mask units). ShapeNet-SRN's
128x128 gives a 32x32 feature map with 4x4 mask units.

## Decoder: the Hiera transformer (`hiera_transformer`)

pixelNeRF's decoder turns what each source view shows of a 3D point into the
point's colour and density: a few fully connected blocks on each view alone,
an average over the views, a few more blocks, one output layer. Every point
is decoded on its own. The Hiera transformer decoder keeps this plan and its
inputs, and replaces each fully connected block with a transformer block
that also looks at the other samples of the point's ray. The blocks are
arranged as Hiera arranges its stages on an image: attention within small
local groups first, then pooling and attention across everything.

| Step | What happens | Config |
|---|---|---|
| 1. Input layer | As pixelNeRF's: the image feature at the point, the point's position (with sines and cosines) and the ray's direction, both in the source camera's frame, mapped to `width` channels. | `width: 256`, `num_frequencies: 6` |
| 2. Local blocks, each view alone | Every sample attends to the samples in its group of `window_size` neighbours along the ray, as Hiera's first stages attend within a mask unit. | `local_depth: 3`, `window_size: 8` |
| 3. Average over the views | As pixelNeRF's, so any number of views works. Like pixelNeRF's, it includes views that cannot see the point. | |
| 4. Pooled blocks | Neighbouring pairs of samples are merged into one token (a learnt linear map of the pair), the merged tokens attend across the whole ray, and each is copied back to its two samples and combined with their own tokens. Hiera likewise pools its tokens and attends globally in its later stages. | `global_depth: 2` |
| 5. Output layer | Red, green, blue (sigmoid) and density (softplus), as pixelNeRF's. | |

Every block is a standard pre-norm transformer block: multi-head
self-attention (`num_heads: 4`), then an MLP (`mlp_ratio: 2.0`), each with
a residual connection. The five blocks (three before the average, two
after) mirror pixelNeRF's five blocks (three before, two after), and the
decoder is about as large: 2,978,308 parameters against 2,781,700.
Attention costs little next to the blocks' MLPs: each sample attends to its
group of 8 in the local blocks, and each merged token to the 32 (coarse
pass, 64 samples) or 48 (fine pass, 96 samples) merged tokens of its ray in
the pooled blocks.

`pixel_aligned_nerf` hands the decoder the samples of each ray together,
ordered from near to far as the renderer gives them; the samples of one ray
never see another ray. One decoder serves both rendering passes (coarse
and fine), as the MLP decoder does.

## Decisions made in the implementation

- **The same inputs and average as pixelNeRF's decoder**, so that the
  `mlp` and `transformer` models differ in the blocks alone.
- **No separate position along the ray**: each sample's input already
  holds its position in the source camera's frame, its depth included.
- **Merging along the ray** is a learnt linear map of each pair of samples
  (as in Swin's patch merging), not Hiera's max-pooling. A ray with an odd
  number of samples has its last sample merged with zeros.
- **One output layer** for colour and density together, as pixelNeRF's.

## Training

Every part trains together from the first step, at the comparison's base
learning rate. Parameter groups: `encoder` (the pretrained backbone),
`adapter` (the 1x1 convolution that fuses the encoder's stages) and
`decoder`, both from scratch.

Evaluation renders full images in chunks of `renderer.ray_chunk_size` rays
(2048 in `configs/base.yaml`, the same for every run of a suite); lower it
for all runs if evaluation runs out of GPU memory.
