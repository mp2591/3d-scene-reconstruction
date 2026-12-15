# Suite report: proposal_comparison

Updated 2026-12-03 09:56. Bold marks the best value of each quality metric.

## Status and cost

| Run | Status | Training steps | Training time (h:mm) | Parameters | Rendering FPS |
|---|---|--:|--:|--:|--:|
| convnextv2_mlp | evaluated | 400,000 | 18:46 | 31.02 M | 7.11 |
| hiera_mlp | evaluated | 400,000 | 18:04 | 30.29 M | 7.19 |
| convnextv2_transformer | evaluated | 400,000 | 24:08 | 31.21 M | 3.90 |
| hiera_transformer | evaluated | 400,000 | 23:44 | 30.49 M | 3.92 |

Runs trained at the same time (`parallel_runs` in the suite file) shared the GPU, so their training times are not each model's speed alone. Rendering FPS is measured one run at a time.

## What differs between runs

Every setting not listed here is identical for all runs. The measurement settings (evaluation, validation, profiling, the validation and test data, and renderer.ray_chunk_size) are always identical; the suite does not start otherwise.
All runs were trained on identical data, step for step, as their checkpoints confirm.

| Setting | convnextv2_mlp | hiera_mlp | convnextv2_transformer | hiera_transformer |
|---|---|---|---|---|
| `model.encoder.name` | `convnextv2` | `hiera` | `convnextv2` | `hiera` |
| `model.encoder.model_name` | `convnextv2_tiny.fcmae` | – | `convnextv2_tiny.fcmae` | – |
| `model.encoder.pretrained` | `true` | – | `true` | – |
| `model.decoder.name` | `pixelnerf_mlp` | `pixelnerf_mlp` | `hiera_transformer` | `hiera_transformer` |
| `model.decoder.hidden_width` | `512` | `512` | – | – |
| `model.decoder.num_blocks` | `5` | `5` | – | – |
| `model.decoder.pool_after_block` | `3` | `3` | – | – |
| `model.encoder.weights` | – | `weights/hiera_tiny_224_mae_in1k.pth` | – | `weights/hiera_tiny_224_mae_in1k.pth` |
| `model.encoder.embed_dim` | – | `96` | – | `96` |
| `model.encoder.num_heads` | – | `1` | – | `1` |
| `model.encoder.stage_depths` | – | `[1, 2, 7, 2]` | – | `[1, 2, 7, 2]` |
| `model.encoder.mlp_ratio` | – | `4.0` | – | `4.0` |
| `model.encoder.pretrain_image_size` | – | `224` | – | `224` |
| `model.encoder.drop_path_rate` | – | `0.0` | – | `0.0` |
| `model.decoder.width` | – | – | `256` | `256` |
| `model.decoder.num_heads` | – | – | `4` | `4` |
| `model.decoder.window_size` | – | – | `8` | `8` |
| `model.decoder.local_depth` | – | – | `3` | `3` |
| `model.decoder.global_depth` | – | – | `2` | `2` |
| `model.decoder.mlp_ratio` | – | – | `2.0` | `2.0` |
| pretrained weights recorded in the checkpoint | `encoder: timm convnextv2_tiny.fcmae 006e4da43804` | `encoder: hiera_tiny_224_mae_in1k.pth 2601aeb234b3` | `encoder: timm convnextv2_tiny.fcmae 006e4da43804` | `encoder: hiera_tiny_224_mae_in1k.pth 2601aeb234b3` |

## Quality with 1 input view

| Run | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|--:|--:|--:|
| convnextv2_mlp | 23.73 | 0.907 | 0.125 |
| hiera_mlp | 23.37 | 0.900 | 0.132 |
| convnextv2_transformer | **23.90** | **0.908** | **0.124** |
| hiera_transformer | 23.19 | 0.898 | 0.134 |

## Quality with 2 input views

| Run | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|--:|--:|--:|
| convnextv2_mlp | 25.88 | 0.933 | 0.103 |
| hiera_mlp | 25.42 | 0.927 | 0.109 |
| convnextv2_transformer | **25.97** | **0.933** | **0.100** |
| hiera_transformer | 25.40 | 0.926 | 0.111 |

## Paired comparison with convnextv2_mlp

Every model is evaluated on the same test scenes, so runs are compared scene by scene: for each scene, a run's score minus convnextv2_mlp's, averaged over the scenes, with its 95% confidence interval. A run is called better or worse only when the interval excludes zero.

### 1 input view

| Run | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| hiera_mlp | -0.36 [-0.58, -0.13] worse | -0.006 [-0.009, -0.004] worse | +0.007 [+0.005, +0.009] worse |
| convnextv2_transformer | +0.17 [+0.05, +0.30] better | +0.001 [-0.000, +0.003] no clear difference | -0.001 [-0.003, +0.000] no clear difference |
| hiera_transformer | -0.54 [-0.84, -0.23] worse | -0.009 [-0.013, -0.006] worse | +0.009 [+0.006, +0.012] worse |

### 2 input views

| Run | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| hiera_mlp | -0.46 [-0.60, -0.32] worse | -0.006 [-0.008, -0.004] worse | +0.006 [+0.005, +0.008] worse |
| convnextv2_transformer | +0.09 [-0.01, +0.18] no clear difference | +0.000 [-0.001, +0.001] no clear difference | -0.003 [-0.004, -0.002] better |
| hiera_transformer | -0.48 [-0.64, -0.33] worse | -0.007 [-0.009, -0.006] worse | +0.008 [+0.006, +0.010] worse |

## Figures

### Quality against the number of input views

![Quality against the number of input views](plots/metrics_vs_source_views.png)

### Quality against rendering speed

![Quality against rendering speed](plots/quality_vs_speed.png)

### Training curves

![Training curves](plots/training_curves.png)

### Renders with 1 input view

![Renders with 1 input view](plots/renders_1_source_views.png)

### Renders with 2 input views

![Renders with 2 input views](plots/renders_2_source_views.png)

