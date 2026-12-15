# Sparse-View 3D Scene Reconstruction

This is the code for our final project on sparse-view 3D reconstruction. Our
models are neural radiance fields (NeRFs). A NeRF predicts the color and density
(how solid it is) of a 3D point. Our models follow pixelNeRF. They look at one
or two photos of an object they have never seen and render it from new
viewpoints. They do not need to be trained again for each new object.

We test whether newer image encoders and decoders improve a pixelNeRF-style
model. We use two encoders, ConvNeXt V2-T and Hiera-T. Both were pretrained on
ImageNet by hiding parts of images and learning to fill them in (FCMAE and MAE).
We use two decoders, a simplified version of pixelNeRF's MLP and a Hiera-style
transformer decoder. All four combinations are trained with the same recipe on
ShapeNet-SRN Cars. We compare them on image quality, training time and
rendering speed. Our report, `final_report.pdf` (in the submission zip next to
this folder), describes the method and the results.

## Team

| Member | Role |
|---|---|
| Jean Kwon | ConvNeXt V2-T encoder, MLP decoder |
| Christopher Ormsbee | Hiera-T encoder, first Hiera attention decoder |
| Mit Patel | Training and evaluation pipeline, transformer decoder, running the experiments |

## Results

These are test results on the first 50 cars of the ShapeNet-SRN Cars test
split, after 400,000 training steps. "1 view" means the model gets one source
view (input photo), view 64. "2 views" means it gets views 64 and 104. These are
the same source views as in pixelNeRF's released evaluation code. All the other
views of each car are scored.

| Model | Run name | Params (M) | FPS | PSNR (1 view) | SSIM (1 view) | LPIPS (1 view) | PSNR (2 views) | SSIM (2 views) | LPIPS (2 views) | Training hours |
|---|---|---|---|---|---|---|---|---|---|---|
| ConvNeXt V2-MLP | `convnextv2_mlp` | 31.02 | 7.11 | 23.73 | 0.907 | 0.125 | 25.88 | 0.933 | 0.103 | 18.8 |
| Hiera-MLP | `hiera_mlp` | 30.29 | 7.19 | 23.37 | 0.900 | 0.132 | 25.42 | 0.927 | 0.109 | 18.1 |
| ConvNeXt V2-Transformer | `convnextv2_transformer` | 31.21 | 3.90 | 23.90 | 0.908 | 0.124 | 25.97 | 0.933 | 0.100 | 24.1 |
| Hiera-Transformer | `hiera_transformer` | 30.49 | 3.92 | 23.19 | 0.898 | 0.134 | 25.40 | 0.926 | 0.111 | 23.7 |

PSNR and SSIM measure how close the rendered image is to the true image
(higher is better). LPIPS measures how different the two images look to a
neural network (lower is better). FPS (frames per second) is the rendering
speed. It is measured with one model on the GPU at a time, at 128 x 128 with 1
source view. Encoding the source view is not included. The four models were
trained at the same time on one NVIDIA GH200, so they shared the GPU. Their
training hours are not the time each model would need alone. We did not
retrain pixelNeRF and TransNeRF. The report uses the numbers from their
papers.

## Setup

You need Python 3.10 or newer. The full experiment needs an NVIDIA GPU with
enough memory to train the four models at once. We used a GH200 with 96 GB.
The tests and the smoke tests (short runs that check that everything works)
run on a CPU.

```bash
git clone https://github.com/mp2591/3d-scene-reconstruction.git
cd 3d-scene-reconstruction
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -e ".[lpips,dev]"
```

`requirements.txt` has the same packages for other environments such as conda
(`pip install -r requirements.txt`). If PyTorch cannot see the GPU afterwards,
install a CUDA build of PyTorch, for example:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

On a Linux GPU machine, `bash scripts/setup_linux.sh` does all of the setup:
it creates `.venv`, installs the package, checks the GPU, downloads the data and
the Hiera-T weights, and runs the tests. Activate the environment afterwards
with `source .venv/bin/activate`.

## Data

The data files are not part of this repository.

**ShapeNet-SRN Cars** (Sitzmann et al., 2019), in the version shared by
pixelNeRF (Yu et al., 2021). It has 128 x 128 images of cars on a white
background. Each image comes with its camera pose (position and direction) and
intrinsics (focal length and image center). There are 2,458 training cars with
50 views each, and 352 validation and 704 test cars with 251 views each.
Download
[`srn_cars.zip`](https://drive.google.com/file/d/19yDsEJjx9zNpOKz9o6AaK-E8ED6taJWU/view)
(2.4 GB) from pixelNeRF's Google Drive. It is the same file that
`setup_linux.sh` downloads. Unpack it so that these folders exist:

```
data/srn_cars/cars_train/
data/srn_cars/cars_val/
data/srn_cars/cars_test/
```

The paths are set in `configs/data/srn_cars.yaml`.

**Preprocessing.** Nothing is done ahead of time. The loader
(`src/scene_recon/data/srn.py`) does these steps when it reads a scene:

- Images are read as RGB, scaled to [0, 1] and kept at 128 x 128. There is no
  data augmentation.
- Each pose is a 4 x 4 matrix that maps camera coordinates to world
  coordinates. The image center (principal point) is shifted by half a pixel
  (`pixel_centers: integer`). This way, our rays are exactly the rays that the
  pixelNeRF code uses.
- Each encoder normalizes its input with the ImageNet mean and standard
  deviation inside the model.
- For the first 300,000 training steps, training rays are taken only from the
  bounding box of the car (pixels that differ from the white background), as
  in pixelNeRF. After that, rays come from the whole image.

**Pretrained weights.**

- Hiera-T (MAE, ImageNet-1k): download
  `https://dl.fbaipublicfiles.com/hiera/mae_hiera_tiny_224.pth` (661 MB) and
  save it as `weights/hiera_tiny_224_mae_in1k.pth`.
- ConvNeXt V2-T (FCMAE): downloaded automatically by `timm`
  (`convnextv2_tiny.fcmae`) the first time it is used.
- The VGG network for LPIPS is downloaded automatically by the `lpips` package.

## Running the code

The command-line tool is `scene-recon`. Every command takes a YAML config file
with `--config`. You can change single settings with `--set key=value`. A suite
file (a group of runs) can limit which settings may be changed.
`scene-recon <command> --help` lists the options.

| Command | What it does |
|---|---|
| `scene-recon train` | Train one model (`--resume` continues from the last checkpoint). |
| `scene-recon evaluate` | Score a trained model on the test split (PSNR, SSIM, LPIPS). |
| `scene-recon profile` | Count parameters and measure rendering speed. |
| `scene-recon check-model` | Check that a model works with the pipeline, in a few seconds. |
| `scene-recon run-suite` | Train, evaluate and profile several models and write a comparison report. |
| `scene-recon estimate-time` | Time a few steps and estimate how long a suite takes for the step budgets given with `--steps`. |

**Smoke test.** This trains a tiny test model on generated spheres. It needs no
data and takes about a minute on a CPU:

```bash
scene-recon train --config configs/smoke_test.yaml
scene-recon evaluate --config configs/smoke_test.yaml
```

**The full experiment.** This trains the four models of the report at the same
time on one GPU, scores them, measures their speed and writes the comparison
report (`summary.md`):

```bash
scene-recon run-suite --config configs/suites/proposal_comparison.yaml --set experiment.output_dir=runs experiment.device=cuda
```

On a Linux server, `bash scripts/run_comparison.sh runs` does the same. It
first does a short trial run and estimates how long the experiment will take.
Our run took about 24 hours of training on a GH200, plus a few hours of
scoring. If the run stops, start the same command again. It continues from the
last checkpoint (saved every 5,000 steps). `docs/running_on_a_gpu_server.md` has more details on
running it on a server.

**One model.** Each trained run saves its full config in its folder. You can
use this config with the other commands, for example:

```bash
scene-recon evaluate --config runs/proposal_comparison/convnextv2_mlp/seed_0/config.yaml
scene-recon profile --config runs/proposal_comparison/convnextv2_mlp/seed_0/config.yaml
```

The model configs are in `configs/models/`:

| Model in the report | Config |
|---|---|
| ConvNeXt V2-MLP | `configs/models/convnextv2_mlp.yaml` |
| Hiera-MLP | `configs/models/hiera_mlp.yaml` |
| ConvNeXt V2-Transformer | `configs/models/convnextv2_transformer.yaml` |
| Hiera-Transformer | `configs/models/hiera_transformer.yaml` |

## Training settings

All four models use the same settings (`configs/base.yaml`), which follow
pixelNeRF's training on ShapeNet-SRN:

- 400,000 steps, with 4 cars per step and 128 rays (pixels) per car.
- The Adam optimizer with a learning rate of 1e-4 for all parameters. The
  learning rate grows from near zero over the first 2,000 steps. At the same
  time, it goes down slowly from the first step and reaches one tenth at the
  end (pixelNeRF keeps it fixed).
- For the first 300,000 steps, the model gets 2 source views, and rays come
  only from the box around the car. After that, it gets 1 or 2 source views,
  and rays come from the whole image.
- Each ray goes from 0.8 to 1.8 away from the camera. On it, we take 64 coarse
  points and then 32 fine points. 16 of the fine points are placed near the
  depth that the coarse points found.
- The loss is the mean squared error (MSE) of the coarse colors plus the MSE of
  the fine colors.
- Random seed 0, so all models see the same cars, views and rays at every step.

## Outputs and logs

Each run of a suite writes to `<output_dir>/<suite>/<run>/seed_<seed>/`. A
single run started with `scene-recon train` writes to `<output_dir>/<run_name>/`
(for example `runs/smoke_test/`). Both folders hold:

| File | Contents |
|---|---|
| `config.yaml` | The full config of the run. |
| `checkpoints/last.pt` | Model, optimizer and scheduler state. |
| `tensorboard/` | Training loss, learning rate, validation PSNR and SSIM, and validation renders. |
| `evaluation.json` | Test scores, overall and for each car. |
| `profile.json` | Parameter counts and rendering speed. |

The suite folder (`runs/proposal_comparison/`) has `suite.log` (training
progress every 100 steps, validation, evaluation and profiling),
`summary.md` (the comparison report), `summary.csv`, `paired_comparison.csv` and `plots/`.
`run_comparison.sh` also writes everything it prints to
`runs/run_comparison.log`. To view the training curves:

```bash
tensorboard --logdir runs
```

## Logs of our experiment

`logs/` holds the outputs of the run reported above (GH200, December 2026),
without the checkpoints and TensorBoard files:

| File | Contents |
|---|---|
| `logs/suite.log` | The full log: training loss and PSNR every 100 steps, validation PSNR and SSIM every 5,000 steps, test evaluation progress and the speed measurement, for all four models. |
| `logs/summary.md` | The comparison report, with its figures in `logs/plots/`. |
| `logs/summary.csv` | One row per model: steps, training hours, parameters, FPS, PSNR, SSIM and LPIPS. |
| `logs/paired_comparison.csv` | Each model minus the reference (ConvNeXt V2-MLP), with 95% confidence intervals over the 50 test cars. |
| `logs/<model>/config.yaml` | The full config the model was trained with. |
| `logs/<model>/evaluation.json` | Test scores, overall and for each test car. |
| `logs/<model>/profile.json` | Parameter counts and rendering speed. |

## Repository layout

```
configs/                  YAML configs
  base.yaml               Settings shared by all experiments
  data/                   Datasets (ShapeNet-SRN Cars, synthetic spheres)
  models/                 The four models of the report, and a tiny test model
  suites/                 Groups of runs: the full experiment, its trial, a smoke test
docs/                     More detailed documentation
logs/                     Logs and results of our experiment
scripts/
  setup_linux.sh          Sets up a Linux GPU machine
  run_comparison.sh       Runs the full experiment
src/scene_recon/
  cli.py                  The scene-recon command
  config.py               Loading and checking configs
  data/                   Dataset loaders and the training data schedule
  rendering/              Ray sampling and volume rendering
  models/                 Model interface and the models
    pixelnerf/            ConvNeXt V2 encoder, MLP decoder, the pixel-aligned NeRF model
    hiera/                Hiera encoder and the transformer decoder
    testing/              Tiny model used by the tests
  training.py             Training loop
  evaluation.py           Test scoring
  profiling.py            Parameter counts and rendering speed
  suite.py, report.py     Running a suite and writing its report
tests/                    Unit and end-to-end tests
```

## Tests

```bash
pytest
```

The tests run on a CPU in a few minutes. GitHub Actions runs them on every
push with Python 3.10 and 3.13 (`.github/workflows/tests.yml`).

## More documentation

- `docs/pipeline.md`: how data flows through the pipeline
- `docs/configuration.md`: how config files are combined and checked
- `docs/suites.md`: suite files and the comparison report
- `docs/writing_a_model.md`: how to add a new model
- `docs/hiera.md`: the Hiera-T encoder and the transformer decoder
- `docs/running_on_a_gpu_server.md`: running the full experiment on a Linux server

## References

- Yu et al. pixelNeRF: Neural Radiance Fields from One or Few Images. CVPR 2021.
- Sitzmann et al. Scene Representation Networks. NeurIPS 2019.
- Woo et al. ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders. CVPR 2023.
- Ryali et al. Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles. ICML 2023.
- Wang et al. Generalizable Neural Radiance Fields for Novel View Synthesis with Transformer (TransNeRF). 2022.
