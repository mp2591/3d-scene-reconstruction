# Running the comparison on a GPU server

This page takes a fresh Linux machine with an NVIDIA GPU, such as a GH200
cloud instance, to a finished comparison report. You type two commands; the
second, `bash scripts/run_comparison.sh runs`, trains every run for
pixelNeRF's 400,000 steps, scores it and needs no one to step in (see "The
step budget").

The scripts were written for a GH200 (ARM processor, Hopper GPU) but use
nothing specific to it. They were tried on a Windows machine with an RTX
4090, not on a GH200 itself.

## What runs, in order

```mermaid
flowchart LR
    setup["setup_linux.sh<br/>environment, weights,<br/>data, tests"] --> check["0. check<br/>GPU works"]
    check --> trial["1. trial<br/>50 steps per run,<br/>time estimate"]
    trial --> train["2. comparison<br/>train to the step budget,<br/>score every view of 50 test scenes"]
```

| Step | What it does | On an RTX 4090 |
|---|---|---|
| 0 | Checks that PyTorch can use the GPU; prints what the machine gives the runs | seconds |
| 1 | A 50-step trial of every run with every stage (`configs/suites/proposal_comparison_trial.yaml`), under `runs/trial`: the four runs train together and each scores one whole test car, so that a problem with the machine shows up early; then, once, an estimate of how long the rest takes on this machine (see "The step budget") | 15 min, plus scoring one car per run (not measured) |
| 2 | The comparison: training every run to the step budget, scores on every view that is not a source view of each of the first 50 test scenes, speed | see `runs/time_estimate.txt` |

On an RTX 4090 in full float32 (`experiment.float32_matmul_precision=highest`),
one run at a time, 400,000 steps per run and pixelNeRF's full benchmark
(every view of all 704 test scenes) took about 368 hours for three models.
Scoring takes most of it: the benchmark renders about 350,000 views per
model, 0.7 to 1.3 s each. So step 2 scores the first 50 test scenes
(`evaluation.num_scenes: 50` in `configs/base.yaml`), every view of them
that is not a source view: about 25,000 views per model, which on an RTX
4090 alone would take about 7 hours per model.
The four runs train and are scored at the same time (`parallel_runs: 4`)
and are timed that way. A GH200 should be faster:
`float32_matmul_precision: high` in `configs/base.yaml` lets its tensor
cores compute the matrix products in TensorFloat-32. (On the RTX 4090
itself, a short test with it rendered 20 to 35% more frames per second.)

Each step skips what it has already done. If the machine stops, run the
same command again and it carries on.

## The training recipe

Every run trains with pixelNeRF's recipe for
ShapeNet-SRN (its appendix B.2), set in `configs/base.yaml`: 400,000 steps
of 4 scenes and 128 rays each, the learning rate 1e-4 for every parameter,
two source views and rays from the box around the car for the first 300,000
steps, then one or two source views and rays from the whole image. No model
is tuned. The comparison is of the project's reconstruction models, each
encoder starting from its published pretrained weights: the training is the
same for all, but each encoder was pretrained in its own way (ConvNeXt V2
with FCMAE, Hiera with MAE, on different schedules), so a difference between
encoders is not the architecture's alone.

Everything else follows pixelNeRF's code too: each step draws its rays
from all 50 views of a car, the rays pass through pixelNeRF's pixel centres,
each ray takes 64 samples and then 32 more, 16 of them around the depth the
first 64 found, and the scores cover every view of a test scene that is
not a source view (250 or 249 per scene), each render rounded down to 8 bits
as pixelNeRF's saved images are, with the samples along its rays drawn at
random as in pixelNeRF (from numbers fixed by the seed, so that the scores
can be reproduced). The one difference, the same for every model: the
learning rate rises over the first 2,000 steps and then falls tenfold over
the budget (pixelNeRF keeps 1e-4 throughout). One more difference, to save
time: only the first 50 of the 704 test scenes are scored. The baselines,
pixelNeRF and TransNeRF, are not trained here: the paper quotes the results
their own papers report.

## The step budget

Without a number, every run trains pixelNeRF's 400,000 steps, and the first
phase (two source views, rays from the box around the object) ends at step
300,000, as pixelNeRF's. After its trial (step 1), `run_comparison.sh`
times a few training steps and scored views of every run on this machine,
the four runs at the same time as they will train, and writes how long the
rest takes into `runs/time_estimate.txt`. It prints that file every time it
starts.

To train fewer steps, give the number of steps per run, more than 300,000:

```bash
bash scripts/run_comparison.sh runs 350000
```

The first phase always keeps its 300,000 steps, so a budget of 300,000 or
less would never train on whole images: the script refuses it. Or give
hours, for example `20h`: the script then chooses the largest of 325,000,
350,000, ... up to 400,000 steps whose report after step 2 is estimated to
be ready within that many hours of the first start in this folder (kept in
`runs/started_at`), with a tenth of the time to spare. If none fits, it
stops before training and says what to do.

- **Until when.** The budget can change until the first run saves its
  first checkpoint, 5,000 steps in (`training.checkpoint_every`). The
  learning-rate schedule follows the budget, so after that the script
  refuses another budget in that output folder; another budget then needs a
  new output folder, where everything trains from the start. A run stopped
  before its first checkpoint starts again from step 0.
- **What it changes.** For every run: `training.num_steps` and
  `optimization.decay_steps` (the learning rate falls tenfold over the
  budget). `training.first_phase_steps` stays at 300,000. The budget is kept in
  `runs/steps_per_run`, so the same command without a number carries on
  with it after a restart.
- **How far to trust it.** It times the training steps at the start of
  training, which always take two source views, where the later steps take
  one or two, so it errs on the long side. It leaves out
  starting each run and writing the checkpoint files. The runs timed
  together start each timing together, but the faster ones finish first,
  so the slowest is timed with less company near the end. The tenth to
  spare covers these. If timing them together fails, each is timed alone
  and counted one after another, which errs on the long side. On a shared
  GPU it only knows the sharing at the time it ran.
- **Afterwards.** Another budget is kept in `runs/steps_per_run` and in
  each run's `config.yaml`. Leave `configs/suites/proposal_comparison.yaml`
  as it is: its trial is checked against it.

The estimate can also be made by hand, for any budgets, once the setup is
done (one line; add `--set` options as the script does):

```bash
scene-recon estimate-time --config configs/suites/proposal_comparison.yaml --steps 350000 400000 --set experiment.device=cuda
```

## On a Run:ai cluster

On a Run:ai cluster the machine is a container holding a share of a GPU.
Nothing in the configs has to change for that, but these things matter:

- **Storage.** Clone the repository onto a persistent volume, one that
  outlives the workload (in Run:ai, a data source such as a persistent
  volume claim). The environment `.venv`, the data, the results and the
  pretrained weights the runs download (`weights/`) all live inside the
  repository. Everything else is lost, with every checkpoint on it: the
  container's own disk when the container restarts, and a temporary volume
  (`emptyDir`, mounted, say, at `/workspace`) when Run:ai replaces the
  whole pod. Both scripts warn if the repository is on the container's own
  disk, but they cannot recognise a temporary volume, so check where your
  workload mounts what before you start. If the container image sets
  `HF_HUB_CACHE` or `TORCH_HOME`, those folders must be persistent too:
  step 0 of `run_comparison.sh` prints where the downloaded weights go.
- **Same software after a restart.** Start the workload again with the
  same container image and the volume at the same path: `.venv` uses the
  image's Python, and the report marks each comparison whose evaluations
  were scored with different software.
- **The GPU share.** A share of 0.99 gets 99% of the GPU's memory, about
  95 GB of a 96 GB GH200. On an RTX 4090 a run of the earlier models
  needed at most 22 GB (PyTorch's peak, for the first Hiera attention
  decoder); the transformer decoder is not measured yet. A GH200 should
  need about the same, so the four runs that train at once may need up to
  about 90 GB; the trial of step 1 trains them together, scores one whole
  test car with each, and so shows before the long run whether they fit.
  If they do not, the comparison needs more GPU memory: a larger share or
  a larger GPU. Training fewer runs at once would change the comparison
  (all four train at the same time, and their training times are compared
  that way); if that is ever needed, do it in a suite file and an output
  folder of its own, never in `proposal_comparison.yaml` or its folder.
  A share divides the memory, but not necessarily the computing
  time: depending on how the cluster is set up, another workload placed in
  the remaining 1% takes turns on the GPU while both compute. Training then
  slows down, and the frame rates that the report compares between models
  are off for the runs measured meanwhile. Ask the
  cluster's administrators whether anything else can be scheduled on that
  GPU. Settle the share before you start and keep it until the end: the
  speeds of a comparison are only comparable when every run was measured
  with the same share. If it does change, delete every run's
  `profile.json` so that all are measured again the same way; the
  training hours stay a mix.
- **Shared memory.** The 8 processes that load a run's batches pass them
  through `/dev/shm`: about 360 MB per run on the GH200, about 1.5 GB for
  the four that train at once, far more than the 64 MB a
  container usually gets by default. So turn on large shared memory when
  you submit the workload (`--large-shm`, or "Increase shared memory size"
  in its settings). Training checks this before it starts and, if too
  little is free, stops and says what to do.
- **Processors and memory.** Each step loads 4 cars of 50 views. On the
  RTX 4090 machine one process took 142 ms to load them; 8 loading
  processes had a batch ready every 27 ms, against 110 to 150 ms per
  training step. Each run uses 9 processors (8 loading, 1 training), so give
  the workload at least 40 for the four runs at once; 48 do no harm.
  `run_comparison.sh` limits each process to 4 threads (`OMP_NUM_THREADS`):
  otherwise each would start one per processor of the whole machine, not
  of the container's share.
  The workload's main memory has a limit of its own; leave it generous.
  Step 0 of `run_comparison.sh` prints the GPU memory, processors and
  shared memory the container has.
- **Restarts.** Run:ai may stop a workload, for example one that runs
  beyond its project's quota. Once it runs again, start the same command:
  finished work is kept and training continues from its last checkpoint
  (saved every 5,000 steps).

How long the whole comparison takes on this machine is in
`runs/time_estimate.txt` after step 1 (see "The step budget").
Training then shows it: `runs/proposal_comparison/suite.log` logs every
100 steps of each run, with the time and the run's name. If a run's time per 100 steps in `suite.log` is well above 100 times its
"s per training step" in `time_estimate.txt` (where the four were timed
together), something else is using the GPU and the estimate will not hold.

If the container has no `tmux`, start the comparison in the background
instead (see "2. Start the comparison", also for how to stop it).

## 1. Prepare the machine (about 20 minutes)

On a machine that already has the repository, for example from an earlier
comparison, get the latest code as in [`START_TRAINING.md`](../START_TRAINING.md),
"1. Get the code": it sets the repository to GitHub's `main` exactly, keeps
any edits made on the machine in a patch file, and runs `setup_linux.sh`
again. On a new machine:

```bash
git clone https://github.com/mp2591/3d-scene-reconstruction.git
cd 3d-scene-reconstruction
bash scripts/setup_linux.sh
```

The script creates `.venv`, installs the package, checks that PyTorch sees
the GPU, downloads the Hiera-T weights and ShapeNet-SRN Cars, checks that
the data has all 2,458 / 352 / 704 scenes with every image and pose, and runs
the tests. It stops with an explanation if something is missing, and can be
run again after an interruption: finished steps are skipped. Two things it
may ask for:

- **`python3-venv`**: `sudo apt install python3-venv`, then run it again.
- **No GPU in PyTorch**: the driver is older than the CUDA version of the
  PyTorch it installed. The message gives the command that installs a
  PyTorch for an older CUDA.

If Google Drive refuses the dataset download (it limits how often a file
can be downloaded), copy the dataset from a machine that has it, then run the
script again:

```bash
rsync -a data/srn_cars/ <user>@<server>:3d-scene-reconstruction/data/srn_cars/
```

### Setting up by hand (conda or another environment)

`setup_linux.sh` does all of this; these are the same steps for an
environment you make yourself. From the repository folder:

1. **Packages.** In the activated environment (for conda:
   `conda create -n scene-recon python=3.11 -y`, `conda activate scene-recon`):

   ```bash
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"   # must print True
   ```

   If it prints False:
   `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128`.
2. **Hiera-T weights** (661 MB), to `weights/hiera_tiny_224_mae_in1k.pth`:

   ```bash
   mkdir -p weights
   curl --fail -L -o weights/hiera_tiny_224_mae_in1k.pth https://dl.fbaipublicfiles.com/hiera/mae_hiera_tiny_224.pth
   ```

   The ConvNeXt V2 weights (Hugging Face) and the VGG16 of LPIPS download
   themselves on first use.
3. **ShapeNet-SRN Cars** (2.4 GB, the copy pixelNeRF published), unpacked
   so that `data/srn_cars/cars_train`, `data/srn_cars/cars_val` and
   `data/srn_cars/cars_test` exist (the paths in `configs/data/srn_cars.yaml`):

   ```bash
   mkdir -p data
   curl --fail -L -o data/srn_cars.zip "https://drive.usercontent.google.com/download?id=19yDsEJjx9zNpOKz9o6AaK-E8ED6taJWU&export=download&confirm=t"
   python -m zipfile -e data/srn_cars.zip data/srn_cars
   ls data/srn_cars/cars_train | wc -l   # 2458 scenes; cars_val 352, cars_test 704
   ```

   If the file is a web page instead of a ZIP archive, Google Drive refused
   the download: try later, or copy `data/srn_cars/` from another machine.
4. **Tests** (a few minutes): `python -m pytest -q`.

`run_comparison.sh` needs the `.venv` that `setup_linux.sh` makes. In an
environment of your own, either run `bash scripts/setup_linux.sh` with that
environment active (it builds `.venv` on its Python), or run the steps of
the comparison by hand, each on one line, from the repository folder:

```bash
export OMP_NUM_THREADS=4   # as run_comparison.sh does: see "Processors and memory"
C=configs/suites/proposal_comparison.yaml; S="experiment.output_dir=runs experiment.device=cuda"
scene-recon run-suite --config $C --set $S   # 2. train, score the first 50 test scenes, measure speed
```

For another step budget N (more than 300,000), add
`training.num_steps=N optimization.decay_steps=N` to `--set`. The command
carries on where it stopped when run again. `--set` can change only the
suite file's `free_settings` (the output folder, the device, the step
budget, the loading processes and `evaluation.metric_batch_size`), and a
budget of 300,000 steps or fewer is refused: nothing starts then. Everything
else, for example the end of the first phase at step 300,000 and the 50
test cars, stays as the YAML files say. The short trial of step 1 has its own suite file:
`scene-recon run-suite --config configs/suites/proposal_comparison_trial.yaml --set experiment.output_dir=runs/trial experiment.device=cuda`.

## 2. Start the comparison

`runs` is the output folder, and it must not exist yet: the script refuses
a folder where an older comparison trained. If it exists, choose another
name. Check also that nothing of an earlier comparison still runs
(`pgrep -af scene-recon` prints nothing, `nvidia-smi` shows no other
process on the GPU).

Start it inside `tmux`, so that it keeps running when the SSH connection
drops:

```bash
tmux new -s comparison
bash scripts/run_comparison.sh runs
```

Leave tmux with `Ctrl-b` then `d`; come back with `tmux attach -t comparison`.
If the container has no `tmux`, start it in the background instead:

```bash
nohup bash scripts/run_comparison.sh runs > /dev/null 2>&1 &
```

Everything the script prints is also written to `runs/run_comparison.log`.
It first checks that PyTorch can use the GPU, and tells every run to use it,
so no run can fall back to the processor unnoticed. After the trial, it
prints how long the rest will take (see "The step budget"). When it is
done, it stops, and near the end of the log is the line "Finished. Report:
runs/proposal_comparison/summary.md".

**To stop it** (for example to choose another step budget): `Ctrl-c` in
tmux. Started with nohup, run `pkill -f run_comparison.sh; pkill -f
scene-recon` (`Ctrl-c` in `tail -f runs/run_comparison.log` stops only
`tail`). Start again once `pgrep -f scene-recon` prints nothing: the script
refuses to start while another launch, or a training process it started,
still uses the folder.

## Watching it

- Results so far: `runs/proposal_comparison/summary.md` is rewritten every
  30 minutes (`report_every_minutes` in the suite file) with every run's
  status and its loss and validation curves so far. Validation renders 4
  views of 4 validation cars from 2 source views every 5,000 steps.
- Progress: `tail -f runs/proposal_comparison/suite.log`.
- Training curves: on your own computer, `ssh -L 6006:localhost:6006 <user>@<server>`,
  then on the server `.venv/bin/tensorboard --logdir runs --port 6006`, and
  open http://localhost:6006.
- The GPU: `nvidia-smi`.

## Results

| File | Contents |
|---|---|
| `runs/proposal_comparison/summary.md` | The report so far while training; after step 2: quality on every view of the first 50 test scenes, cost, paired comparisons, figures |

A cloud instance's disk is usually deleted with the instance. Copy the
results to your own computer before shutting it down, for example without
the checkpoints:

```bash
rsync -a --exclude checkpoints <user>@<server>:3d-scene-reconstruction/runs/ gpu-server-runs/
```

## If something goes wrong

- **A test fails during setup.** The tests ran on Windows and on Linux
  with Intel or AMD processors, not on an ARM processor such as the
  GH200's. If a failure is about this machine rather than the code, the
  comparison can still be started: step 1 trains, scores and times every
  run on this machine for a few steps first. The tests are setup's last
  step, so everything else is in place by then.
- **The script stopped with an error.** The last lines name the problem;
  the suite logs (`runs/*/suite.log`) have the details. Fix it and run the
  same command again: finished work is kept.
- **Not enough time left for the scoring.** The comparison scores every
  view of the 50 test cars that is not a source view; `--set` cannot
  change that. Ask for more time on the machine. A run whose evaluation
  finished keeps it; a run stopped while scoring scores its 50 cars again
  from the first.
- **Running step 2 by hand.** Some of the fixes below run step 2 without
  `run_comparison.sh`. From the repository folder, with the same output
  folder, and only while the script is not running:

  ```bash
  source .venv/bin/activate
  export OMP_NUM_THREADS=4 HF_HOME="${HF_HOME:-$PWD/weights/huggingface}" TORCH_HOME="${TORCH_HOME:-$PWD/weights/torch}"   # as run_comparison.sh does
  scene-recon run-suite --config configs/suites/proposal_comparison.yaml --set experiment.output_dir=runs experiment.device=cuda
  ```

  If `runs/steps_per_run` holds another number than 400000, add
  `training.num_steps=N optimization.decay_steps=N` to `--set`, with N that
  number. Finished work is kept, as with the script.
- **Out of GPU memory while scoring.** Run step 2 by hand (above), with
  `evaluation.metric_batch_size=10` added to `--set` (views each metric
  scores at once; the scores change by rounding only). Training is kept.
  Keep running it by hand with the same `--set` until it finishes: the
  script would score with 50 views at once again.
- **Time to spare at the end.** The step budget is best chosen at the
  start (see "The step budget"). After step 2, more training steps
  can still be asked for: run step 2 by hand (above) with
  `optimization.decay_steps=<budget> training.num_steps=<more steps>` in
  `--set`, where `<budget>` is the number in `runs/steps_per_run`. Every
  run continues; the learning rate keeps falling past
  `optimization.decay_steps`. Keep running step 2 by hand with the same
  `--set` from then on: the script refuses runs trained past the folder's
  budget.
- **A folder trained with the old recipe.** Runs trained before the recipe
  changed (for example 100,000 steps with 1,024 rays per step) cannot be
  continued with it: training refuses, as the settings differ. Start in a
  new output folder.
