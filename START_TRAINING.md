# Starting the training

How to start the full comparison on a Linux GPU machine (for example the
Run:ai GH200), and what to keep in mind while it runs. The commands on this
page are all that is needed. Every detail is in
[`docs/running_on_a_gpu_server.md`](docs/running_on_a_gpu_server.md); what
is trained is described at the end ("What it trains").

## Before you start

On a Run:ai cluster, the workload needs these when it is submitted (one
that already runs keeps what it was given; if it lacks one, submit it
again):

- [ ] **Persistent volume.** Clone the repository onto a volume that
      outlives the workload (a persistent volume claim), not the
      container's own disk and not a temporary `emptyDir`. Everything,
      checkpoints included, lives inside the repository folder.
- [ ] **Large shared memory.** Turn on `--large-shm` ("Increase shared
      memory size"). Each run needs about 360 MB of `/dev/shm`, about 1.5 GB
      for the four at once; the default 64 MB is too little, and training
      refuses to start.
- [ ] **At least 40 processors** (each of the four runs uses 9), and
      generous main memory. The script limits each process to 4 threads
      (`OMP_NUM_THREADS`), so 48 processors are plenty.
- [ ] **A fixed GPU share** (for example 0.99) that stays the same until
      the end, with nothing else scheduled on that GPU. The earlier models
      needed up to about 22 GB each on an RTX 4090, so the four runs may need
      up to about 90 GB together (the transformer decoder is not measured
      yet; the trial, see "3. At the start", shows before the long
      run whether they fit). The speeds are only comparable when every
      run had the same GPU.

On any machine:

- [ ] **Disk.** On a new machine, at least 20 GB free on the volume that
      holds the repository: the environment, the data (2.4 GB download),
      the weights and the checkpoints (about 1 GB for the four runs).
- [ ] **Internet.** The machine downloads the data, the Hiera-T weights,
      the ConvNeXt V2 weights (Hugging Face) and the VGG16 that LPIPS uses.

## 1. Get the code

Run the commands of one of the two cases below, one after another.

### A machine that already has the repository

For example the GH200 that trained an earlier comparison:

```bash
cd 3d-scene-reconstruction                       # the folder of the earlier clone
git diff HEAD > ../changes-before-update.patch   # keeps edits made on this machine (often none)
git branch -f before-update                      # keeps the commit the clone was on
git fetch origin
git checkout -f -B main origin/main              # the code exactly as on GitHub's main
git status --short                               # prints nothing
git log -1 --oneline                             # the newest commit on GitHub's main
bash scripts/setup_linux.sh                      # checks the GPU and the data, runs the tests
```

The comparison needs the files exactly as on GitHub. `git checkout -f`
therefore drops any edit made to them on this machine, for example a config
changed for an earlier comparison. Nothing is lost: the edits are kept in
`../changes-before-update.patch`, and the commit the clone was on in the
branch `before-update`. None of these commands needs a git name or email.
The environment `.venv`, the data, the weights and earlier results are not
touched: git leaves them alone.

`setup_linux.sh` skips what is already in place. It installs anything new,
checks the GPU and the data, and runs the tests on the new code.

### A new machine

```bash
git clone https://github.com/mp2591/3d-scene-reconstruction.git
cd 3d-scene-reconstruction
bash scripts/setup_linux.sh                      # about 20 minutes
```

It creates `.venv`, installs everything, checks the GPU, downloads the data
and the Hiera-T weights, checks the data and runs the tests. If it stops, it
says why; run it again after fixing that. If Google Drive refuses the data
download, copy `data/srn_cars/` from a machine that has it (the command is
in the docs) and run the script again.

## 2. Start the comparison

First check that nothing from an earlier comparison is still running, and
choose an output folder that does not exist yet:

```bash
tmux ls                 # "no server running" or no session named "comparison"
pgrep -af scene-recon   # prints nothing
nvidia-smi              # no other process on the GPU
ls -d runs              # "No such file or directory": the name runs is free
```

- If a `comparison` session is listed, go into it (`tmux attach -t
  comparison`), look at what it does, and stop it with `Ctrl-c`, or start
  the new one under another name (`tmux new -s comparison2`).
- If `pgrep` prints processes, stop them as described in "While it runs"
  ("To stop it"), and check again.
- If `runs` exists, use another name, for example `runs_final`, and read it
  for `runs` everywhere below. The output folder must be new: the script
  refuses a folder where an older comparison trained (its runs' training
  times came from another machine load, three runs at once, not four).

Then start the comparison inside `tmux`, so that it keeps running when the
connection drops:

```bash
tmux new -s comparison
bash scripts/run_comparison.sh runs
```

Leave tmux with `Ctrl-b` then `d`, come back with `tmux attach -t comparison`.
Without tmux:

```bash
nohup bash scripts/run_comparison.sh runs > /dev/null 2>&1 &
```

Everything the script prints is also written to `runs/run_comparison.log`
(`tail -f runs/run_comparison.log` to follow it).

## 3. At the start

The script first checks the GPU and prints what the machine gives the runs:
GPU memory, processors, shared memory. Check these. Then it trains every run
for 50 steps in a folder under `runs/trial` and scores one whole test car
with each (all four at once, so a lack of GPU memory shows here), times the
four runs together and prints how long training and scoring take (also kept
in `runs/time_estimate.txt`). Check, before the first runs reach 5,000
steps:

- [ ] The log says "This folder trains 400000 steps per run", and
      `runs/steps_per_run` holds 400000.
- [ ] `runs/time_estimate.txt` begins "Measured on this machine (...), 4
      runs at the same time". If it says "one run at a time", timing the
      runs together failed (the log says why): the estimate then counts
      them one after another, so it is too long.
- [ ] A few minutes into training, each run's time per 100 steps in
      `runs/proposal_comparison/suite.log` is close to 100 times its "s per
      training step" in `runs/time_estimate.txt`.

To train fewer steps, stop the script (`Ctrl-c`) and start it again with
the number of steps per run. It must be more than 300,000: the first phase
always lasts pixelNeRF's 300,000 steps, and the script refuses a budget
that would end before the runs train on whole images.

```bash
bash scripts/run_comparison.sh runs 350000
```

The learning-rate schedule follows the budget, so the budget can change
only until the first run saves its first checkpoint (5,000 steps in). After
that, another budget needs a new output folder.

## While it runs

- **Results so far:** `runs/proposal_comparison/summary.md` is rewritten
  every 30 minutes, with every run's status and its loss and validation
  PSNR curves so far (2 source views on 4 validation cars, every 5,000
  steps). TensorBoard shows the same live (see the docs).
- **Progress:** `tail -f runs/proposal_comparison/suite.log` (a line every
  100 steps per run, with the time and the run's name). If a run's time
  per 100 steps there is well above 100 times its "s per training step" in
  `time_estimate.txt` (where the four were timed together), something
  else is using the GPU and the estimate will not hold.
- **Finished:** the script stops, and near the end of
  `runs/run_comparison.log` is the line "Finished. Report:
  runs/proposal_comparison/summary.md".
- **After a crash, a restart or a stopped workload:** run the same command
  again (same output folder, same container image, volume at the same
  path). Finished work is kept, and training continues from its last
  checkpoint, saved every 5,000 steps.
- **To stop it:** `Ctrl-c` in tmux; with nohup,
  `pkill -f run_comparison.sh; pkill -f scene-recon`, and wait until
  `pgrep -f scene-recon` prints nothing before starting again.

## What not to do

- **Do not edit anything in `configs/` or `src/` on the training machine.**
  The comparison is these files exactly as on GitHub. The only choices are
  the output folder and the step budget, both given to
  `run_comparison.sh`. Even `--set` on the command line may change only the
  suite's `free_settings`: the output folder, the device, the step budget
  (`training.num_steps` with `optimization.decay_steps`), the number of
  loading processes and `evaluation.metric_batch_size`. Anything else is
  refused before a run starts. A run that has trained also refuses to
  continue once one of its training settings has changed.
- **Do not start a second launch on the same folder.** The script refuses
  while another one, or a training process it started, still uses it.
- **Do not change the GPU share** or run other jobs on the GPU midway.

## Results

| File | Contents |
|---|---|
| `runs/proposal_comparison/summary.md` | While training: the report so far. At the end: every view of each of the first 50 test cars |

Copy them off the machine before it is shut down, for example without the
checkpoints:

```bash
rsync -a --exclude checkpoints <user>@<server>:3d-scene-reconstruction/runs/ gpu-server-runs/
```

## What it trains

Four models, two encoders times two decoders, trained and scored at the
same time on the one GPU, each with pixelNeRF's recipe for ShapeNet-SRN
Cars (`configs/suites/proposal_comparison.yaml`). Their rendering speed is
measured at the end, one model at a time, with the GPU to itself:

| Run | Encoder | Decoder |
|---|---|---|
| `convnextv2_mlp` | ConvNeXt V2-T | pixelNeRF's MLP |
| `hiera_mlp` | Hiera-T | pixelNeRF's MLP |
| `convnextv2_transformer` | ConvNeXt V2-T | Hiera transformer decoder ([docs/hiera.md](docs/hiera.md)) |
| `hiera_transformer` | Hiera-T | Hiera transformer decoder |

Every run trains the same number of steps and is scored with 1 and 2
source views. The baselines, pixelNeRF and TransNeRF, are not trained here:
the paper quotes the results their own papers report.

**pixelNeRF's full training.** Every run trains pixelNeRF's 400,000 steps:
two source views and rays from the box around the car for the first
300,000, then one or two source views and the whole image. The report
scores every view that is not a source view of each of the first 50 test
cars (250 views per car with 1 source view, 249 with 2), not all 704 test
cars of pixelNeRF's benchmark, at a fourteenth of the scoring time. The
paired comparison (each model minus the reference, car by car) then rests on
50 differences; the report gives their mean and confidence interval. After
a short trial, the script times the four runs together on this machine and
prints how long training and scoring will take.

## What matches pixelNeRF

Everything in the training and scoring follows pixelNeRF's code, the same
way for every model: 4 cars of 128 rays per step from all 50 views of each
car, 400,000 steps, two source views and rays from the box around the car
for the first 300,000 steps, then one or two views and the whole image; the
learning rate 1e-4; 64 + 32 samples per ray, 16 of them around the depth the
first 64 found; its pixel centres; scores rounded down to 8 bits, with
random sample positions. The differences:

- the learning rate rises over the first 2,000 steps and then falls tenfold
  over the 400,000 steps (pixelNeRF keeps 1e-4 throughout);
- to save scoring time, the report scores every non-source view of the
  first 50 of the 704 test cars, not of all of them.
