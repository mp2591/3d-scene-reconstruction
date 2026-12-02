#!/usr/bin/env bash
# Runs the whole comparison of the proposal from start to finish, without
# anyone having to step in (docs/running_on_a_gpu_server.md). Prepare the
# machine with scripts/setup_linux.sh first, then, inside tmux:
#
#   bash scripts/run_comparison.sh runs
#
# "runs" is the output folder (relative to the repository, or absolute). Every
# run trains pixelNeRF's 400,000 steps (configs/suites/proposal_comparison.yaml):
# the first 300,000 with two source views and rays from the box around the
# object, the rest with one or two source views and rays from the whole image.
#
#   bash scripts/run_comparison.sh runs STEPS_PER_RUN
#
# STEPS_PER_RUN is another step budget: how many steps each run trains. Two
# settings follow it: training.num_steps and optimization.decay_steps (the
# learning rate falls tenfold over the budget). The first phase keeps its
# 300,000 steps from the YAML files, as pixelNeRF's, so a budget must be larger
# than that. The learning-rate schedule is fixed once a run has trained, so the
# budget can change only until the first comparison run has saved a
# checkpoint. It is kept in <output>/steps_per_run, so that the same command
# without it carries on with the same budget.
#
#   bash scripts/run_comparison.sh runs HOURSh
#
# "20h", for example, asks for the report within 20 hours of the first start
# in this folder: after timing every run on this machine (step 1), the script
# chooses the step budget itself, the largest of 325,000, 350,000, ... up to
# 400,000 whose report (training, scoring and speed) is estimated to be ready
# in time, with a tenth of the time to spare (the estimate leaves out starting
# the runs and writing their checkpoints). Once chosen, the budget is kept in
# the folder. If none fits, it stops and says what to do instead.
#
# Everything the script prints also goes to <output>/run_comparison.log.
# Every step skips the work it has already done, so after a crash or a
# reboot the same command carries on where it stopped. The steps:
#
#   0. Check that the GPU works (seconds). Every run is told to use the GPU,
#      so none can fall back to the processor unnoticed. Also prints the GPU
#      memory, processors and shared memory this machine gives the runs, and
#      warns if the repository or the output folder is on a container's own disk.
#   1. A short trial of every run (configs/suites/proposal_comparison_trial.yaml),
#      under <output>/trial, so that a problem with this machine shows up before
#      the long run starts: the four runs train together for a few steps and
#      each scores one whole test car. Then, once, an estimate of how long the
#      rest takes on this machine for a few budgets (scene-recon estimate-time),
#      kept in <output>/time_estimate.txt. To change the budget, stop the script
#      (Ctrl-c) and start it again with another STEPS_PER_RUN before the first
#      run has saved its first checkpoint.
#   2. The comparison: training to the end, scores as the evaluation section
#      of configs/base.yaml says (every view that is not a source view, of
#      the first 50 test scenes), speed. The report is
#      <output>/proposal_comparison/summary.md.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "Usage: bash scripts/run_comparison.sh OUTPUT_FOLDER [STEPS_PER_RUN | HOURSh]" >&2
    exit 2
fi
output=$1
asked=${2:-}
asked_steps=""
asked_hours=""
if [[ $asked =~ ^[1-9][0-9]*$ ]]; then
    asked_steps=$asked
elif [[ $asked =~ ^[1-9][0-9]*h$ ]]; then
    asked_hours=${asked%h}
elif [ -n "$asked" ]; then
    echo "The second argument is a whole number of training steps per run (e.g. 350000) or of hours (e.g. 20h)." >&2
    exit 2
fi
comparison=configs/suites/proposal_comparison.yaml
trial_suite=configs/suites/proposal_comparison_trial.yaml   # the short trial of step 1
safety=0.9         # share of the hours that the estimate may fill when the budget is chosen (see the top)
increment=25000    # with HOURSh, the budgets to choose from: this far apart, above the first phase

# Settings given to every command: where the results go, and the GPU.
settings=(experiment.output_dir="$output" experiment.device=cuda)

mkdir -p "$output"
# One launch per output folder at a time: two would train the same runs into the same files.
# The suite's main process inherits the lock. Its runs' processes stop within seconds of it.
if command -v flock > /dev/null; then
    exec 9> "$output/.run_comparison.lock"
    if ! flock -n 9; then
        echo "Another run_comparison.sh, or a training process it started, is still using $output." >&2
        echo "Stop it first (see docs/running_on_a_gpu_server.md, 'Start the comparison')." >&2
        exit 1
    fi
fi
exec > >(tee -a "$output/run_comparison.log") 2>&1
# When this folder was first started: the hours of HOURSh count from then.
started_file="$output/started_at"
if [ ! -s "$started_file" ]; then
    date +%s > "$started_file"
fi

log() { echo "$(date '+%F %T') | $*"; }

# A container's own disk (overlay) is deleted when the container stops or restarts, with every
# checkpoint on it. Warns about each given folder that is on such a disk.
warn_if_container_disk() {
    for folder in "$@"; do
        if [ "$(stat -f -c %T "$folder" 2> /dev/null)" = overlayfs ]; then
            echo "WARNING: $(cd "$folder" && pwd) is on the container's own disk, which is deleted when the" >&2
            echo "container stops or restarts. Put the repository and the output folder on a persistent volume" >&2
            echo "(docs/running_on_a_gpu_server.md, 'On a Run:ai cluster')." >&2
        fi
    done
}

if [ ! -x .venv/bin/scene-recon ]; then
    echo "The environment .venv is missing or incomplete: run bash scripts/setup_linux.sh first." >&2
    exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
# Pretrained weights downloaded by the runs (ConvNeXt V2 from Hugging Face, the VGG16 of LPIPS)
# are kept in weights/ with the repository, not in the home folder, which a container may lose.
export HF_HOME="${HF_HOME:-$PWD/weights/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$PWD/weights/torch}"
# Without a limit, every PyTorch process starts one thread per processor of the whole machine
# (72 on a GH200), not of the container's share: four training processes would start almost 300
# threads for 48 processors, beside their 32 loading processes (one thread each). 4 each is
# plenty: the GPU does the work. Changing it never changes what is trained.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# The step budget (see the top of this file): asked for, else the one this folder was started
# with, else the one in the comparison's suite file.
budget_file="$output/steps_per_run"
# The suite's own schedule: steps per run and, of them, steps in the first phase.
suite_schedule=$(python -c 'import sys; from scene_recon.suite import load_suite
training = next(iter(load_suite(sys.argv[1]).runs.values())).training
print(training.num_steps, training.first_phase_steps)' "$comparison")
read -r suite_steps suite_first_phase <<< "$suite_schedule"
file_steps=$(cat "$budget_file" 2> /dev/null || true)
if ! [[ $file_steps =~ ^[1-9][0-9]*$ ]]; then file_steps=""; fi  # missing or damaged
recorded_steps=$file_steps
# The checkpoints of the suite's runs (each seed of each run) that exist, one per line. Read
# into a variable first, so that a failure stops the script; without the carriage returns that
# Python writes on Windows.
checkpoint_list=$(python -c 'import sys
from scene_recon.run_files import RunFiles
from scene_recon.suite import load_suite
for config in load_suite(sys.argv[1], overrides=sys.argv[2:]).runs.values():
    if RunFiles(config.run_dir).checkpoint.is_file():
        print(RunFiles(config.run_dir).checkpoint)' "$comparison" "${settings[@]}")
mapfile -t checkpoints < <(printf '%s' "$checkpoint_list" | tr -d '\r')
checkpoint=${checkpoints[0]:-}
if [ -z "$recorded_steps" ] && [ -n "$checkpoint" ]; then
    # The record is lost, but the checkpoint says which schedule its run trained with.
    recorded_steps=$(python -c 'import sys; from pathlib import Path
from scene_recon.checkpoints import read_checkpoint_config
print(read_checkpoint_config(Path(sys.argv[1]))["optimization"]["decay_steps"])' "$checkpoint")
fi
# A folder where an older comparison (with other runs beside these) trained is not continued:
# its runs' training times would not compare with the new runs'. It shows in two ways: the
# checkpoint of a run that is not in this comparison (e.g. hiera_nerf), or trial/passed, which
# only older versions of this script left (this one keeps its trials in trial/<code>/).
other_list=$(python -c 'import sys
from scene_recon.run_files import RunFiles
from scene_recon.suite import load_suite
suite = load_suite(sys.argv[1], overrides=sys.argv[2:])
runs = {config.run_dir for config in suite.runs.values()}
for path in sorted(suite.directory.rglob("last.pt")):
    run_dir = path.parent.parent
    if run_dir not in runs and RunFiles(run_dir).checkpoint == path:
        print(path)' "$comparison" "${settings[@]}")
mapfile -t others < <(printf '%s' "$other_list" | tr -d '\r')
older_trial="$output/trial/passed"
if [ -n "${others[0]:-}" ] || { [ -e "$older_trial" ] && [ -n "$checkpoint" ]; }; then
    echo "$output holds an older comparison, which trained here (${others[0]:-$checkpoint})." >&2
    echo "Its runs' training times, measured with other runs beside them, would not compare with the" >&2
    echo "new runs'. Start in a new output folder:" >&2
    echo "  bash scripts/run_comparison.sh ${output%/}_new $asked" >&2
    exit 1
fi
if [ -e "$older_trial" ]; then
    echo "$output was started for an older comparison, but none of its runs trained here: its budget"
    echo "and its start time are dropped, so the hours count from now."
    date +%s > "$started_file"   # first: a stop in between leaves the marker, to do it all again
    rm -f "$budget_file" "$older_trial"
    file_steps=""
    recorded_steps=""
fi
started_steps=${recorded_steps:-$suite_steps}
steps=${asked_steps:-$started_steps}
# A budget must outlast the first phase, whose length the YAML files fix (pixelNeRF's 300,000
# steps, whatever the budget): only the steps after it train on whole images, with one or two
# source views.
check_budget() {
    if [ "$steps" -le "$suite_first_phase" ]; then
        echo "A budget of $steps steps per run ends before the first phase does: it lasts $suite_first_phase steps," >&2
        echo "as pixelNeRF's, so the runs would never train on whole images. Give a number of steps per run" >&2
        echo "above $suite_first_phase. If $budget_file holds this budget and no run has trained yet," >&2
        echo "delete that file first." >&2
        exit 1
    fi
}
check_budget
# With HOURSh, the budget is chosen after the runs are timed (step 1), unless this folder has one.
choose_budget=""
if [ -n "$asked_hours" ]; then
    if [ -n "$recorded_steps" ]; then
        echo "This folder already has its budget, $recorded_steps steps per run; $asked does not change it."
    else
        choose_budget=yes
    fi
fi
if [ -n "$checkpoint" ] && [ "$steps" != "$started_steps" ]; then
    echo "The comparison has trained with a budget of $started_steps steps per run ($checkpoint)," >&2
    echo "and its learning-rate schedule cannot change any more. Start again with that budget, or without one:" >&2
    echo "  bash scripts/run_comparison.sh $output" >&2
    echo "To use $steps steps instead, start in a new output folder, where everything trains from the start:" >&2
    echo "  bash scripts/run_comparison.sh ${output%/}_$steps $steps" >&2
    exit 1
fi
# The settings that follow the budget $steps (see the top of this file): none for the suite's
# own budget, whose YAML files say them. The first phase always keeps its length from the YAML.
follow_budget() {
    if [ "$steps" = "$suite_steps" ]; then
        budget=()
    else
        budget=(training.num_steps="$steps" optimization.decay_steps="$steps")
    fi
}
# Keeps the budget $steps in the folder: written whole or not at all, so that a stop in the
# middle cannot leave an empty record.
record_budget() {
    if [ "$steps" != "$file_steps" ]; then
        echo "$steps" > "$budget_file.partial"
        mv "$budget_file.partial" "$budget_file"
    fi
}
follow_budget   # until a budget is chosen, the suite's, for timing the runs
if [ -z "$choose_budget" ]; then
    record_budget
fi

# A run trained further than the budget (by hand, see "Time to spare at the end" in
# docs/running_on_a_gpu_server.md) would be scored, but left out of the comparison.
python - "$steps" "${checkpoints[@]}" <<'EOF'
import sys
from pathlib import Path

from scene_recon.checkpoints import read_progress

steps, checkpoints = int(sys.argv[1]), [Path(path) for path in sys.argv[2:]]
longer = {}
for checkpoint in checkpoints:  # <run folder>/checkpoints/last.pt
    progress = read_progress(checkpoint)
    if progress is not None and progress.step > steps:
        longer[checkpoint.parent.parent.as_posix()] = progress.step
if longer:
    runs = ", ".join(f"{run} ({step:,} steps)" for run, step in longer.items())
    sys.exit(
        f"Trained past this folder's budget of {steps:,} steps: {runs}. Scored now, they would be left out of the "
        f"comparison. Train every run to {max(longer.values()):,} steps by hand instead "
        "(docs/running_on_a_gpu_server.md, 'Time to spare at the end')."
    )
EOF

if [ -n "$choose_budget" ]; then
    log "Step 0: checking the GPU (the step budget is chosen after step 1, for $asked)"
else
    log "Step 0: checking the GPU ($steps training steps per run)"
fi
warn_if_container_disk . "$output"
# Also prints what this machine gives the runs. In a container with a share of a GPU (Run:ai)
# the memory is that share; a run needed at most 22 GB on an RTX 4090, and four train at once.
python - <<'EOF'
import os
import shutil
import sys
from pathlib import Path

import torch

try:
    torch.ones(1, device="cuda").sum().item()
except Exception as error:
    sys.exit(
        f"PyTorch cannot use the GPU ({error}).\n"
        "Check nvidia-smi; after a driver change, run bash scripts/setup_linux.sh again."
    )
free, total = torch.cuda.mem_get_info()
print(f"GPU: {torch.cuda.get_device_name(0)}, {total / 1e9:.1f} GB of memory, {free / 1e9:.1f} GB of it free")
# The rest is for information only: what cannot be read is reported as such.
try:
    cpus = f"{len(os.sched_getaffinity(0))} processor threads this process may run on"
except (AttributeError, OSError):  # no affinity on this system
    cpus = f"{os.cpu_count()} processor threads in the machine"
try:  # a container's own limit (cgroup v2): "max" or "<quota> <period>"; a parent's may be lower
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    if quota != "max":
        cpus += f", of which the container may keep {int(quota) / int(period):g} busy"
except (OSError, ValueError):
    pass
print(f"CPUs: {cpus}")
try:
    shared = shutil.disk_usage("/dev/shm")
    print(f"Shared memory (/dev/shm): {shared.total / 1e6:.0f} MB, {shared.free / 1e6:.0f} MB of it free")
except OSError as error:
    print(f"Shared memory (/dev/shm): cannot be read ({error})")
# A cache folder the container image sets (HF_HUB_CACHE, TORCH_HOME) wins over weights/ set above.
try:
    from huggingface_hub import constants

    print(f"Downloaded weights go to: {constants.HF_HUB_CACHE} (Hugging Face), {torch.hub.get_dir()} (PyTorch)")
except Exception as error:
    print(f"Downloaded weights go to: cannot be read ({error})")
EOF

# What the trial and the time estimate are made for: every setting of every run of the
# comparison and of its trial, their stages, how many runs train at once, and the GPU (its
# name and memory). Made again when any of these changes, e.g. in a folder an older
# comparison used.
made_for=$(python - "$comparison" "$trial_suite" <<'EOF' | tr -d '\r'
import json
import sys

import torch

from scene_recon.suite import load_suite

gpu = torch.cuda.get_device_properties(0)
made_for = {"gpu": [gpu.name, gpu.total_memory]}
for name, path in [("comparison", sys.argv[1]), ("trial", sys.argv[2])]:
    suite = load_suite(path)
    made_for[name] = {
        "runs": {key: config.raw for key, config in suite.runs.items()},
        "stages": suite.stages,
        "parallel_runs": suite.parallel_runs,
    }
print(json.dumps(made_for, sort_keys=True, default=str))
EOF
)
# Whether the file $1 says it was made for $made_for.
made_for_this() {
    [ -e "$1" ] && [ "$(tr -d '\r' < "$1")" = "$made_for" ]
}

# Not run again once it has passed. It trains with its own few steps, not the budget, in a
# folder of its own for each $made_for, so that a trial made for something else is never
# taken for this one, and a stopped trial carries on.
trial_dir="$output/trial/$(printf '%s' "$made_for" | sha256sum | cut -c 1-12)"
if [ ! -e "$trial_dir/passed" ]; then
    log "Step 1: a short trial of every run in $trial_dir"
    scene-recon run-suite --config "$trial_suite" --set "${settings[@]}" experiment.output_dir="$trial_dir"
    touch "$trial_dir/passed"
fi

# The budgets to estimate: with HOURSh, the ones to choose from; otherwise this folder's and
# the suite's own.
if [ -n "$choose_budget" ]; then
    budgets=$( (seq $((suite_first_phase + increment)) "$increment" "$suite_steps"; echo "$suite_steps") | sort -n -u)
else
    budgets=$(printf '%s\n' "$steps" "$suite_steps" | sort -n -u)
fi
# Made once for $made_for, and again when it lacks one of $budgets. Without HOURSh, a failed
# estimate is reported and the runs go on without it.
estimate="$output/time_estimate.txt"
estimates_json="$output/time_estimate.json"   # the same estimates, for choosing the budget
estimate_made_for="$output/time_estimate_made_for.json"
# The budgets of $budgets that the estimate lacks (all of them if it cannot be read).
# shellcheck disable=SC2086  # $budgets is a list of numbers
missing_budgets=$(python - "$estimates_json" $budgets <<'EOF' | tr -d '\r'
import sys
from pathlib import Path

from scene_recon.time_estimate import load_estimates

try:  # read as the budget is chosen from it; an estimate that cannot be read is made again
    estimated = {estimate.steps for estimate in load_estimates(Path(sys.argv[1]))}
except Exception:
    estimated = set()
print(" ".join(steps for steps in sys.argv[2:] if int(steps) not in estimated))
EOF
)
if ! made_for_this "$estimate_made_for" || [ ! -e "$estimate" ] || [ -n "$missing_budgets" ]; then
    log "Step 1: timing every run on this machine, to estimate how long the rest takes"
    rm -f "$estimate" "$estimates_json" "$estimate_made_for"   # made for something else
    # shellcheck disable=SC2086  # $budgets is a list of numbers
    if scene-recon estimate-time --config "$comparison" --steps $budgets --json "$estimates_json.partial" \
            --set "${settings[@]}" "${budget[@]}" > "$estimate.partial"; then
        mv "$estimates_json.partial" "$estimates_json"
        mv "$estimate.partial" "$estimate"
        printf '%s\n' "$made_for" > "$estimate_made_for"
    elif [ -n "$choose_budget" ]; then
        echo "The time estimate failed (see above), so no budget can be chosen for $asked." >&2
        echo "Start again with a number of steps per run instead, e.g.:" >&2
        echo "  bash scripts/run_comparison.sh $output 350000" >&2
        exit 1
    else
        echo "The time estimate failed (see above); carrying on without it." >&2
    fi
fi
if [ -e "$estimate" ]; then
    cat "$estimate"
fi
if [ -n "$choose_budget" ]; then
    # shellcheck disable=SC2086  # $budgets is a list of numbers
    steps=$(python - "$estimates_json" "$asked_hours" "$(cat "$started_file")" "$safety" "$output" \
            $budgets <<'EOF'
import sys
import time
from pathlib import Path

from scene_recon.time_estimate import largest_budget_within, load_estimates

# Only the budgets to choose from: the estimate may also hold others, made for an earlier start.
candidates = {int(steps) for steps in sys.argv[6:]}
estimates = [estimate for estimate in load_estimates(Path(sys.argv[1])) if estimate.steps in candidates]
if {estimate.steps for estimate in estimates} != candidates:
    sys.exit(f"The time estimate lacks some of the budgets {sorted(candidates)}; delete {sys.argv[1]}.")
hours, started, safety = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
left = hours - (time.time() - started) / 3600
steps = largest_budget_within(estimates, left * safety)
if steps is None:
    # Scoring takes much of the time and gives no scores until a run has scored every view, so a
    # report that cannot be ready in time would likely give no scores at all: stop here instead.
    smallest = min(estimates, key=lambda estimate: estimate.steps)
    sys.exit(
        f"Even {smallest.steps:,} steps per run are estimated to take {smallest.first_scores:.1f} hours until the "
        f"report, more than the {left * safety:.1f} hours it may fill: {left:.1f} hours are left, and a tenth is "
        "kept to spare. Start again with more hours, or with a number of steps, to train and score that many "
        f"anyway (bash scripts/run_comparison.sh {sys.argv[5]} {smallest.steps})."
    )
print(steps)
EOF
)
    check_budget
    follow_budget
    record_budget
    echo "Chosen for $asked: $steps steps per run, the most whose report is estimated to be ready in time."
fi
echo "This folder trains $steps steps per run."
if [ -z "$checkpoint" ]; then
    echo "For another budget, stop the script now (Ctrl-c) and start it again with that number, e.g."
    echo "  bash scripts/run_comparison.sh $output 350000"
    echo "That works until the first run saves its first checkpoint (training.checkpoint_every steps)."
fi

# The comparison's settings, from here on.
comparison_settings=("${settings[@]}" "${budget[@]}")

log "Step 2: training the comparison, scoring it (evaluation in configs/base.yaml), measuring speed"
scene-recon run-suite --config "$comparison" --set "${comparison_settings[@]}"

log "Finished. Report: $output/proposal_comparison/summary.md"
if [ "$steps" != "$suite_steps" ]; then
    echo "The runs trained $steps steps, not the $suite_steps of $comparison. The budget is kept in"
    echo "$budget_file and in each run's config.yaml; leave $comparison as it is."
fi
