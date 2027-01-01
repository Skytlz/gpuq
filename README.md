<div align="center">

<img src="data/icons/hicolor/scalable/apps/io.gpuq.Monitor.svg" width="112" alt="">

# gpuq

**A queue for everything that shares an NVIDIA GPU: renders, training runs, simulations.<br>
Jobs run side by side when they fit and wait their turn when they don't.<br>
Heavy CPU jobs can queue too, for cores and RAM.**

[![tests](https://github.com/Skytlz/gpuq/actions/workflows/tests.yml/badge.svg)](https://github.com/Skytlz/gpuq/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776ab?logo=python&logoColor=white)
![Linux and Windows + NVIDIA](https://img.shields.io/badge/linux%20%7C%20windows-NVIDIA%20GPUs-76b900?logo=nvidia&logoColor=white)
![GTK 4 + libadwaita](https://img.shields.io/badge/app-GTK%204%20%2B%20libadwaita-4a86cf?logo=gnome&logoColor=white)
![No dependencies](https://img.shields.io/badge/dependencies-none-2ea44f)
[![MIT license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/monitor-dark.png">
  <img alt="The GPU Queue app: live GPU utilization, VRAM, temperature, power, CPU and RAM charts, with VRAM, cores and RAM split between queued jobs and everything else" src="docs/screenshots/monitor-light.png">
</picture>

Renders, training runs, simulations, notebooks and AI coding agents that share one
GPU get in each other's way. Two jobs that don't fit crash with out-of-memory errors, two that
do fit slow each other down by time-slicing, and the card spends the afternoon
at its power limit. **gpuq** puts them through one queue that knows what each
job needs, **measured rather than guessed**, and admits work only when it fits. Builds
and other heavy CPU jobs can go through the same queue, so they don't slow each other down or starve the GPU jobs.

## Highlights

- **Any GPU program.** Put `gpuq run` in front of the command: a Blender render, a
  training script, a simulation, your own CUDA binary. Nothing in the program changes.
- **Python is caught by itself.** A small `sitecustomize` hook catches the first CUDA
  use of any Python program (PyTorch, CuPy, JAX, TensorFlow, Numba) that wasn't
  started through gpuq, and queues it. CPU-only code is never touched.
- **Heavy CPU jobs too.** Every job also needs cores and RAM, and a CPU-only job
  (`gpuq run --no-gpu --cpus 8 --mem 4G`) waits for those alone. Cores busy outside the
  queue count against what jobs may use, and a job's thread pools are sized to its
  cores. See [CPU jobs](#cpu-jobs).
- **Measure, then run.** `gpuq profile` runs a short version of your job alone
  on the GPU, reports peak VRAM, GPU saturation, cores, RAM and the extrapolated
  runtime, and prints the exact flags for `gpuq run`.
- **Packs the card safely.** Admission by VRAM budget (with headroom kept for
  the desktop), a saturation cap, job slots, priorities, EASY backfill and a
  thermal hold, with an ETA for every waiting job.
- **No daemon.** Every client runs the same deterministic scheduling pass inside
  an SQLite transaction. There is nothing to keep alive; jobs whose owner died
  are reaped, and a reused PID is never mistaken for its owner.
- **See everything.** A GTK 4 / libadwaita app shows live GPU charts, every
  process on the GPU (queued or not), the cores and RAM in use, the queue with
  ETAs, a log of every job with the VRAM, GPU time, cores and RAM it really
  used, and for training jobs their curves (loss, KL, return, ...), found in their
  TensorBoard logs.
- **Made for AI agents.** A drop-in [`CLAUDE.md` policy](docs/claude-gpu-policy.md)
  makes every Claude Code session measure its GPU jobs and heavy CPU jobs and
  queue them.
- **Zero dependencies.** Standard-library Python, so the guard works inside
  whatever interpreter or venv a Python program uses.

## Quick start

```bash
git clone https://github.com/Skytlz/gpuq.git && cd gpuq
./bin/gpuq install     # gpuq on PATH, the Python guard for shells and desktop apps, the app entry
# open a new terminal, then
gpuq doctor            # checks the guard, the queue database and GPU telemetry

gpuq profile --extrapolate 20/5000 -- python train.py --max-steps 20   # measure a short run
gpuq run --from-profile 1 -- python train.py                           # queue the real run

gpuq profile --extrapolate 3/250 -- blender -b scene.blend -s 1 -e 3 -a    # the same for a render: 3 frames,
gpuq run --from-profile 2 -- blender -b scene.blend -s 1 -e 250 -a         # then all 250

gpuq status                                                            # running, waiting, ETAs

gpuq run --no-gpu --cpus 8 --mem 4G --time 10m -- make -j8             # a CPU job: waits for cores and RAM
```

Prefer a package? There are [`.deb`, `.rpm` and Arch builds](#packages).

Python programs that use CUDA go through the queue even when started without gpuq.
Without estimates they are queued as **exclusive** (the whole GPU), so measuring first
gets a job on the GPU sooner. A script can also declare itself:
`GPUQ_VRAM=2G GPUQ_UTIL=40 GPUQ_TIME=10m python script.py`. Other programs, Blender
among them, are queued only when you start them with `gpuq run`; started without it,
they count as VRAM in use outside the queue.

## The desktop app

Run `gpuq gui`, or open **GPU Queue** from the app grid.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/screenshots/queue-light.png" alt="Queue page: capacity meters, running jobs with progress, waiting jobs with ETAs"><br>
<b>Queue</b>: capacity left (GPU, cores and RAM), running jobs against their time estimates, waiting jobs in order with ETAs.</td>
<td width="50%" valign="top"><img src="docs/screenshots/job-dark.png" alt="Job details: result, runtime, VRAM, GPU use, cores, RAM and energy, with charts over the run"><br>
<b>Job details</b>: VRAM, GPU use, cores and RAM over the whole run (cores and RAM alone for a CPU-only job), against the estimates it was submitted with, and the job's <a href="#training-curves">training curves</a> when it logs any.</td>
</tr>
<tr>
<td valign="top"><img src="docs/screenshots/programs-dark.png" alt="Programs on the GPU, split into queued jobs and programs outside the queue"><br>
<b>Programs on the GPU</b>: queued jobs, and everything outside the queue (desktop, browser, other GPU programs).</td>
<td valign="top"><img src="docs/screenshots/log-dark.png" alt="Job log table"><br>
<b>Job Log</b>: every job's result, wait, runtime, peak VRAM, average GPU use, average cores, peak RAM and energy (and its cost), with exceeded estimates flagged.</td>
</tr>
<tr>
<td valign="top"><img src="docs/screenshots/profiles-light.png" alt="Profiles page: measured jobs, one opened to show its figures and the recommended command"><br>
<b>Profiles</b>: what <code>gpuq profile</code> measured (VRAM, GPU saturation, cores, RAM, runtime), and the <code>gpuq run</code> flags it recommends, ready to copy.</td>
<td valign="top"><img src="docs/screenshots/policy-dark.png" alt="Policy page: scheduling limits, cores and RAM for jobs, electricity price"><br>
<b>Policy</b>: the limits every gpuq client shares: VRAM headroom, GPU jobs at once, thermal hold, cores and RAM for jobs, and the price of electricity.</td>
</tr>
</table>

The Monitor page charts GPU use, VRAM, temperature and power over the last 1, 5
or 15 minutes from the app's own samples (about one a second), or over the last
1, 6 or 24 hours from the samples gpuq keeps: every gpuq process that runs a
scheduling pass (the app, and any job waiting or running) records the GPU, cores
and RAM every 5 s, and the last 25 hours are kept. The short ranges also show
those stored samples for the time before the window opened, so they survive
restarting the app. While neither the app nor any job is around, nothing is
recorded, and the charts show a gap. **Show jobs** marks each job's run in a
strip above the charts, with lines where it started and stopped; hovering a job
names it, and the crosshair lists the jobs running at that moment.

On Linux the Monitor also has **CPU in use** and **RAM in use** tiles, and a chart
of each over the same ranges, queued jobs stacked under everything else. A line on
the CPU chart marks the cores jobs may fill (`cpu_cap`).

You can also queue a command from the app (profile it first, or run it with
estimates or a stored profile, optionally starting it right away; turn **Uses
the GPU** off for a CPU job, which has cores and RAM to fill in but no VRAM),
stop jobs, edit the shared policy, and get a notification when a job finishes.
Each waiting job's menu (⋮) moves it to the top, up, down or to the bottom of
the queue, or starts it now. Starting a job ahead of the queue asks first when
other jobs are running, since gpuq then doesn't check that it fits. The pause
button in the header pauses or starts the whole queue. The window adapts down to
phone width.

<sub>Screenshots show a staged demo session: simulated GPU, CPU and RAM readings, with made-up jobs.</sub>

## How it works

```mermaid
flowchart LR
    R["gpuq run / gpuq profile<br/><i>you, scripts, AI agents</i>"]
    G["any Python program<br/><i>first CUDA use is caught by the guard</i>"]
    S["gpuq status, the app"]
    N["NVML<br/><i>VRAM per process, utilization,<br/>temperature, power</i>"]
    H["/proc (Linux)<br/><i>cores and RAM in use,<br/>per job and outside the queue</i>"]
    DB[("queue.db<br/>SQLite, WAL")]
    N & H --> R & G & S
    R & G & S -->|"one scheduling pass<br/>per transaction"| DB
```

There is **no daemon**. Every participant (a waiting `gpuq run`, a guarded
Python process, `gpuq status`, the app) runs the same scheduling pass inside an
exclusive SQLite transaction: reap jobs whose owner died, take in the GPU's
state (from NVML) and the cores and RAM in use (from `/proc`), plan, and mark
the jobs that may start. They all see one queue, and there is no service to keep
alive.

### Three layers of enforcement

| Layer | What it catches | How |
|---|---|---|
| **Guard** (`pyhook/sitecustomize.py` → `gpuq/guard.py`) | *Every* Python process with `pyhook` on `PYTHONPATH` (installed into `~/.bashrc` and `~/.config/environment.d`) | Wraps `torch.cuda._lazy_init`, the single choke point for first CUDA use from Python *and* C++ (`.cuda()`, `device="cuda"`). Frameworks that grab the GPU eagerly (`cupy`, `jax`, `tensorflow`, `pycuda.autoinit`, `numba.cuda`) are gated at import. An unsubmitted process is queued (as **exclusive** unless it sets `GPUQ_VRAM`/`GPUQ_UTIL`/`GPUQ_TIME`) and blocks until admitted. TensorBoard's writer modules are watched too, but never queue anything: the guard only notes the event files they open, for the [training curves](#training-curves). |
| **Wrapper** (`gpuq run`) | Jobs submitted with estimates | Queues with declared VRAM / saturation / cores / RAM / runtime, or with `--no-gpu` for cores and RAM alone, runs the command when admitted, records its real usage, and warns on overruns. The guard inside the child sees that an ancestor holds a GPU slot and lets it through. |
| **Policy** ([`docs/claude-gpu-policy.md`](docs/claude-gpu-policy.md)) | Claude Code sessions | Copied into `~/.claude/CLAUDE.md`: every session measures VRAM, GPU saturation and time to complete with `gpuq profile` before submitting with `gpuq run`, and does the same with `--no-gpu` for heavy CPU jobs. The guard prints a reminder when a Claude session skips this. |

Not covered: CPU work (queue it yourself, see [CPU jobs](#cpu-jobs)), GPU programs that
aren't Python scripts, like Blender (start them with `gpuq run`), and Python started with `-I`/`-E`/`-S`
or with a scrubbed `PYTHONPATH`. `GPUQ_DISABLE=1` is an emergency escape hatch.

### Admission policy (`gpuq/scheduler.py`)

Each job declares **VRAM** (peak MiB), **saturation** (% GPU-Util, the share
of time kernels run), **cores** and **RAM**, and **time** (expected runtime). A
waiting job *fits* if, together with everything running:

* **VRAM**: `Σ max(declared, measured) + new ≤ total − external − headroom`.
  *External* is VRAM held by processes outside the queue (desktop, browser),
  measured live. A job that grows past its estimate is charged its real usage.
* **Saturation**: `Σ util + new ≤ util_cap` (100). Two 45 % jobs share the
  card; two 100 % jobs never time-slice each other.
* **Count**: `running GPU jobs < max_running` (4).
* **Exclusive**: no other GPU job runs next to an exclusive job (the default when
  there are no estimates).
* **Thermal**: at or above `max_temp_c` (83 °C, 181 °F) no *additional* GPU job starts
  next to running ones.
* **Cores**: `Σ max(declared, measured) + new ≤ cpu_cap − busy outside the queue`.
  `cpu_cap` 0 means all logical CPUs but two. What programs outside the queue keep busy
  is averaged over half a minute.
* **RAM**: `Σ max(declared, measured) + new ≤ total − used outside the queue − mem_headroom`
  (4 GiB).

The first five are for GPU jobs: a CPU-only job skips them, and an exclusive job has the
GPU to itself but may run next to CPU-only jobs. Cores are for CPU-only jobs: a GPU job
doesn't wait for them, since on a busy computer it still runs, if slower, while an idle
GPU does nothing at all. Its cores (one when it doesn't say) count all the same, so
CPU-only jobs leave them free. RAM is for both kinds. Cores and RAM are checked where
gpuq can read the computer's load: Linux for now.

**Order**: each waiting job has a position. A new job goes after the waiting jobs of
equal or higher priority, so by default that's priority, then FIFO; `gpuq move` (or the
app) changes positions afterwards. `gpuq start` and `gpuq run --now` skip the queue
altogether: the job starts at once, next to whatever is running, and gpuq doesn't check
that it fits. **Backfill** (EASY): if the head job does not fit, a later job may start
now only if it fits now *and* its declared runtime ends before the head job's earliest
possible start (a running job without a runtime counts as never ending). Good time
estimates therefore cut queueing delay without starving big jobs. GPU jobs and CPU-only
jobs each keep their order among themselves, so each kind has its own head job. Across
kinds, a GPU job may start ahead of a CPU-only job that waits for cores or RAM, and a
CPU-only job ahead of a GPU job that waits for the GPU, if it leaves that job the RAM it
needs or ends before that job could start. **Progress guarantee**: when no queued job is
running, the head job is always admitted, even if its estimate exceeds the free VRAM,
cores or RAM, so the queue can't wedge. `gpuq status` replays the policy forward in time
to give each waiting job an estimated start.

### Measuring a job (`gpuq profile`)

```bash
gpuq profile --extrapolate 20/5000 -- python train.py --max-steps 20
```

Runs the command **exclusively** (a clean measurement that throttles nobody: no
other GPU job runs, and unless you give `--cpus` no CPU-only job starts next to
it, though one already running carries on) and samples NVML every 0.2 s:

* **Peak VRAM**: memory of the whole process tree, driver overhead (the CUDA context) included,
  cross-checked against `torch.cuda.max_memory_reserved()` collected by the
  guard at exit.
* **GPU saturation**: mean / p90 / max GPU-Util while the job holds GPU memory
  (startup excluded).
* **Time**: wall clock, split into startup and GPU phase. `--extrapolate RUN/TOTAL`
  scales the GPU phase to the real run, e.g. 20 profiled steps of 5000.
* **Cores and RAM** (Linux): mean / p90 cores and peak RAM of the process tree.
* **Thermals**: max temperature, power and any clock-throttle reasons.

It prints the flags to use (`--vram` = peak × 1.1 + 256 MiB, `--util` = p90
rounded up to 5 %, `--cpus` = p90 rounded up to half a core, `--mem` = peak ×
1.15 + 256 MiB, `--time` = estimate × 1.2 + 10 s) and stores them as profile
`#N` for `gpuq run --from-profile N`. `--max-time` (default 5m) stops runaway
profiles.

### CPU jobs

The cores and the RAM are shared too. A job that keeps many cores busy slows everything
else down, GPU jobs included, since each needs a free core to feed the GPU. A job that
runs the computer out of RAM gets a program killed. Nothing catches CPU work the way the
guard catches CUDA: there is no single point where a program starts using the CPU. So
heavy CPU jobs are queued by asking, like `gpuq run` for the GPU:

```bash
gpuq profile --no-gpu --extrapolate 50/1000 -- python sweep.py --n 50   # cores, RAM, time
gpuq run --no-gpu --cpus 6 --mem 3G --time 40m -- python sweep.py
gpuq run --no-gpu --cpus 8 --time 10m -- make -j8
```

* **Cores** are logical CPUs kept busy: CPU-seconds per second over the job's whole
  process tree, children included. `--cpus 1.5` is fine; without `--cpus` a job counts
  as one core.
* **RAM** is the process tree's private resident memory (anonymous and shared-memory
  pages, not the libraries every process maps).
* **Estimates, not limits**: gpuq doesn't stop a job that uses more cores or RAM than it
  declared. It counts what the job really uses, and warns when the job ends.
* **Threads**: `--cpus N` sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and `RAYON_NUM_THREADS` to N (rounded up)
  unless the job sets them itself, and always `GPUQ_CPUS`, for pools a program sizes on its
  own (`make -j`, `pytest -n`, `multiprocessing.Pool`).
* **Outside the queue**: every scheduling pass reads the whole computer's busy cores and
  RAM, and charges what the queue's own jobs don't use to "outside". `gpuq status` lists
  the busiest programs outside the queue, grouped by program and folder, and marks those
  started from a Claude Code session.
* **Profiles** of CPU jobs take every core the queue hands out (or `--cpus N`), so without
  `--cpus` they start only when no other job is running. They average the cores over each
  second, scale the whole run with `--extrapolate`, and report how long its threads waited
  for a CPU while ready to run (`/proc/PID/task/*/schedstat`). Over 15 % means a busy
  computer skewed the measurement. `gpuq profile` of a GPU job reports its cores and RAM
  too, and recommends `--no-gpu` when the program never touched the GPU. `gpuq run
  --from-profile` of such a profile queues a CPU-only job, without `--no-gpu`.
* **CUDA inside a CPU job** is still queued for the GPU: the guard queues it as a job of
  its own, on the CPU job's cores.

### Usage history

Every scheduling pass also records, at most every 2 s, each running job's VRAM
and its own SM utilization (NVML per-process counters), plus whole-GPU
utilization, and on Linux the cores and RAM of the job's process tree. A
CPU-only job's GPU use is only what its own processes did, never the whole
GPU's. `gpuq run` runs a pass every 2 s while its job is alive, so usage is
recorded even when nothing else is polling. When a job ends, its peak VRAM, mean
utilization, CPU time and peak RAM are kept on the job (`gpuq history` and the
Job Log show them, the CPU time as average cores); samples are kept for 30 days.

### Energy and electricity cost

Each scheduling pass also counts the GPU's energy since the previous one, from the
GPU's own energy counter (NVML, Volta and newer; it keeps counting while gpuq is
not running, so a gap is still counted) or, without one, from its power reading
over gaps of up to 30 s. It is added to the day's total and split among the
running GPU jobs by their own SM utilization (equally when that is unknown), so
each keeps the energy the GPU used while it ran. CPU-only jobs get none of it.
These figures are the GPU board alone, not the rest of the computer.

Set your electricity price to see costs: `gpuq config energy_price=0.15
currency=$` (any symbol or code: `€`, `£`, `kr`, ...), or **Electricity** on the
app's Policy page. Costs are always worked out at the price set now, also for
past jobs. The Monitor shows the energy and cost of today and this month, and a
chart of it per hour (the last 24 h) or per day (the last 7 or 30 days), queued
jobs stacked under everything else; the Job Log and job details show each job's, `gpuq status` shows today, this month and the
total, `gpuq history` has an ENERGY column, and `gpuq energy [--days N]` lists
each day with the part jobs used.

### Training curves

gpuq shows the curves each job logs while it trains: loss, entropy, KL, return,
learning rate, any scalar under any name. They are in the app under **Job details
→ Training**, and on the command line with `gpuq metrics`. gpuq reads the job's
own log files, with no TensorBoard install needed, and finds them like this:

* **TensorBoard writers are found on their own.** The guard watches the
  `EventFileWriter` of `tensorboard` and of `tensorboardX` and notes each event
  file one opens inside a gpuq job. That covers `torch.utils.tensorboard.SummaryWriter`,
  tensorboardX, and what is built on them: PyTorch Lightning's `TensorBoardLogger`,
  the Hugging Face `Trainer` with `report_to="tensorboard"`, Stable-Baselines3's
  `tensorboard_log`. Nothing to change in the script.
* **TensorFlow and Keras** write their logs from native code, out of the guard's
  sight. Name the folder: `gpuq run --tb logs -- python train.py` (or **TensorBoard
  folder** in the app's New Job dialog). The event files in it and its subfolders
  count if they were created from 60 s before the job started until it ended, so
  older runs in the folder stay out; two jobs that log to one folder at the same
  time see each other's files. When a job's files are in several folders, the folder
  goes before each tag: `train/epoch_loss`, `validation/epoch_loss` (a name they all
  end in is left out: `runs/a/tb` and `runs/b/tb` give `a/` and `b/`).
* **Logs gpuq didn't see** (TensorFlow's, or a job's from before gpuq looked for
  writers) can be added to the job afterwards: **Add Folder…** in Job details →
  Training, or `gpuq metrics JOB --tb DIR`. A folder counts as with `gpuq run --tb`,
  its event files from the job's run; nothing is added if none are. One event file
  (`--tb FILE`) counts as it is.
* **Numbers the script sends itself**, instead of TensorBoard or as well:

  ```python
  try:
      from gpuq import metrics
  except ImportError:  # gpuq not installed, or Python started with -I
      metrics = None
  ...
  if metrics:
      metrics.log(step, {"loss/entropy": entropy}, kl=kl, lr=lr)
  ```

  Names with a `/` go in the dict, plain ones as keywords. A value is anything
  `float()` takes (numbers, numpy scalars, one-element tensors). Outside a gpuq job
  `log()` does nothing (a program the guard queued is in its job from its first CUDA
  use on), and it never raises into the program. Each process appends to a file of
  its own, up to 128 MiB; past that, its values are dropped.

A job's own processes never touch the queue database. What they record goes to
files in `~/.local/state/gpuq/metrics/` (`%LOCALAPPDATA%\gpuq\metrics` on Windows):
`JOB.sources` lists the files the job's curves are in, and `JOB.PID.jsonl` holds what
`metrics.log()` sent. TensorBoard files aren't copied: gpuq reads them where the job
wrote them, so moving or deleting a run's folder takes its curves with it. A new
job starts with none of these files: any left under its number (by a queue whose
`queue.db` was deleted) are removed when it is queued.

In the app, a job with curves gets a **Training** section: one chart per tag
against the training step, the raw values faint under the smoothed line, grouped by
prefix (`loss/`, `episode/`) as TensorBoard groups them, with a filter by tag and a
**Smoothing** slider (TensorBoard's; 0.6 to begin with). A running job's curves
refresh every 5 s. On the command line, `gpuq metrics JOB` lists every tag:

```console
$ gpuq metrics 12
job 12 ppo (done) · 1 TensorBoard file · step 200,015,872 · updated yesterday 16:21

TAG                  POINTS  STEPS       LAST      MIN       MAX
episode/return_mean  720     11.5M–200M  130.8     43.69     136
loss/approx_kl       763     262k–200M   0.004704  0.003571  0.0438
loss/entropy         763     262k–200M   1.373     1.298     3.356
opt/lr               763     262k–200M   3.03e-5   3.03e-5   0.0003
...
```

Tag patterns pick tags and draw each one's curve as a sparkline. A pattern with `*`,
`?` or `[` is a glob over the whole tag; any other picks the tags that contain it,
in any case. `--smooth W` applies TensorBoard's smoothing (0 to 0.999):

```console
$ gpuq metrics 12 'episode/return*' entropy approx_kl --smooth 0.6
job 12 ppo (done) · 1 TensorBoard file · step 200,015,872 · updated yesterday 16:21

TAG                  STEPS       LAST      MIN       MAX     CURVE (smoothed 0.6)
episode/return_mean  11.5M–200M  130.8     43.69     136     ▁▃▅▇▇██▇▇▇██████▇▇▇▇▇▇▇▇▇▇▇▇▇▇
loss/approx_kl       262k–200M   0.004704  0.003571  0.0438  ▅▆███▇▆▅▅▅▆▆▅▅▄▄▄▄▄▃▃▃▃▂▂▂▂▂▁▁
loss/entropy         262k–200M   1.373     1.298     3.356   ▆██▅▄▅▅▅▅▅▅▅▄▄▃▃▃▃▂▂▂▂▂▁▁▁▁▁▁▁
```

`--json` is for scripts and Claude sessions: the job, its files and each tag's
count, steps, last, min and max; with patterns, also the matching tags' points
(`[step, value, wall_time]`; `--smooth` adds the smoothed value after `value`),
evenly thinned to `--max-points` (500 by default, 0 for all). `gpuq metrics` exits
with 1 if the patterns match no tag, and 2 if there is no such job.

```console
$ gpuq metrics 12 loss/entropy --json --max-points 3
{
  ...
  "tags": {
    "loss/entropy": {
      "count": 763,
      "first_step": 262144,
      "last_step": 200015872,
      "last": 1.372502088546753,
      "min": 1.2984135150909424,
      "max": 3.356086254119873,
      "points": [
        [262144, 2.36765193939209, 1796766806.896014],
        [100139008, 1.9311261177062988, 1796767507.043212],
        [200015872, 1.372502088546753, 1796768200.558941]
      ]
    }
  }
}
```

What it doesn't do:

* Only scalars are read. Histograms, images, text and hparams are skipped.
* PyTorch's `SummaryWriter` flushes its file every 2 minutes (`flush_secs=120`), so
  a running job's curves can be up to that far behind. A smaller `flush_secs` or
  `writer.flush()` brings them sooner.
* The guard is loaded when Python starts: a program that was already running when
  gpuq was updated to this version doesn't record its writers (its next run will).
  Nor does Python started without the guard (`-I`, `-E`, `-S`, a scrubbed
  `PYTHONPATH`); for those, give the folder with `--tb DIR`, or add it afterwards.
* Weights & Biases, MLflow, CSV and other loggers aren't read. Log to TensorBoard as
  well, or send the numbers with `metrics.log()`.

## Commands

```
gpuq status [--watch] [--json]        GPU, CPU and RAM, running and waiting jobs, ETAs, busiest programs
gpuq profile [--extrapolate R/T] [--max-time 5m] [--log FILE] [--json] -- CMD
gpuq run --vram 3.5G --util 60 --time 25m [--cpus N] [--mem 4G] [--name N] [--priority P] [--hard-limit] [--log FILE] -- CMD
gpuq run --no-gpu --cpus 8 --mem 4G --time 30m -- CMD   a CPU job: waits for cores and RAM only
gpuq profile --no-gpu [--cpus N] ... -- CMD   measure a CPU job's cores, RAM and runtime
gpuq run --from-profile N -- CMD
gpuq run --now ... -- CMD             start right away, even next to running jobs
gpuq run --tb DIR ... -- CMD          curves from the TensorBoard logs in DIR (TensorFlow, Keras)
gpuq move ID top|bottom|up|down|N     change a waiting job's place (N as in the # column of status)
gpuq move ID --before ID / --after ID
gpuq start ID...                      start waiting jobs now, ahead of the queue
gpuq pause                            running jobs finish; waiting jobs keep their place, none starts
gpuq resume                           start the queue again (and restart jobs a shutdown left waiting)
gpuq history / gpuq profiles          estimates vs. measured, stored profiles
gpuq metrics JOB [TAG-PATTERN ...] [--smooth W] [--json] [--max-points N]   training curves
gpuq metrics JOB --tb DIR             add TensorBoard logs gpuq didn't see to a job
gpuq energy [--days N] [--json]       GPU energy and its cost per day (energy_price, currency)
gpuq exporter [--listen HOST:PORT] [--history N] [--once]   Prometheus metrics on /metrics
gpuq cancel ID...                     cancel waiting / SIGTERM running
gpuq config [key=value ...]           headroom_mb, util_cap, max_running, max_temp_c, cpu_cap, mem_headroom_mb, ...
gpuq gui [--page monitor|queue|log|profiles|policy]
gpuq install / uninstall / doctor
```

`--hard-limit` turns `--vram` into a torch allocator cap
(`set_per_process_memory_fraction`), so an overrun OOMs that job instead of its
neighbours. `--log FILE` sends the command's output to a file, which the app
links from the job. `--tb DIR` (more than once for several folders) names where the
command writes TensorBoard logs that the guard can't see, mostly TensorFlow's and
Keras's; see [Training curves](#training-curves).

`gpuq start` and `--now` are for when you know better than the estimates, e.g. a
small job that should not wait behind a long exclusive one. gpuq warns when the
job's declared VRAM is more than is free, when it asked for the whole GPU (then
no other GPU job starts until it ends), when it is a profiling run (jobs next to
it skew its measurements) and when it takes more cores or RAM than are free, but
starts it anyway. If the GPU runs out of memory, this job or a running one can
crash.

`gpuq pause` stops the queue from starting jobs. Running jobs carry on, waiting
jobs keep their places, new jobs join the line, and `gpuq start ID` still starts
one by hand. `gpuq resume` (Start in the app) lets the queue go again.

### Prometheus metrics

`gpuq exporter` serves everything `gpuq status` knows on
`http://127.0.0.1:9853/metrics`: the GPU (VRAM, utilization, temperature, power,
energy), the computer's cores and RAM, the queue (paused, running, waiting, finished),
each running and waiting job (declared and measured VRAM, utilization, cores and RAM,
place in line, estimated start), the last finished jobs (`--history N`) and the
processes on the GPU. Units are Prometheus's: bytes, seconds, joules, ratios from 0
to 1. A value that is not measured is left out, and so are VRAM, utilization and
energy of CPU-only jobs (`gpu="0"` in `gpuq_job_info`). The energy totals and the
finished jobs are gauges, because both can go down. `gpuq exporter --once` prints the
same page and exits.

Each job ID makes new time series. With many short jobs, `--history 0` leaves out the
finished ones and keeps their number down.

```yaml
scrape_configs:
  - job_name: gpuq
    static_configs:
      - targets: ["127.0.0.1:9853"]
```

It is optional and starts only when you start it. Each scrape is a scheduling pass, as with `gpuq status`.
Run it as the user whose jobs are queued, on Windows also with the same rights (elevated if the jobs are): gpuq takes
a process it may not look at for ended. There is no login, and job and process
names are shown (command lines are not), so `--listen` it beyond localhost only on
a network you trust.

### Sleep, shutdown, restart and closed terminals

While a job runs, its gpuq process keeps the computer from going to sleep
(`hold_sleep`, on by default; "Keep the computer awake while a job runs" on the
app's Policy page): a GPU program running across suspend and resume can crash, or
leave the screen black on some systems. On Linux this is a logind sleep inhibitor
(`systemd-inhibit --list` shows it as GPU Queue), so suspend waits, whether
automatic or by hand; `systemctl suspend -i` overrides it with an admin password,
and closing a laptop's lid still suspends. On Windows, Windows doesn't sleep on its
own while a job runs, but Sleep chosen by hand still works. The lock goes with the
job's gpuq process, however that ends. Waiting jobs don't hold it: they come
through a suspend unharmed.

The queue lives in a file, so it survives a restart, and suspend doesn't touch
it at all. What doesn't survive a shutdown is the `gpuq run` process that holds
each job. To bring its job back, `gpuq run` saves the command, its folder and its
environment in `~/.local/state/gpuq/jobs/ID.json`, readable by you alone and
deleted once the job starts. Then:

* **A waiting job** whose `gpuq run` ends without being told to cancel (shutdown,
  logout, SIGTERM, a kill) keeps its place in the queue, *parked*. `gpuq resume`
  starts a new gpuq in the background for each parked job, in its saved folder
  and environment, with its output in a log file (its `--log`, or
  `~/.local/state/gpuq/logs/job-ID.log`). Ctrl-C still cancels a waiting job.
* **A closed terminal** (SIGHUP) doesn't park the job: a background gpuq takes
  it over right away, and the job runs when its turn comes, with output to the
  log file.
* **After a restart**, the queue comes back **paused**, with the parked jobs in
  their places, until you press Start (`gpuq resume`). With
  `gpuq config start_at_login=true` (or "Start waiting jobs when I log in" in the
  app), a login entry runs `gpuq resume --login` instead and starts them for you,
  unless you had paused the queue yourself.
* **A job that was running** when the computer shut down is marked
  `interrupted` and isn't run again: it may have half-written its output, and
  only you know whether to rerun it.

On Windows, a console window closing counts as a closed terminal, and log-off or
shutdown as SIGTERM. With Fast Startup on, "shut down" hibernates Windows
instead, so gpuq pauses the queue itself when it is told the session is ending.
Jobs queued by the guard (a program started without `gpuq run`) are part of that
program, so they end with it.

Programs that started waiting under an older gpuq keep its code in memory, and
their scheduling passes still order the queue by priority, then FIFO, until they
exit. The capacity rules hold either way; only the order can drift until then.
Code older than `gpuq pause` doesn't know about a paused queue or parked jobs;
the queue database holds both against it (since schema 11), so such programs
can't start jobs in a paused queue or mark parked jobs `lost`.

## Failure handling

* **Dead owners**: every job records its owner PID plus `/proc` start time, so
  a reused PID isn't mistaken for the owner. A pass that finds the owner gone
  marks the job `lost` and frees its slot, or parks it if it can be restarted
  (see [Sleep, shutdown, restart and closed terminals](#sleep-shutdown-restart-and-closed-terminals)).
* **Orphans**: `gpuq run` children get `PR_SET_PDEATHSIG`, so killing the
  wrapper kills the job rather than leaving an untracked GPU user.
* **Signals**: Ctrl-C while waiting cancels the queue entry; SIGTERM parks it and
  SIGHUP hands it to a background gpuq. While running, signals are forwarded to
  the child and its exit code is propagated; a job stopped by SIGTERM or SIGHUP
  is recorded as `interrupted`.
* **Nested / child processes**: a process whose ancestor holds a slot (DataLoader
  workers, `gpuq run` inside a job, launchers) reuses it instead of deadlocking. A
  CPU-only job has no GPU slot to reuse: CUDA work inside one queues for the GPU.
* **Fail-open**: if the queue itself is broken (database unreadable, ...), the
  guard warns and lets the program run. The queue must never become the outage.

## Requirements

* Linux, or Windows 10/11 (x64), with an NVIDIA GPU and driver. Telemetry comes from NVML
  (`libnvidia-ml.so` / `nvml.dll`, via ctypes), with `nvidia-smi` as a fallback.
* Cores and RAM are measured on Linux only, from `/proc`. On Windows `--no-gpu` jobs run,
  but nothing holds them back for cores or RAM, and their usage isn't recorded.
* Python 3.9 or newer. The core uses only the standard library.
* For the app: PyGObject with GTK ≥ 4.12 and libadwaita ≥ 1.5.
  Arch: `pacman -S python-gobject gtk4 libadwaita` ·
  Debian/Ubuntu: `apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1` ·
  Fedora: `dnf install python3-gobject gtk4 libadwaita`.
  When `gpuq gui` runs inside a venv without PyGObject, it hands over to the
  system Python.

## Install

### Packages

[Releases](https://github.com/Skytlz/gpuq/releases) carry a `.deb` (Debian 13, Ubuntu
24.04 and newer) and an `.rpm` (Fedora), and [`packaging/arch/PKGBUILD`](packaging/arch/PKGBUILD)
builds an Arch package. Each installs gpuq under `/usr/lib/gpuq` with `gpuq` on `PATH`
and the app in the app grid:

```bash
sudo apt install ./gpuq_0.1.0-rc3_all.deb          # Debian / Ubuntu
sudo dnf install ./gpuq-0.1.0-rc3.noarch.rpm       # Fedora
makepkg -si                                        # Arch, in packaging/arch
gpuq install                                       # then, as each user whose programs go through the queue
```

A package never turns the guard on by itself: `gpuq install` adds it for the user who
runs it, and `gpuq uninstall` removes it.

### Windows

Releases also carry `gpuq-<version>-windows-x64-setup.exe`, which installs `gpuq` and the
GPU Queue app (Python and GTK included) for the current user, with no administrator rights.
Its Tasks page has one checkbox for each change to your environment: the guard on
`PYTHONPATH` and `gpuq` on `PATH`. Uninstalling removes both and keeps the job history.
`gpuq-<version>-windows-x64.zip` is the same folder, to unpack anywhere and set up with
`gpuq.exe install`.

The Windows build is new, and not signed yet ([`docs/signing.md`](docs/signing.md)).
SmartScreen warns about an unknown publisher. Smart App Control, where it is on, lets an
unsigned program run only if Microsoft's cloud reputation service trusts it. On our test
laptop, with Smart App Control on, this release installed and ran, but a later build can get
a different verdict. Design notes and the hardware test are in
[`docs/windows-port.md`](docs/windows-port.md).

### From a checkout

```bash
./bin/gpuq install     # ~/.local/bin/gpuq, a PYTHONPATH block in ~/.bashrc,
                       # ~/.config/environment.d/60-gpuq.conf, and the GPU Queue app entry + icon
gpuq install --no-shell --no-session   # only the command and the app entry
gpuq doctor --python /path/to/venv/bin/python
gpuq uninstall         # reverts all of it, keeps the job history
```

The `PYTHONPATH` block sits at the top of `~/.bashrc` because that file returns
early for non-interactive shells. `environment.d` covers apps started from the
desktop (VS Code, Jupyter) after the next login. The hook chains to any other
`sitecustomize` further down `sys.path`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

`test_scheduler.py` covers the pure policy: budgets, exclusivity, priority,
backfill, thermal hold, cores and RAM, and ETA simulation. `test_integration.py`
runs real processes against a fake GPU (`GPUQ_FAKE_GPU`) and a fake `torch`:
serialization vs. sharing, the VRAM budget, the guard, slot reuse by children,
cancellation, reordering, starting jobs ahead of the queue, reaping after
SIGKILL, profiling, usage sampling, CPU-only jobs (with a fake computer's load,
`GPUQ_FAKE_HOST`), schema migration and the desktop entry. `test_curves.py`
covers the training curves: the guard's writer hook, `metrics.log()`, `--tb`
folders, the reader on event files written by the real torch `SummaryWriter` and
in Keras's layout (`tests/data/tb`), the app's Training section, `gpuq metrics`,
and whole runs from a job's program to `gpuq metrics --json`. `test_exporter.py`
covers the Prometheus page and its server. CI runs the suite
on Python 3.9 and 3.13, and builds the `.deb`, `.rpm` and Arch package and
test-installs each in a clean Debian, Ubuntu, Fedora and Arch container
(`packaging/smoke-test.sh`). The system was also validated on a real GPU with
PyTorch 2.15 / CUDA 13.2.

## License

[MIT](LICENSE)
