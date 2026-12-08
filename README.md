# gpuq: a queue every CUDA Python program goes through

One GPU (RTX 4070 SUPER, 12 GB) is shared by the desktop and several Claude
Code sessions that each want to run PyTorch. Unmanaged, two training runs on
the GPU at once mean time-slicing (both slow down), OOM crashes when VRAM runs
out, and a card that sits at its power or thermal limit and throttles. `gpuq`
admits GPU work only when it fits, and makes everyone *measure* their job
first so the scheduler can pack jobs safely.

```
 Claude session A          Claude session B           you, in a terminal
 gpuq profile -- ...       gpuq run --vram 3G ...     python train.py   (no wrapper)
        |                         |                         |
        |                         |                 pyhook/sitecustomize.py
        |                         |                 -> gpuq.guard: wraps torch.cuda._lazy_init
        v                         v                         v
 +-------------------------------------------------------------------+
 |  ~/.local/state/gpuq/queue.db   (SQLite, WAL, BEGIN IMMEDIATE)     |
 |  jobs: waiting | running | done | failed | cancelled | lost       |
 |  every client runs the same deterministic scheduling pass:        |
 |  reap dead owners -> read NVML -> plan() -> mark admitted jobs     |
 +-------------------------------------------------------------------+
                                  ^
                     NVML via ctypes (memory, per-process VRAM,
                     util, temperature, power, throttle reasons)
```

There is **no daemon**. Every participant (a waiting `gpuq run`, a guarded
Python process, `gpuq status`) runs the same scheduling pass inside an
exclusive SQLite transaction, so they all see one queue and there's no
service to keep alive. Everything is stdlib-only Python ≥ 3.8, because the
guard runs inside whatever interpreter or venv the CUDA program uses.

## Three layers of enforcement

| Layer | What it catches | How |
|---|---|---|
| **Guard** (`pyhook/sitecustomize.py` → `gpuq/guard.py`) | *Every* Python process that has `pyhook` on `PYTHONPATH` (installed into `~/.bashrc` and `~/.config/environment.d`) | Wraps `torch.cuda._lazy_init`, the single choke point for first CUDA use from Python *and* C++ (`.cuda()`, `device="cuda"`). CPU-only torch is never blocked. Frameworks that grab the GPU eagerly (`cupy`, `jax`, `tensorflow`, `pycuda.autoinit`, `numba.cuda`) are gated at import. An unsubmitted process is queued, as **exclusive** unless it sets `GPUQ_VRAM`/`GPUQ_UTIL`/`GPUQ_TIME`, and blocks until admitted. |
| **Wrapper** (`gpuq run`) | Jobs submitted with estimates | Queues with declared VRAM / util / runtime, runs the command when admitted, samples real usage, warns on overruns. The guard inside the child sees that an ancestor holds a slot and lets it through. |
| **Policy** (`~/.claude/CLAUDE.md`) | Claude sessions | Every session must measure VRAM, GPU saturation and time to complete (`gpuq profile`) before submitting with `gpuq run`. The guard prints a reminder when a Claude session skips this. |

Not covered: non-Python CUDA binaries (wrap them in `gpuq run`), and Python
started with `-I`/`-E`/`-S` or with a scrubbed `PYTHONPATH`. `GPUQ_DISABLE=1`
is an emergency escape hatch.

## Admission policy (`gpuq/scheduler.py`)

Each job declares **VRAM** (peak MiB), **util** (% "GPU-Util", the share of
time kernels run) and **time** (expected runtime). A waiting job *fits* if,
together with everything running:

* **VRAM**: `Σ max(declared, measured) + new ≤ total − external − headroom`.
  *External* is VRAM held by non-queued processes (desktop, browser), measured
  live from NVML. A job that grows past its estimate is charged its real usage.
* **Saturation**: `Σ util + new ≤ util_cap` (100). Two 45 % jobs share the
  card; two 100 % jobs never time-slice each other.
* **Count**: `running < max_running` (4).
* **Exclusive**: nothing runs next to an exclusive job (the default when there
  are no estimates).
* **Thermal**: at or above `max_temp_c` (83 °C) no *additional* job starts
  next to running ones.

**Order**: priority, then FIFO. **Backfill** (EASY): if the head job does
not fit, a later job may start now only if it fits now *and* its declared
runtime ends before the head job's earliest possible start, computed from
running jobs' declared runtimes. Good time estimates therefore cut queueing
delay without starving big jobs. **Progress guarantee**: when nothing queued
is running, the head job is always admitted, even if its estimate exceeds
free VRAM, so the queue can't wedge. `gpuq status` replays the policy forward
in time to show each waiting job's estimated start.

## Measuring a job (`gpuq profile`)

```
gpuq profile --extrapolate 20/5000 -- python train.py --max-steps 20
```

Runs the command **exclusively** (a clean measurement that throttles nobody)
and samples NVML every 0.2 s:

* **Peak VRAM**: NVML memory of the whole process tree, CUDA context included,
  cross-checked against `torch.cuda.max_memory_reserved()` collected by the
  guard at exit.
* **GPU saturation**: mean / p90 / max device GPU-Util while the job holds GPU
  memory (startup excluded).
* **Time**: wall clock, split into startup and GPU phase. `--extrapolate RUN/TOTAL`
  scales the GPU phase to the real run, e.g. 20 profiled steps of 5000.
* Thermals: max temperature, power and any clock-throttle reasons.

It prints the flags to use (`--vram` = peak × 1.1 + 256 MiB, `--util` = p90
rounded up to 5 %, `--time` = estimate × 1.2 + 10 s) and stores them as profile
`#N` for `gpuq run --from-profile N`. `--max-time` (default 5m) stops runaway
profiles. A stopped run gives no total time, so profile a workload that
finishes.

## Commands

```
gpuq status [--watch] [--json]        GPU, running and waiting jobs, ETAs
gpuq profile [--extrapolate R/T] [--max-time 5m] [--json] -- CMD
gpuq run --vram 3.5G --util 60 --time 25m [--name N] [--priority P] [--hard-limit] [--log FILE] -- CMD
gpuq run --from-profile N -- CMD
gpuq history / gpuq profiles          estimates vs. measured, stored profiles
gpuq gui [--page monitor|queue|log|profiles|policy]   the desktop app (below)
gpuq cancel ID...                     cancel waiting / SIGTERM running
gpuq config [key=value ...]           headroom_mb, util_cap, max_running, max_temp_c, backfill, ...
gpuq install / uninstall / doctor
```

Without the wrapper, a Python program can declare itself:
`GPUQ_VRAM=2G GPUQ_UTIL=40 GPUQ_TIME=10m python script.py`.
`--hard-limit` turns `--vram` into a torch allocator cap
(`set_per_process_memory_fraction`): an overrun then OOMs that job instead of
its neighbours. `--log FILE` (on `run` and `profile`) sends the command's
output to a file; the app links to it from the job.

**Usage history.** Every scheduling pass also records, at most every 2 s, each
running job's VRAM and its own SM utilization (NVML per-process counters), plus
whole-GPU utilization, in `job_samples` (kept 30 days). `gpuq run` runs a pass
every 2 s while its job is alive, so a job's usage is recorded even when
nothing else is polling. When the job ends, its peak VRAM and mean
utilization are summarized onto the job row (what `gpuq history` shows).

## Desktop app (`gpuq gui`)

A GTK 4 / libadwaita app (PyGObject; GTK >= 4.12, libadwaita >= 1.5), listed
as **GPU Queue** in the app grid after `gpuq install`. It is a normal
gpuq client: about once a second it runs a scheduling pass on a background thread.

* **Monitor**: utilization, VRAM, temperature and power, now and over the last
  1/5/15 minutes (VRAM stacked as queued jobs vs. everything else, with the
  thermal-hold and power-limit lines); VRAM by owner; and **every process on the
  GPU**, split into *Queued jobs* (owned by a gpuq job) and *Not queued* (GNOME
  Shell, browsers, anything else), with each one's VRAM and SM use.
* **Queue**: capacity left (VRAM / saturation / job slots), running jobs with
  progress against their time estimate, waiting jobs in order with ETAs. Stop
  or remove a job (with confirmation).
* **Job Log**: every finished job with its result, wait, runtime, peak VRAM and
  average GPU use; estimates that were exceeded are flagged. Open a job for its
  VRAM and GPU-use charts over the run, every detail, and its output log.
* **Profiles**: stored measurements, with a button that copies the `gpuq run` flags.
* **Policy**: the shared scheduler settings, plus an installation health check.
* **+** queues a command from the app (profile it first, or run it with
  estimates or a stored profile); notifications when jobs finish.

The window adapts down to 360 px (bottom view switcher).

## Failure handling

* **Dead owners**: every job records its owner PID plus `/proc` start time, so
  a reused PID isn't mistaken for the owner. A pass that finds the owner gone
  marks the job `lost` and frees its slot.
* **Orphans**: `gpuq run` children get `PR_SET_PDEATHSIG`, so killing the
  wrapper kills the job rather than leaving an untracked GPU user.
* **Signals**: Ctrl-C or SIGTERM while waiting cancels the queue entry. While
  running, signals are forwarded to the child and its exit code is propagated.
* **Nested / child processes**: a process whose ancestor holds a slot (DataLoader
  workers, `gpuq run` inside a job, launchers) reuses it instead of deadlocking.
* **Fail-open**: if the queue itself is broken (DB unreadable, ...), the guard
  warns and lets the program run. The queue must never become the outage.

## Install

```
./bin/gpuq install      # ~/.local/bin/gpuq, PYTHONPATH block in ~/.bashrc, ~/.config/environment.d/60-gpuq.conf,
                        # and the GPU Queue app entry + icon in ~/.local/share
gpuq install --no-shell --no-session   # only the command and the app entry
gpuq doctor --python /path/to/venv/bin/python
gpuq uninstall          # reverts all of it, keeps history
```

The `PYTHONPATH` block sits at the top of `~/.bashrc` because that file returns
early for non-interactive shells. `environment.d` covers GUI-launched apps
(VS Code, Jupyter) after the next login. The shim chains to any other
`sitecustomize` further down `sys.path`.

## Tests

```
python3 -m unittest discover -s tests -v
```

`test_scheduler.py` covers the pure policy: budgets, exclusivity, priority,
backfill, thermal hold and ETA simulation. `test_integration.py` runs real
processes against a fake GPU (`GPUQ_FAKE_GPU`) and a fake `torch`, covering
serialization vs. sharing, the VRAM budget, the guard, slot reuse by children,
cancellation, reaping after SIGKILL, profiling, usage sampling, schema
migration, and the app's desktop entry. The system was also
validated on the real GPU with torch 2.15 / CUDA 13.2.
