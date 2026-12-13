# Shared GPU: every PyTorch / CUDA job goes through the `gpuq` queue

<!-- Copy this into ~/.claude/CLAUDE.md (all projects) or a project's CLAUDE.md so every
     Claude Code session on the machine measures its GPU jobs and queues them. Adjust the
     first paragraph to your hardware. -->

This machine has ONE GPU shared by the desktop and by several Claude sessions running
at the same time. GPU jobs running side by side without coordination crash each other
with out-of-memory errors, slow each other down by time-slicing, and push the card into
power/thermal throttling. So all CUDA Python work is admitted through `gpuq`.

A guard loaded into every Python process catches the first CUDA use of any program not
started via `gpuq` and queues it as EXCLUSIVE (whole GPU, unknown duration). Skipping the
steps below does not get you past the queue. It just makes your job block everyone else
and wait longer.

## Before you run any PyTorch (or other CUDA) script, you MUST measure:

1. **Estimated VRAM usage**: peak GPU memory of the process, CUDA context included.
2. **GPU saturation**: how busy it keeps the GPU (% GPU-Util while it runs).
3. **Time to complete**: wall-clock runtime of the *full* run.

### How

1. `gpuq status`: see what is running or queued (profiling waits for an idle GPU).
2. Profile a SHORT version of the workload (a few steps, a tiny data subset, or one
   epoch), never the full run:
   ```
   gpuq profile --extrapolate 20/5000 -- python train.py --max-steps 20
   ```
   `--extrapolate RUN/TOTAL` means "units profiled / units in the real run" and scales
   the measured time. `--max-time` caps the profile (default 5m). It runs exclusively,
   reports peak VRAM, GPU saturation (mean/p90) and duration, and prints the exact
   `gpuq run` flags (they include the job's cores and RAM: `--cpus`, `--mem`).
3. Tell the user the three numbers before launching anything long (> ~10 min) or large
   (> ~half the VRAM).
4. Submit the real run with the measured numbers:
   ```
   gpuq run --name <short-name> --vram 3.5G --util 60 --time 25m -- python train.py
   gpuq run --from-profile <id> -- python train.py      # same thing, from the stored profile
   ```
   Run it in the background whenever it may wait in the queue or run longer than
   ~1 minute, and check on it with `gpuq status`. To see how its training is going,
   `gpuq metrics <id>` lists every scalar it logged (loss, KL, return, ...; `--json`
   for last/min/max), and `gpuq metrics <id> 'loss/*' --json --max-points 50` the
   matching tags' points. TensorBoard writers (SummaryWriter, Lightning, HF Trainer,
   SB3) are found on their own; for TensorFlow/Keras logs add `--tb <logdir>` to `gpuq run`.

### Rules

- Use measured numbers, not guesses. If even a short profile is impossible (e.g. it
  would OOM), estimate from model size (fp32 + AdamW training ≈ 16 bytes/param plus
  activations; fp16 inference ≈ 2 bytes/param plus activations), say that it is an
  estimate, and round up.
- Do not bypass the queue: no `GPUQ_DISABLE=1`, no `python -I`/`-E`/`-S`, no scrubbing
  `PYTHONPATH`, unless the user explicitly asks for it.
- Never `gpuq cancel` or kill GPU jobs you did not start. Other sessions own them.
- If gpuq warns that a job exceeded its VRAM or time estimate, re-profile and use the
  new numbers next time.
- Not gated, no measurement needed: CPU-only PyTorch, and calls like
  `torch.cuda.is_available()` / `device_count()` that don't allocate on the GPU.

## Heavy CPU jobs go through the queue too

The cores and RAM are shared the same way. A program that keeps many cores busy for
minutes slows every other session's work, and GPU jobs too, since each needs a free core
to feed the GPU. Running out of RAM gets a program killed. Nothing catches CPU work on
its own: queue it yourself.

**Queue it** when a run is expected to:
- keep 2 or more cores busy for more than ~2 minutes (parallel test suites, `make -j`
  builds, simulations, sweeps, data processing, multi-process rollouts), or
- keep 1 core busy for more than ~15 minutes, or
- use more than ~4 GB of RAM.

Quick commands (git, linters, a single test, short scripts) stay outside the queue.

### How

1. Measure a short version, without taking the GPU:
   ```
   gpuq profile --no-gpu --extrapolate 50/1000 -- python sweep.py --n 50
   ```
   It reports cores (mean/p90), peak RAM and time, and prints the `gpuq run` flags. It
   also says when the computer was too busy for a clean measurement.
2. Submit the real run with the measured numbers, in the background:
   ```
   gpuq run --no-gpu --name sweep --cpus 6 --mem 3G --time 40m -- python sweep.py
   gpuq run --no-gpu --name build --cpus 8 --time 10m -- make -j8
   gpuq run --from-profile <id> -- python sweep.py
   ```
   `--cpus N` sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and the like, and `GPUQ_CPUS`, to N:
   size the job's own worker pools to N as well (`-j8`, `pytest -n 8`, or read `GPUQ_CPUS`),
   so it keeps to the cores it asked for.
3. `gpuq status` shows the cores and RAM in use (queued jobs and everything else), and
   the busiest programs outside the queue. A CPU job waits while the cores are full, also
   when programs outside the queue fill them. GPU jobs don't wait for cores.

- If gpuq warns that a job kept more cores busy or used more RAM than it asked for,
  re-profile and use the new numbers next time.
- Never `gpuq cancel` or kill CPU jobs you did not start either.
