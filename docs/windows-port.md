# Windows port: findings and design

Work in progress on the `windows-port` branch. Goal: a signed Windows installer
with the CLI, the guard and the GPU Queue app (GTK 4 / libadwaita).

## What the hardware probe found

`tools/win_probe.py` on an RTX 5050 Laptop GPU (Windows 11 build 26300, driver
573.01, WDDM, hybrid with an Intel iGPU), plus GitHub's Windows runners for
everything that needs no GPU:

| Question | Answer |
|---|---|
| NVML per-process VRAM | `n/a` for every process (WDDM; documented in `nvml.h`) |
| PDH `\GPU Process Memory(*)\Dedicated Usage` | tracks a CUDA process exactly: 81 MB context + allocations, 0 MB error at 640 / 1280 / 1920 MB |
| PDH `\GPU Engine(*)\Utilization Percentage` | 0 % on every engine of the CUDA process while NVML showed 75-99 % SM: unusable for CUDA |
| NVML `nvmlDeviceGetProcessUtilization` | works under WDDM (SM % per process) |
| NVML device memory | v1 `used` = sum of PDH dedicated + v2 `reserved` (329 MB here) |
| `cuMemGetInfo` | reports ~764 MB more in use than NVML (WDDM budget accounting) |
| Which adapter is the NVIDIA one | DXGI adapter LUID (vendor 0x10DE) = the LUID in the counter instance names |
| Job Objects | kill-on-close and TerminateJobObject end the whole tree, grandchildren included |
| Ctrl+Break to a process group | reaches Python as `KeyboardInterrupt` with a SIGBREAK handler, also through a venv's `python.exe` redirector and the `py` launcher; needs a console (a hidden one is fine) |
| Command line / start time / parent of another process | NtQueryInformationProcess(ProcessCommandLineInformation), GetProcessTimes, Toolhelp32: all work |
| Limited queries | 118 of 205 processes (system services) refuse even PROCESS_QUERY_LIMITED_INFORMATION for a normal user |
| SQLite WAL, `msvcrt.locking` | work |
| sitecustomize via PYTHONPATH | loads in every Python tested, 3.9 to 3.15, including the new Python install manager |

**Smart App Control** (on by default on many new Windows 11 PCs, on on the test
laptop) asks Microsoft's cloud reputation service about each program and DLL, and
requires a valid signature only when the cloud has no confident verdict. On the test
laptop it blocked pip's `torch.dll` (WinError 4551) and an unsigned standalone Python
(0xC0E90002). Signed python.org Python, `nvcuda.dll`, `nvml.dll` and plain `.py` files
(including `sitecustomize.py`) run fine. Yet the unsigned v0.1.0-rc2 build installed and
ran there with Smart App Control on: none of its 137 binaries is signed, and the Code
Integrity log, which recorded the other blocks, has no entry for it. So a signature
alone doesn't predict the outcome, and a new build (new hashes) can get a different
verdict. Consequences:
- SignPath Foundation signs only "software artifacts built from their own source code".
  Upstream binaries such as the GTK and PyGObject DLLs "must not be signed using your
  subscription", though they "may be included in signed packages and installers"
  ([terms](https://signpath.org/terms)). So gpuq signs its installer and its own
  executables. python.org's Python DLL and `.pyd` files are already signed by the PSF.
  The Python runtime and GTK stack in the build stay unsigned, so where Smart App
  Control's cloud check has no verdict, Windows blocks them and neither `gpuq.exe` nor
  the app starts. The guard is unaffected: it is plain `.py` files run by the user's own
  Python.
- That matters less than it sounds: Smart App Control equally blocks PyTorch's unsigned
  `torch.dll` (and other CUDA stacks' DLLs), so a machine where gpuq has work to do
  usually has Smart App Control off already. SignPath reserves the right to require fully signed
  packages later; if that happens, the app needs signed GTK binaries from upstream.
- `gpuq doctor` reports when Smart App Control is on, because it can stop a user's
  CUDA stack from loading before gpuq is involved at all.
- On the test laptop, PyTorch can't run unless the user turns Smart App Control off,
  which is their call. Hardware tests use the CUDA driver API from signed Python instead.

## Design

**GPU telemetry** (`gpuq/nvml.py`, `gpuq/winapi.py`)
- Device totals, utilization, temperature, power, clocks: NVML (`nvml.dll`), as on Linux.
- Per-process VRAM: PDH `GPU Process Memory(*)\Dedicated Usage` on the NVIDIA adapter's LUID.
- Per-process utilization: NVML, as on Linux.
- Which processes are on the GPU: PDH instances with dedicated memory on the NVIDIA LUID, plus NVML's compute/graphics lists (which also give the kind).
- The NVIDIA LUID comes from DXGI. With several NVIDIA adapters, match on PCI device id, then on order.

**Processes** (`gpuq/procs.py` dispatches to `gpuq/winapi.py`)
- Liveness compares creation times, so a reused PID never passes. If a process can't be opened and a start time was recorded, it is treated as gone: gpuq's own jobs can always be opened.
- Ancestry walks Toolhelp parent IDs. Windows doesn't reparent orphans, so the walk stops at a "parent" that started after its child (a reused PID).

**Running jobs** (`gpuq/runner.py`)
- `gpuq run` starts the command suspended in a new process group, puts it in a Job Object (kill-on-close: if gpuq dies, the job dies), then resumes it. This uses documented calls only: OpenProcess, a Toolhelp thread snapshot and ResumeThread.
- To stop a job, gpuq sends Ctrl+Break, then terminates the Job Object after 15 s (30 s for profiles).
- The runner sets `GPUQ_BREAK_INTERRUPT=1`. The guard then makes Ctrl+Break act like Ctrl+C, so a training script's save-on-interrupt code runs. It does this with a console control handler that raises a real SIGINT. A Python-level SIGBREAK handler isn't enough: on Windows only SIGINT wakes the main thread from `time.sleep()`, which CI showed.
- `gpuq cancel` (or the app) records a cancel request in the database. The job's `gpuq run` checks for it and stops the job as above. A job queued by the guard alone (no wrapper) is terminated, like SIGTERM on Linux.
- A process waiting in the queue can be interrupted with Ctrl+C or Ctrl+Break.
- Ctrl+Break needs a console shared with the job. If `gpuq run` has none (started detached by an app, or by `pythonw`), the job gets a hidden console of its own (no window). gpuq attaches to that console only while it sends Ctrl+Break. The job's output still reaches gpuq's stdout and stderr: gpuq passes them on explicitly, since a new console would otherwise take them.

**Guard install**: `gpuq install` prepends the pyhook folder to the per-user `PYTHONPATH` in `HKCU\Environment`, then broadcasts `WM_SETTINGCHANGE`. `gpuq uninstall` removes it again. MSIX can't do this: it redirects registry writes.

**Guard package lookup**: `pyhook/gpuq` is a symlink, and Windows checkouts usually lack symlinks. `sitecustomize.py` then loads the package from `../gpuq` directly.

**State**: `%LOCALAPPDATA%\gpuq` (or `GPUQ_HOME`).

## Plan

1. Platform layer and process control (this branch): the above, with the test suite passing on Windows CI.
2. Hardware test on the laptop (the Windows Claude session): `tools/win_hwtest.py` runs real CUDA jobs (driver API, no PyTorch) through `gpuq run`, `gpuq profile`, `gpuq cancel` and the guard in a throwaway state directory, and measures what a snapshot costs. Status: 8/8 checks passed on the RTX 5050 laptop. The released v0.1.0-rc2 Windows build was then run on the same laptop by its owner, and worked as expected.
3. GUI on Windows: GTK 4 + libadwaita via gvsbuild (MSYS2 as fallback), Windows wording on the Policy page, detached job launch. Status: the app runs on Windows CI with MSYS2's GTK 4.24 and libadwaita 1.10 (every page renders; screenshots are a CI artifact), and the whole test suite also passes under MSYS2's Python.
4. Build: PyInstaller (one folder: `gpuq.exe` + `gpuq-gui.exe`) with the plain-source `gpuq` package and `pyhook` next to it, an Inno Setup per-user installer, SignPath signing, CI, release assets. Status: CI builds the folder (`packaging/windows/gpuq.spec`) and the installer (`packaging/windows/gpuq.iss`), runs both as a user would, and installs and uninstalls silently. The installer asks before each change to the user's environment and won't replace files while a gpuq program runs. Release tags sign and publish them; signing waits on the SignPath Foundation application (`docs/signing.md`).
