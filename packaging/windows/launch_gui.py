"""Entry point of gpuq-gui.exe (the Windows build): the app, without a console window."""
import os
import sys

if os.name == "nt":  # while this exists, the installer asks to close gpuq first (AppMutex in gpuq.iss)
    import ctypes

    _RUNNING = ctypes.WinDLL("kernel32").CreateMutexW(None, False, "gpuq.Running")

if sys.stderr is None:  # a windowed program has nowhere to print errors: keep them in a log
    from gpuq import config

    logs = os.path.join(config.home(), "logs")
    os.makedirs(logs, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(logs, "app.log"), "a", buffering=1, encoding="utf-8")

if sys.argv[1:] == ["--resume-at-login"]:  # the login entry (gpuq config start_at_login=true)
    from gpuq.cli import main as cli_main  # noqa: E402

    sys.exit(cli_main(["resume", "--login"]))

from gpuq.gui.app import main  # noqa: E402

sys.exit(main())
