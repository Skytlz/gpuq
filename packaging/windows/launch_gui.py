"""Entry point of gpuq-gui.exe (the Windows build): the app, without a console window."""
import os
import sys

if sys.stderr is None:  # a windowed program has nowhere to print errors: keep them in a log
    from gpuq import config

    logs = os.path.join(config.home(), "logs")
    os.makedirs(logs, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(logs, "app.log"), "a", buffering=1, encoding="utf-8")

from gpuq.gui.app import main  # noqa: E402

sys.exit(main())
