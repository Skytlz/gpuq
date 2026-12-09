"""Entry point of gpuq-gui.exe (the Windows build): the app, without a console window."""
import sys

from gpuq.gui.app import main

sys.exit(main())
