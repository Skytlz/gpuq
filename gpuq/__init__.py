"""gpuq: a cooperative, daemonless queue for one shared NVIDIA GPU.

Every CUDA Python program on this machine is admitted through the queue:
explicitly via ``gpuq run`` / ``gpuq profile``, or implicitly by the
CUDA-init guard (``gpuq.guard``) that ``pyhook/sitecustomize.py`` installs
into every interpreter that has ``pyhook`` on its PYTHONPATH.

The package is stdlib-only and supports Python 3.9+, because the guard is
imported by whichever interpreter (system or venv) runs the CUDA program.
"""

__version__ = "0.1.0rc1"
