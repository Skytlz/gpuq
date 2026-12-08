"""gpuq guard shim, loaded by every Python that has this directory on PYTHONPATH.

It installs the CUDA-init guard (see gpuq/guard.py), then chains to any other
``sitecustomize`` further down sys.path so we never shadow a distro/venv one.
It must never break interpreter startup, so everything is wrapped.
"""


def _gpuq_boot():
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    try:
        from gpuq import guard

        guard.install()
    except Exception as e:  # pragma: no cover - defensive
        if os.environ.get("GPUQ_DEBUG"):
            sys.stderr.write("[gpuq] guard failed to load: %r\n" % (e,))
    try:
        import importlib.machinery
        import importlib.util

        rest = [p for p in sys.path if p and os.path.abspath(p) != here]
        spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
        if spec is not None and spec.origin and os.path.abspath(spec.origin) != os.path.abspath(__file__):
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
    except Exception as e:  # pragma: no cover - defensive
        if os.environ.get("GPUQ_DEBUG"):
            sys.stderr.write("[gpuq] chained sitecustomize failed: %r\n" % (e,))


_gpuq_boot()
del _gpuq_boot
