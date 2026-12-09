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
        if not os.path.isdir(os.path.join(here, "gpuq")) and "gpuq" not in sys.modules:
            # No pyhook/gpuq symlink (a Windows checkout): load the package next to pyhook/
            # under its own name, without putting the whole repository on sys.path.
            import importlib.util

            pkg = os.path.join(os.path.dirname(here), "gpuq")
            if os.path.isfile(os.path.join(pkg, "__init__.py")):
                spec = importlib.util.spec_from_file_location(
                    "gpuq", os.path.join(pkg, "__init__.py"), submodule_search_locations=[pkg])
                mod = importlib.util.module_from_spec(spec)
                sys.modules["gpuq"] = mod
                spec.loader.exec_module(mod)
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
