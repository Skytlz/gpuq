# Built by packaging/build.sh, which defines pkg_version (0.1.0~rc1) and src_version (0.1.0rc1).
%global __os_install_post %{nil}

Name:           gpuq
Version:        %{pkg_version}
Release:        1%{?dist}
Summary:        Queue that every CUDA program on a shared GPU goes through
License:        MIT
URL:            https://github.com/Skytlz/gpu-queue
Source0:        gpuq-%{src_version}.tar.gz
BuildArch:      noarch
Requires:       python3 >= 3.9
Recommends:     python3-gobject
Recommends:     gtk4 >= 4.12
Recommends:     libadwaita >= 1.5

%description
gpuq admits every CUDA Python program on a shared NVIDIA GPU through one
queue that knows how much VRAM and compute each job needs, so jobs run side by
side when they fit and wait their turn when they don't.

It includes a guard that queues Python programs at their first CUDA use, a
profiler that measures a job's peak VRAM, GPU saturation and runtime, and a
GTK 4 / libadwaita app to watch the GPU and manage the queue. Run
"gpuq install" as each user whose programs should go through the queue.

%prep
%setup -q -n gpuq-%{src_version}

%build
# Pure Python: nothing to build.

%install
sh packaging/install-tree.sh %{buildroot}

%post
# The guard imports gpuq in every Python process: keep its bytecode compiled.
python3 -m compileall -q /usr/lib/gpuq/gpuq /usr/lib/gpuq/pyhook/sitecustomize.py >/dev/null 2>&1 || :

%preun
# Only on erase: during an upgrade the old package's %%preun runs after the new %%post.
if [ "$1" -eq 0 ]; then
    find /usr/lib/gpuq -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || :
fi

%files
%license LICENSE
%doc %{_docdir}/gpuq/README.md
%doc %{_docdir}/gpuq/claude-gpu-policy.md
%dir %{_docdir}/gpuq
/usr/lib/gpuq
%{_bindir}/gpuq
%{_datadir}/applications/io.gpuq.Monitor.desktop
%{_datadir}/icons/hicolor/scalable/apps/io.gpuq.Monitor.svg

%changelog
* Tue Dec 08 2026 Skytlz <Skytlz@users.noreply.github.com> - 0.1.0~rc3-1
- Windows: piped output uses the console's code page

* Tue Dec 08 2026 Skytlz <Skytlz@users.noreply.github.com> - 0.1.0~rc2-1
- Queue order (gpuq move) and starting jobs ahead of the queue (gpuq start, run --now)
- Windows build

* Tue Dec 08 2026 Skytlz <Skytlz@users.noreply.github.com> - 0.1.0~rc1-1
- First release candidate
