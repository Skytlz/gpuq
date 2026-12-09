# Signing the Windows build

Windows releases are meant to be signed by the [SignPath Foundation](https://signpath.org),
which signs open-source projects for free. The CI side is done (`.github/workflows/windows.yml`,
jobs `sign` and `publish`); it starts signing once the SignPath project below exists.
Until then a `v*` tag publishes the Windows files unsigned.

## What gets signed

| File | Signed | Why |
|---|---|---|
| `gpuq.exe`, `gpuq-gui.exe` | yes | built from this repository |
| `gpuq-<version>-windows-x64-setup.exe` | yes | the Inno Setup installer, built from the signed programs |
| Python runtime, GTK 4, libadwaita and the other DLLs in the folder | no | SignPath Foundation signs only a project's own files; [its terms](https://signpath.org/terms) allow shipping upstream binaries unsigned next to them |
| `unins000.exe` (the uninstaller Setup writes) | no | Inno Setup can sign it only with a local signing tool during the build |

So Windows' warning for unknown publishers goes away for the installer and the programs.
**Smart App Control** is less predictable. It asks Microsoft's cloud reputation service
first, and requires a signature only when the cloud has no confident verdict. Then it blocks
the unsigned DLLs, and with them the program that loads them (`docs/windows-port.md`). The
unsigned v0.1.0-rc2 build, all 137 of its binaries unsigned, ran on the test laptop with
Smart App Control on. But each build has new file hashes and can get a different verdict.
If SignPath Foundation ever requires every file to be signed, or Smart App Control starts
blocking the build, the way out is a certificate of the project's own (for example Azure
Artifact Signing) that can sign everything.

## How a release is signed

1. Push a `v*` tag. The `build` job builds the folder and uploads it as the artifact
   `gpuq-windows-unsigned`.
2. The `sign` job asks SignPath to sign `gpuq.exe` and `gpuq-gui.exe` in it (artifact
   configuration `program`, `packaging/windows/signpath/program.xml`). A maintainer approves
   the request on signpath.io.
3. It builds the installer from the signed folder and asks SignPath to sign it (configuration
   `installer`, `packaging/windows/signpath/installer.xml`). A second approval.
4. It checks both signatures. The `publish` job then adds the installer and a ZIP of the
   folder to the GitHub release that `packages.yml` created.

Each signing request waits up to 5 hours for its approval, then the job fails and nothing is
published for Windows; re-run the failed jobs to try again.

SignPath checks that each file's ProductName is `gpuq` and its ProductVersion is the version
being released (`gpuq.__version__`, e.g. `0.1.0rc2`). The PyInstaller spec and the Inno Setup
script write both. One thing to watch on the first signed release: Inno Setup pads the
installer's version strings with trailing spaces (`"gpuq      "`), and SignPath's
documentation doesn't say whether it trims them. If the installer's signing request is
rejected for its metadata while the programs' request passes, that is the cause; ask
SignPath support how to match it.

## Setting it up (once)

The terms ask for a few things first:

- The Windows build has to be released before it can be signed: publish one release with the
  unsigned files (any `v*` tag does that now).
- Every team member uses multi-factor authentication on GitHub and on SignPath.
- The project's home page (the README) has a "Code signing policy" section (text below).

Then:

1. Apply at <https://signpath.org/apply> with the repository URL. The Foundation reviews the
   project and creates an organization for it on signpath.io.
2. On signpath.io, in that organization:
   - add the predefined trusted build system **GitHub.com** and link it to the project;
   - create the project with slug `gpu-queue`, linked to this repository;
   - add two artifact configurations, slugs `program` and `installer`, with the contents of
     `packaging/windows/signpath/program.xml` and `installer.xml`;
   - create the signing policy `release-signing` with the Foundation's certificate and manual
     approval;
   - create a CI user with submitter rights on that policy and copy its API token.
3. On GitHub, in the repository's Settings → Secrets and variables → Actions:
   - secret `SIGNPATH_API_TOKEN`: the API token;
   - variable `SIGNPATH_ORGANIZATION_ID`: the organization's ID.
   Different slugs can be set with the variables `SIGNPATH_PROJECT_SLUG` and
   `SIGNPATH_POLICY_SLUG`.

The next `v*` tag is then signed.

## Code signing policy (for the README)

Add this to the README when SignPath Foundation has accepted the project:

```markdown
## Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io), certificate by
[SignPath Foundation](https://signpath.org).

- Committers and reviewers: [members of this repository](https://github.com/Skytlz/gpu-queue/graphs/contributors)
- Approvers: [Skytlz](https://github.com/Skytlz)

Only gpuq's own programs and installer are signed. The Python runtime and the GTK libraries
shipped with the Windows build come from their upstream projects and are not signed by us.

### Privacy policy

This program will not transfer any information to other networked systems unless
specifically requested by the user or the person installing or operating it.
```

The privacy statement holds: gpuq and its app make no network connections. Neither do the
libraries the Windows build ships (Python, GTK, libadwaita).
