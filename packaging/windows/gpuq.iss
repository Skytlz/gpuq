; Inno Setup script for the Windows installer. Per-user: no administrator rights needed.
;
;     iscc /DAppVersion=0.1.0rc1 /DFileVersion=0.1.0.0 /DDistDir=<dist\gpuq> /O<out> packaging\windows\gpuq.iss
;
; Installs the PyInstaller folder (packaging/windows/gpuq.spec) to %LOCALAPPDATA%\Programs\gpuq
; and adds the app to the Start menu. It changes the user's environment only through
; `gpuq install`, and each change is a task on the wizard's Tasks page that the user can
; untick. The uninstaller runs `gpuq uninstall` first. The queue's own state
; (%LOCALAPPDATA%\gpuq: history, profiles, settings) is kept.

#ifndef AppVersion
  #error Pass /DAppVersion=<gpuq version>
#endif
#ifndef FileVersion
  #error Pass /DFileVersion=<n.n.n.n>
#endif
#ifndef DistDir
  #define DistDir "..\..\dist\gpuq"
#endif

[Setup]
AppId={{93A68E03-C05C-4511-AC7C-D5F5C263A5EF}
AppName=gpuq
AppVersion={#AppVersion}
AppVerName=gpuq {#AppVersion}
AppPublisher=Skytlz
AppPublisherURL=https://github.com/Skytlz/gpu-queue
AppSupportURL=https://github.com/Skytlz/gpu-queue/issues
DefaultDirName={autopf}\gpuq
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\..\LICENSE
WizardStyle=modern
SetupIconFile=gpuq.ico
UninstallDisplayIcon={app}\gpuq-gui.exe
UninstallDisplayName=gpuq
OutputBaseFilename=gpuq-{#AppVersion}-windows-x64-setup
Compression=lzma2/max
SolidCompression=yes
; New terminals and programs see the PATH / PYTHONPATH that `gpuq install` set.
ChangesEnvironment=yes
; gpuq.exe and gpuq-gui.exe hold this mutex while they run. Setup and the uninstaller wait
; for them to close rather than replace files under a running job; they never close them,
; since a gpuq.exe that is running a job would take the job down with it.
AppMutex=gpuq.Running
CloseApplications=no
; Read by the signing service (packaging/windows/signpath/installer.xml).
VersionInfoVersion={#FileVersion}
VersionInfoTextVersion={#AppVersion}
VersionInfoProductName=gpuq
VersionInfoProductVersion={#FileVersion}
VersionInfoProductTextVersion={#AppVersion}
VersionInfoDescription=gpuq setup
VersionInfoCopyright=Copyright (c) 2026 Skytlz. MIT License.

[Messages]
SetupAppRunningError=gpuq is running: a gpuq window, or a gpuq command, perhaps one that is running a GPU job.%n%nClose the window, wait for the jobs to finish (see "gpuq status"), then click OK.
UninstallAppRunningError=gpuq is running: a gpuq window, or a gpuq command, perhaps one that is running a GPU job.%n%nClose the window, wait for the jobs to finish (see "gpuq status"), then click OK.

[Tasks]
Name: "guard"; Description: "Queue every Python program's CUDA use (adds gpuq's guard to PYTHONPATH)"; GroupDescription: "Changes to your user environment (undone when you uninstall gpuq):"
Name: "path"; Description: "Add gpuq to PATH, so the ""gpuq"" command works in a terminal"; GroupDescription: "Changes to your user environment (undone when you uninstall gpuq):"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\gpuq"; Filename: "{app}\gpuq-gui.exe"; Comment: "See and manage the GPU queue"

[Run]
; Undo what an earlier install set up, then apply this install's choices.
Filename: "{app}\gpuq.exe"; Parameters: "uninstall"; Flags: runhidden waituntilterminated; StatusMsg: "Setting up gpuq for your user..."
Filename: "{app}\gpuq.exe"; Parameters: "{code:InstallArgs}"; Flags: runhidden waituntilterminated; StatusMsg: "Setting up gpuq for your user..."
Filename: "{app}\gpuq-gui.exe"; Description: "Open gpuq"; Flags: postinstall nowait skipifsilent

[UninstallRun]
Filename: "{app}\gpuq.exe"; Parameters: "uninstall"; Flags: runhidden waituntilterminated; RunOnceId: "gpuqUninstall"

[UninstallDelete]
; Bytecode that users' Pythons wrote next to the guard's source.
Type: filesandordirs; Name: "{app}\gpuq\__pycache__"
Type: filesandordirs; Name: "{app}\gpuq\gui\__pycache__"
Type: filesandordirs; Name: "{app}\pyhook\__pycache__"

[Code]
function InstallArgs(Param: String): String;
begin
  Result := 'install';
  if not WizardIsTaskSelected('guard') then
    Result := Result + ' --no-shell';
  if not WizardIsTaskSelected('path') then
    Result := Result + ' --no-path';
end;
