# Build the Windows installer from a PyInstaller folder (signed or not):
#
#     pwsh packaging/windows/build_installer.ps1 -Dist dist\gpuq -Out dist\installer
#
# Installs Inno Setup with Chocolatey if it isn't there. Prints the installer's path.
param([Parameter(Mandatory)][string]$Dist, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$version = (Select-String -Path (Join-Path $root "gpuq\__init__.py") -Pattern '^__version__ = "(.+)"$').Matches[0].Groups[1].Value
$numeric = [regex]::Match($version, '^\d+\.\d+\.\d+').Value + ".0"

function Find-Iscc {
    Get-ChildItem "${env:ProgramFiles(x86)}\Inno Setup*\ISCC.exe", "$env:ProgramFiles\Inno Setup*\ISCC.exe" -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}
$iscc = Find-Iscc
if (-not $iscc) {
    choco install innosetup --no-progress -y | Out-Host
    $iscc = Find-Iscc
    if (-not $iscc) { throw "Inno Setup is not installed" }
}
$Dist = (Resolve-Path $Dist).Path
$Out = [IO.Path]::GetFullPath($Out)
& $iscc /Q "/DAppVersion=$version" "/DFileVersion=$numeric" "/DDistDir=$Dist" "/O$Out" (Join-Path $PSScriptRoot "gpuq.iss") | Out-Host
if ($LASTEXITCODE) { throw "ISCC failed with exit code $LASTEXITCODE" }
Join-Path $Out "gpuq-$version-windows-x64-setup.exe"
