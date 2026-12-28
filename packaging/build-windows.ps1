<#
.SYNOPSIS
    Builds VoiceTranscriber.exe (PyInstaller) and VoiceTranscriber-Setup.exe (Inno Setup) on Windows.
.PARAMETER IncludeDiarize
    Carry PyTorch and Transformers for speaker labels inside the installer (about 150 MB more).
    Without it the installer is small, and the app fetches them itself when Speaker Labels are added.
#>
param(
    [switch]$IncludeDiarize
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

# PowerShell goes on after a program that failed; a build must not.
function Assert-Ok([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

$Version = (Select-String -Path (Join-Path $Root "transcriber\__init__.py") -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
Write-Host "==> Voice Transcriber $Version" -ForegroundColor Cyan

Write-Host "==> Building React UI..." -ForegroundColor Cyan
Push-Location (Join-Path $Root "ui")
npm ci --no-audit --no-fund; Assert-Ok "npm ci"
npm run typecheck; Assert-Ok "The UI's type check"
npm test; Assert-Ok "The UI's tests"
npm run build; Assert-Ok "The UI's build"
Pop-Location

Write-Host "==> Preparing Python build venv..." -ForegroundColor Cyan
$Venv = Join-Path $Root ".build-venv"
if (-not (Test-Path $Venv)) {
    python -m venv $Venv; Assert-Ok "Creating the build environment"
}
$Py = Join-Path $Venv "Scripts\python.exe"
& $Py -m pip install --upgrade pip; Assert-Ok "pip"
& $Py -m pip install -r requirements-windows.txt pyinstaller; Assert-Ok "Installing the build's packages"

if ($IncludeDiarize) {
    Write-Host "==> Installing CPU PyTorch + transformers for speaker labels..." -ForegroundColor Cyan
    & $Py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0; Assert-Ok "Installing PyTorch"
    & $Py -m pip install -r requirements-diarize.txt; Assert-Ok "Installing Transformers"
}

Write-Host "==> Drawing the icon..." -ForegroundColor Cyan
$Assets = Join-Path $Root ".build-assets"
& $Py packaging\make_icon.py $Assets; Assert-Ok "Drawing the icon"

Write-Host "==> Bundling VoiceTranscriber.exe with PyInstaller..." -ForegroundColor Cyan
$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--noconsole",
    "--name", "VoiceTranscriber",
    "--icon", (Join-Path $Assets "icon.ico"),
    "--add-data", "transcriber/static;transcriber/static",
    "--add-data", "transcriber/diarize_worker.py;transcriber",
    "--hidden-import", "pyaudiowpatch",
    "--hidden-import", "pystray",
    "--hidden-import", "truststore",
    "--hidden-import", "transcriber.diarize_worker"
)
if ($IncludeDiarize) {
    $PyInstallerArgs += @(
        "--copy-metadata", "torch",
        "--copy-metadata", "transformers",
        "--copy-metadata", "safetensors",
        "--copy-metadata", "huggingface_hub",
        "--copy-metadata", "tokenizers"
    )
}
$PyInstallerArgs += "launcher.py"
& $Py @PyInstallerArgs; Assert-Ok "PyInstaller"

$Iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($Iscc) { $Iscc = $Iscc.Source }
if (-not $Iscc) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) { $Iscc = $DefaultIscc }
}

if ($Iscc) {
    Write-Host "==> Building Windows installer (VoiceTranscriber-Setup.exe)..." -ForegroundColor Cyan
    & $Iscc "/DMyAppVersion=$Version" (Join-Path $Root "packaging\installer.iss"); Assert-Ok "Inno Setup"
    Write-Host "Done! Installer is in dist\installer\VoiceTranscriber-Setup.exe" -ForegroundColor Green
} else {
    Write-Host "Inno Setup (ISCC.exe) not found; portable folder is ready at dist\VoiceTranscriber\" -ForegroundColor Yellow
}
