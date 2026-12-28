<#
.SYNOPSIS
    Builds VoiceTranscriber.exe (PyInstaller) and VoiceTranscriber-Setup.exe (Inno Setup) on Windows.
.PARAMETER IncludeDiarize
    Bundle CPU PyTorch + transformers for built-in Nemotron 3 speaker diarization (larger installer).
#>
param(
    [switch]$IncludeDiarize
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

Write-Host "==> Building React UI..." -ForegroundColor Cyan
Push-Location (Join-Path $Root "ui")
if (Test-Path "package-lock.json") {
    npm ci --no-audit --no-fund
} else {
    npm install --no-audit --no-fund
}
npm run typecheck
npm test
npm run build
Pop-Location

Write-Host "==> Preparing Python build venv..." -ForegroundColor Cyan
$Venv = Join-Path $Root ".build-venv"
if (-not (Test-Path $Venv)) {
    python -m venv $Venv
}
$Py = Join-Path $Venv "Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install -r requirements-windows.txt pyinstaller

if ($IncludeDiarize) {
    Write-Host "==> Installing CPU PyTorch + transformers for speaker diarization..." -ForegroundColor Cyan
    & $Py -m pip install --index-url https://download.pytorch.org/whl/cpu torch
    & $Py -m pip install numpy transformers
}

Write-Host "==> Bundling VoiceTranscriber.exe with PyInstaller..." -ForegroundColor Cyan
$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--noconsole",
    "--name", "VoiceTranscriber",
    "--add-data", "transcriber/static;transcriber/static",
    "--add-data", "transcriber/diarize_worker.py;transcriber",
    "--hidden-import", "pyaudiowpatch",
    "--hidden-import", "pystray",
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
& $Py @PyInstallerArgs

$Iscc = Get-Command iscc -ErrorAction SilentlyContinue
if (-not $Iscc) {
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    if (Test-Path $DefaultIscc) { $Iscc = $DefaultIscc }
}

if ($Iscc) {
    Write-Host "==> Building Windows installer (VoiceTranscriber-Setup.exe)..." -ForegroundColor Cyan
    & $Iscc (Join-Path $Root "packaging\installer.iss")
    Write-Host "Done! Installer is in dist\installer\VoiceTranscriber-Setup.exe" -ForegroundColor Green
} else {
    Write-Host "Inno Setup (ISCC.exe) not found; portable folder is ready at dist\VoiceTranscriber\" -ForegroundColor Yellow
}
