<#
.SYNOPSIS
    Builds VoiceTranscriber.exe (PyInstaller) and VoiceTranscriber-Setup.exe (Inno Setup) on Windows.
.PARAMETER IncludeDiarize
    Carry PyTorch and Transformers for speaker labels inside the installer (about 150 MB more).
    Without it the installer is small, and the app fetches them itself when Speaker Labels are added.
.PARAMETER RequireVcRuntime
    Stop when Microsoft's Visual C++ runtime files cannot be taken from a Visual Studio on this computer.
    Without it such a build is made anyway, and its app asks Microsoft's installer for the runtime.
#>
param(
    [switch]$IncludeDiarize,
    [switch]$RequireVcRuntime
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

Write-Host "==> Building vt-tinyasr, the program that runs TinyASR..." -ForegroundColor Cyan
# TinyASR publishes no programs to download: this build makes its own, from TinyASR's source at one
# fixed commit. Needs git and Rust (https://rustup.rs). It is built with Microsoft's runtime inside
# it, so that it starts on a Windows that has none.
& $Py packaging\build_tinyasr.py; Assert-Ok "Building vt-tinyasr"
$TinyAsr = Join-Path $Assets "tinyasr"

Write-Host "==> Collecting Microsoft's Visual C++ runtime..." -ForegroundColor Cyan
# The engine and PyTorch are built on Microsoft's C++ runtime, and a fresh Windows does not have it.
# Visual Studio hands those files out to go along with a program (its "REDIST list"; the terms are
# those of the Visual Studio this is built with). Unchanged copies ride in the installer, and the app
# puts them beside the programs that need them where Windows has none (transcriber/runtime.py).
$VcRuntime = Join-Path $Assets "vcruntime"
if (Test-Path $VcRuntime) { Remove-Item -Recurse -Force $VcRuntime }
$VcPacked = @{}
$VsFolders = @()
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $VsWhere) { $VsFolders = @(& $VsWhere -all -products * -property installationPath) }
foreach ($Arch in @("x64", "arm64")) {
    # Several versions can be installed side by side: the newest runs everything built for an older one.
    $Newest = $null
    foreach ($Vs in $VsFolders) {
        $Pattern = Join-Path $Vs "VC\Redist\MSVC\*\$Arch\Microsoft.VC*.CRT"
        foreach ($Dir in @(Get-Item -Path $Pattern -ErrorAction SilentlyContinue | Where-Object { $_.PSIsContainer })) {
            $Main = Join-Path $Dir.FullName "msvcp140.dll"
            if (-not (Test-Path $Main)) { continue }
            $Info = (Get-Item $Main).VersionInfo
            $Ver = [version]::new($Info.FileMajorPart, $Info.FileMinorPart, $Info.FileBuildPart, $Info.FilePrivatePart)
            if (-not $Newest -or $Ver -gt $Newest.Version) { $Newest = @{ Folder = $Dir.FullName; Version = $Ver } }
        }
    }
    if (-not $Newest) { continue }
    $Target = Join-Path $VcRuntime $Arch
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $Names = @()
    foreach ($File in Get-ChildItem -Path $Newest.Folder -Filter "*.dll" -File) {
        $Signature = Get-AuthenticodeSignature -LiteralPath $File.FullName
        if ($Signature.Status -ne "Valid" -or "$($Signature.SignerCertificate.Subject)" -notmatch "O=Microsoft Corporation") {
            throw "$($File.FullName) does not carry a valid signature of Microsoft's ($($Signature.Status))."
        }
        Copy-Item -LiteralPath $File.FullName -Destination $Target
        $Names += $File.Name
    }
    $VcPacked[$Arch] = $Newest
    Write-Host "    ${Arch}: version $($Newest.Version) from $($Newest.Folder)"
    Write-Host "         $($Names -join ', ')"
}
if (-not $VcPacked.ContainsKey("x64")) {
    $Lacking = "No Visual Studio with the Visual C++ runtime files (VC\Redist) was found on this computer"
    if ($RequireVcRuntime) { throw "$Lacking." }
    Write-Host "${Lacking}: this build's app asks Microsoft's installer for the runtime where Windows lacks it." -ForegroundColor Yellow
}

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

# vt-tinyasr goes in as the file it is: the app starts it as a program of its own (transcriber/paths.py).
$TinyInBuild = Join-Path $Root "dist\VoiceTranscriber\_internal\tinyasr"
if (Test-Path $TinyInBuild) { Remove-Item -Recurse -Force $TinyInBuild }
Copy-Item -Recurse -Path $TinyAsr -Destination $TinyInBuild
if (-not (Test-Path (Join-Path $TinyInBuild "vt-tinyasr.exe"))) { throw "vt-tinyasr.exe is not in the build." }

# Microsoft's files go in after PyInstaller is done. Handed to it, it takes them for libraries of the
# app itself and adds what they in turn load, from wherever on this computer it finds that.
if ($VcPacked.Count -gt 0) {
    $InBuild = Join-Path $Root "dist\VoiceTranscriber\_internal\vcruntime"
    if (Test-Path $InBuild) { Remove-Item -Recurse -Force $InBuild }
    Copy-Item -Recurse -Path $VcRuntime -Destination $InBuild
}
# They may only be passed on unchanged: see that the build holds them byte for byte.
foreach ($Arch in $VcPacked.Keys) {
    foreach ($File in Get-ChildItem -Path $VcPacked[$Arch].Folder -Filter "*.dll" -File) {
        $Shipped = Join-Path $Root "dist\VoiceTranscriber\_internal\vcruntime\$Arch\$($File.Name)"
        if (-not (Test-Path $Shipped) -or (Get-FileHash $Shipped).Hash -ne (Get-FileHash $File.FullName).Hash) {
            throw "Microsoft's $($File.Name) ($Arch) is not in the build as Visual Studio has it."
        }
    }
}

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
