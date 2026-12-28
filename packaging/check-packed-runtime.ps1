<#
.SYNOPSIS
    Are the app's own copies of Microsoft's Visual C++ runtime what the engine and the voice software load?
.DESCRIPTION
    For after a first use with VT_ASSUME_NO_VC_RUNTIME=1 (the release workflow does that). A build machine
    has the runtime in Windows itself, so "it started" proves nothing there. This starts both programs and
    asks Windows where each of the runtime's libraries in them came from. One that came from Windows'
    own folder would be missing on a computer that has no runtime, and that fails the check.
.PARAMETER DataDir
    The app's data folder of that first use (--data-dir).
#>
param(
    [Parameter(Mandatory = $true)][string]$DataDir
)

$ErrorActionPreference = "Stop"
$DataDir = (Resolve-Path -LiteralPath $DataDir).Path.TrimEnd("\")
$Problems = @()

# The libraries a running program holds, once it holds $Marker. A Python environment's python.exe hands
# on to the Python it was made from, so the program's children are looked at too.
function Get-LoadedLibraries([System.Diagnostics.Process]$Started, [string]$Marker, [int]$Seconds) {
    $Deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $Deadline) {
        $Ids = @($Started.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($Started.Id)" | ForEach-Object { [int]$_.ProcessId })
        foreach ($Id in $Ids) {
            $Modules = @()
            try { $Modules = @((Get-Process -Id $Id -ErrorAction Stop).Modules) } catch { continue }
            if ($Modules | Where-Object { $_.ModuleName -ieq $Marker }) {
                Start-Sleep -Seconds 2      # what it loads right after the marker
                return @((Get-Process -Id $Id).Modules)
            }
        }
        if ($Started.HasExited -and $Ids.Count -eq 1) { break }
        Start-Sleep -Milliseconds 300
    }
    return @()
}

function Stop-Tree([System.Diagnostics.Process]$Started) {
    $Children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($Started.Id)" | ForEach-Object { [int]$_.ProcessId })
    foreach ($Id in $Children + @($Started.Id)) {
        Stop-Process -Id $Id -Force -ErrorAction SilentlyContinue
    }
}

function Test-Program([string]$What, [string]$Program, [string[]]$Arguments, [string]$Marker, [string[]]$Needed) {
    Write-Host "${What}:"
    $Started = Start-Process -FilePath $Program -ArgumentList $Arguments -WorkingDirectory (Split-Path $Program) -WindowStyle Hidden -PassThru
    try {
        $Modules = Get-LoadedLibraries $Started $Marker 120
    } finally {
        Stop-Tree $Started
    }
    if ($Modules.Count -eq 0) {
        return @("$What did not get as far as loading $Marker.")
    }
    $Found = @()
    foreach ($Name in $Needed) {
        $Module = $Modules | Where-Object { $_.ModuleName -ieq $Name } | Select-Object -First 1
        if (-not $Module) {
            $Found += "$What did not load $Name at all."
            continue
        }
        $Ours = $Module.FileName.StartsWith($DataDir + "\", [System.StringComparison]::OrdinalIgnoreCase)
        Write-Host ("    {0,-28} {1,-16} {2}" -f $Name, $Module.FileVersionInfo.FileVersion, $Module.FileName)
        if (-not $Ours) {
            $Found += "$What took $Name from $($Module.FileName), not from the app's own copies."
        }
    }
    return $Found
}

$Engine = Join-Path $DataDir "bin\llama\llama-server.exe"
if (-not (Test-Path $Engine)) { throw "No engine in $DataDir." }
# Started without a model it serves nothing and stays up, which is all this needs.
# (In @(...): a check that finds nothing must add nothing to the list, not an empty entry.)
$Problems += @(Test-Program "The engine" $Engine @("--host", "127.0.0.1", "--port", "9979") "msvcp140.dll" `
    @("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"))

$Python = Join-Path $DataDir "runtime\speaker\Scripts\python.exe"
if (Test-Path $Python) {
    $Problems += @(Test-Program "The voice software" $Python @("-I", "-c", '"import torch, time; time.sleep(300)"') "torch_python.dll" `
        @("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140_threads.dll"))
} else {
    Write-Host "The voice software is not in $DataDir (a build that carries it inside): not checked."
}

if ($Problems.Count -gt 0) {
    $Problems | ForEach-Object { Write-Host "PROBLEM: $_" -ForegroundColor Red }
    throw "Microsoft's runtime would be missing on a computer that does not have it."
}
Write-Host "Both programs run on the app's own copies of Microsoft's runtime." -ForegroundColor Green
