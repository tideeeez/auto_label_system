[CmdletBinding()]
param(
    [string]$BasePython = 'D:\edge_brower_download\anaconda\envs\tunnelbw\python.exe',
    [string]$WorkspaceRoot = '',
    [string]$VenvPath = '',
    [switch]$SkipProbe,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if (-not $WorkspaceRoot) { $WorkspaceRoot = Split-Path -Parent $PSScriptRoot }
$WorkspaceRoot = [System.IO.Path]::GetFullPath($WorkspaceRoot)
if (-not $VenvPath) { $VenvPath = Join-Path $WorkspaceRoot '.venv_autolabel' }
$VenvPath = [System.IO.Path]::GetFullPath($VenvPath)
$SamRepo = Join-Path $WorkspaceRoot 'Grounded-SAM-2-main\Grounded-SAM-2-main'
$VenvPython = Join-Path $VenvPath 'Scripts\python.exe'
$Requirements = Join-Path $PSScriptRoot 'requirements.txt'

foreach ($RequiredPath in @($BasePython, $Requirements, (Join-Path $SamRepo 'setup.py'))) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required file does not exist: $RequiredPath"
    }
}
if (([System.IO.Path]::GetFullPath($BasePython)) -eq $VenvPython) {
    throw 'BasePython must refer to the original interpreter, not the new virtual environment.'
}

function Invoke-Python {
    param([string]$Interpreter, [string[]]$Arguments)
    Write-Host ('> "{0}" {1}' -f $Interpreter, ($Arguments -join ' '))
    if (-not $DryRun) {
        & $Interpreter @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Python command failed with exit code $LASTEXITCODE" }
    }
}

# Do not inherit the old Qwen overlay through PYTHONPATH. This new venv supplies
# its own Transformers/bitsandbytes while sharing the unchanged CUDA wheels.
$SavedPythonPath = $env:PYTHONPATH
$SavedPythonUtf8 = $env:PYTHONUTF8
$SavedSamBuildCuda = $env:SAM2_BUILD_CUDA
try {
    Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue
    $env:PYTHONUTF8 = '1'
    $env:SAM2_BUILD_CUDA = '0'

    Invoke-Python -Interpreter $BasePython -Arguments @('-c', "import sys,importlib.metadata as m; assert sys.version_info[:2] == (3,10), sys.version; assert m.version('torch') == '2.7.1+cu128', m.version('torch'); assert m.version('torchvision') == '0.22.1+cu128', m.version('torchvision'); assert m.version('numpy') == '1.26.4', m.version('numpy'); print('Existing CUDA environment verified; it will not be modified.')")

    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        if (Test-Path -LiteralPath $VenvPath) {
            throw "Target exists but is not a usable venv: $VenvPath. Choose a different -VenvPath."
        }
        Invoke-Python -Interpreter $BasePython -Arguments @('-m', 'venv', '--system-site-packages', $VenvPath)
    } else {
        $VenvConfig = Join-Path $VenvPath 'pyvenv.cfg'
        if (-not (Test-Path -LiteralPath $VenvConfig -PathType Leaf)) {
            throw "Missing pyvenv.cfg in $VenvPath"
        }
        if ((Get-Content -LiteralPath $VenvConfig -Raw) -notmatch '(?im)^include-system-site-packages\s*=\s*true\s*$') {
            throw "Existing venv does not share base packages: $VenvPath. Choose another -VenvPath."
        }
    }

    Invoke-Python -Interpreter $VenvPython -Arguments @('-m', 'pip', 'install', 'pip==26.2.2', 'setuptools==75.8.2', 'wheel==0.48.0')
    Invoke-Python -Interpreter $VenvPython -Arguments @('-m', 'pip', 'install', '-r', $Requirements)
    Invoke-Python -Interpreter $VenvPython -Arguments @('-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', $SamRepo)

    if (-not $SkipProbe) {
        Invoke-Python -Interpreter $VenvPython -Arguments @('-X', 'utf8', (Join-Path $PSScriptRoot 'env_probe.py'), '--workspace', $WorkspaceRoot, '--require-cuda')
    }
    Write-Host ''
    if ($DryRun) { Write-Host 'Dry run complete. No packages or model files were changed.' }
    else {
        Write-Host "Ready: $VenvPython"
        Write-Host 'Existing tunnelbw and old review environments were not modified.'
        Write-Host 'Model weights are reused locally; this installer does not download weights.'
    }
} finally {
    if ($null -eq $SavedPythonPath) { Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue } else { $env:PYTHONPATH = $SavedPythonPath }
    if ($null -eq $SavedPythonUtf8) { Remove-Item Env:\PYTHONUTF8 -ErrorAction SilentlyContinue } else { $env:PYTHONUTF8 = $SavedPythonUtf8 }
    if ($null -eq $SavedSamBuildCuda) { Remove-Item Env:\SAM2_BUILD_CUDA -ErrorAction SilentlyContinue } else { $env:SAM2_BUILD_CUDA = $SavedSamBuildCuda }
}
