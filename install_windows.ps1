<#
YAAST Windows installer helper.

This script safely handles the Python virtual environment and pip packages.
It can optionally install FFmpeg and MKVToolNix with winget.

It does NOT install NVIDIA drivers, CUDA Toolkit, cuDNN, Visual C++ runtime,
or Visual Studio build tools. See INSTALL.md for those manual components.

Examples:
  PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1
  PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cpu -Llama cpu
  PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cu124 -Llama cu124 -InstallSystemTools
  PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -SkipTorch -Llama vulkan
#>

param(
    [ValidateSet('cu118','cu121','cu124','cu126','cpu')]
    [string]$Torch = 'cu124',

    [ValidateSet('cu118','cu121','cu122','cu123','cu124','cu125','cu130','cu132','cpu','vulkan','hip-radeon')]
    [string]$Llama = 'cu124',

    [string]$Venv = '.venv',

    [switch]$SkipTorch,
    [switch]$SkipLlama,
    [switch]$InstallSystemTools
)

$ErrorActionPreference = 'Stop'

function Write-Step($Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Require-Command($Name, $Help) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command '$Name' was not found. $Help"
    }
}

Write-Step "Checking Python"
Require-Command py "Install Python 3.10-3.12 from python.org and enable 'Add Python to PATH'."
$pyVersion = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "Using Python $pyVersion"
$minor = [int]((& py -3 -c "import sys; print(sys.version_info.minor)").Trim())
if ($minor -lt 10 -or $minor -gt 12) {
    Write-Warning "Python 3.10-3.12 is recommended. Your version is $pyVersion."
}

if ($InstallSystemTools) {
    Write-Step "Installing FFmpeg and MKVToolNix with winget"
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
        winget install --id MoritzBunkus.MKVToolNix -e --accept-package-agreements --accept-source-agreements
    } else {
        Write-Warning "winget is not available. Install FFmpeg and MKVToolNix manually."
    }
} else {
    Write-Step "Skipping system tools"
    Write-Host "Install FFmpeg and MKVToolNix manually, place ffmpeg.exe/ffprobe.exe/mkvmerge.exe in .\utils, or rerun with -InstallSystemTools."
}

Write-Step "Creating virtual environment"
& py -3 -m venv $Venv
$python = Join-Path $Venv 'Scripts\python.exe'
$pip = Join-Path $Venv 'Scripts\pip.exe'

Write-Step "Upgrading pip tooling"
& $python -m pip install --upgrade pip setuptools wheel

if (-not $SkipTorch) {
    Write-Step "Installing PyTorch ($Torch)"
    if ($Torch -eq 'cpu') {
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    } elseif ($Torch -eq 'cu126') {
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
    } elseif ($Torch -eq 'cu124') {
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    } elseif ($Torch -eq 'cu121') {
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    } elseif ($Torch -eq 'cu118') {
        & $python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    }
} else {
    Write-Step "Skipping PyTorch install"
}

Write-Step "Installing YAAST base Python dependencies"
& $python -m pip install -r requirements-base.txt

if (-not $SkipLlama) {
    Write-Step "Installing llama-cpp-python ($Llama)"
    if ($Llama -eq 'cpu') {
        & $python -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
    } else {
        & $python -m pip install llama-cpp-python --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/$Llama"
    }
} else {
    Write-Step "Skipping llama-cpp-python install"
}

Write-Step "Sanity checks"
& $python - <<'PY'
import importlib
mods = ['numpy', 'huggingface_hub', 'tqdm', 'faster_whisper', 'pyannote.audio']
for m in mods:
    importlib.import_module(m)
    print(f'OK: {m}')
try:
    import torch
    print('OK: torch', torch.__version__, 'cuda_available=', torch.cuda.is_available())
except Exception as exc:
    print('WARN: torch import failed:', exc)
try:
    import llama_cpp
    print('OK: llama_cpp')
except Exception as exc:
    print('WARN: llama_cpp import failed:', exc)
PY

Write-Step "Done"
Write-Host "Activate with: .\$Venv\Scripts\Activate.ps1"
Write-Host "Launch GUI with: .\$Venv\Scripts\python.exe .\yaast-gui.py"
Write-Host "If CUDA is not detected, check NVIDIA driver/CUDA/cuDNN/manual notes in INSTALL.md."
