#!/usr/bin/env bash
set -euo pipefail

# YAAST Linux installer helper.
# Handles Python venv and pip packages. Can optionally install ffmpeg/mkvtoolnix/python3-tk via system package manager.
# Does NOT install NVIDIA drivers, CUDA Toolkit, cuDNN, or distro-specific GPU runtime packages.

TORCH="cu124"
LLAMA="cu124"
VENV=".venv"
SKIP_TORCH=0
SKIP_LLAMA=0
INSTALL_SYSTEM_TOOLS=0

usage() {
  cat <<'USAGE'
Usage: ./install_linux.sh [options]

Options:
  --torch cu118|cu121|cu124|cu126|cpu   PyTorch wheel channel (default: cu124)
  --llama cu118|cu121|cu122|cu123|cu124|cu125|cu130|cu132|cpu|vulkan|rocm72
                                           llama-cpp-python wheel channel (default: cu124)
  --venv PATH                              Virtualenv path (default: .venv)
  --skip-torch                            Do not install PyTorch
  --skip-llama                            Do not install llama-cpp-python
  --install-system-tools                  Try to install ffmpeg, mkvtoolnix, python3-tk, python3-venv
  -h, --help                              Show this help

Examples:
  ./install_linux.sh
  ./install_linux.sh --torch cpu --llama cpu
  ./install_linux.sh --torch cu124 --llama cu124 --install-system-tools
  ./install_linux.sh --skip-torch --llama vulkan
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --torch) TORCH="${2:?}"; shift 2 ;;
    --llama) LLAMA="${2:?}"; shift 2 ;;
    --venv) VENV="${2:?}"; shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    --skip-llama) SKIP_LLAMA=1; shift ;;
    --install-system-tools) INSTALL_SYSTEM_TOOLS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$*"; }

case "$TORCH" in cu118|cu121|cu124|cu126|cpu) ;; *) echo "Invalid --torch value: $TORCH" >&2; exit 2 ;; esac
case "$LLAMA" in cu118|cu121|cu122|cu123|cu124|cu125|cu130|cu132|cpu|vulkan|rocm72) ;; *) echo "Invalid --llama value: $LLAMA" >&2; exit 2 ;; esac

step "Checking Python"
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required." >&2
  exit 1
fi
python3 - <<'PY'
import sys
print(f"Using Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
if not (sys.version_info.major == 3 and 10 <= sys.version_info.minor <= 12):
    print("WARNING: Python 3.10-3.12 is recommended.")
PY

if [[ "$INSTALL_SYSTEM_TOOLS" -eq 1 ]]; then
  step "Installing system tools"
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y python3-venv python3-tk ffmpeg mkvtoolnix
  elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y python3-tkinter ffmpeg mkvtoolnix
  elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -S --needed python tk ffmpeg mkvtoolnix-cli
  else
    echo "No supported package manager detected. Install ffmpeg, mkvtoolnix, python3-venv, and tkinter manually."
  fi
else
  step "Skipping system tools"
  echo "Install ffmpeg and mkvtoolnix manually, make sure they are on PATH, or rerun with --install-system-tools."
fi

step "Creating virtual environment"
python3 -m venv "$VENV"
PY="$VENV/bin/python"

step "Upgrading pip tooling"
"$PY" -m pip install --upgrade pip setuptools wheel

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  step "Installing PyTorch ($TORCH)"
  if [[ "$TORCH" == "cpu" ]]; then
    "$PY" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  else
    "$PY" -m pip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$TORCH"
  fi
else
  step "Skipping PyTorch install"
fi

step "Installing YAAST base Python dependencies"
"$PY" -m pip install -r requirements-base.txt

if [[ "$SKIP_LLAMA" -eq 0 ]]; then
  step "Installing llama-cpp-python ($LLAMA)"
  if [[ "$LLAMA" == "cpu" ]]; then
    "$PY" -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  else
    "$PY" -m pip install llama-cpp-python --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/$LLAMA"
  fi
else
  step "Skipping llama-cpp-python install"
fi

step "Sanity checks"
"$PY" - <<'PY'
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

step "Done"
echo "Activate with: source $VENV/bin/activate"
echo "Launch GUI with: $VENV/bin/python yaast-gui.py"
echo "If CUDA is not detected, check NVIDIA driver/CUDA/cuDNN/manual notes in INSTALL.md."
