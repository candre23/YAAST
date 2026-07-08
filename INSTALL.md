# YAAST installation notes

YAAST is a local subtitle pipeline. The scripts in this folder can automate the Python environment, ordinary pip dependencies, and optional FFmpeg/MKVToolNix installation. They cannot safely automate every GPU/runtime component because the PyTorch, CTranslate2/faster-whisper, CUDA, cuDNN, and llama.cpp ecosystems vary by OS, driver, Python version, and GPU generation.

## What the installer can safely automate

The included installers can:

- Create a Python virtual environment.
- Upgrade pip/setuptools/wheel.
- Install normal Python dependencies from `requirements-base.txt`.
- Install PyTorch from a selected wheel channel, such as `cpu`, `cu121`, `cu124`, or `cu126`.
- Install `llama-cpp-python` from a selected prebuilt wheel channel, such as `cpu`, `cu124`, `vulkan`, or `rocm72`.
- Optionally install FFmpeg and MKVToolNix through `winget` on Windows or common Linux package managers.

The installers do **not** reliably install NVIDIA drivers, CUDA Toolkit, cuDNN, Visual C++ runtime, Visual Studio build tools, Linux NVIDIA kernel modules, or distro-specific GPU libraries. Those are user/environment-specific.

## Required components

### Always required

- Python 3.10, 3.11, or 3.12. Python 3.11 is a good default.
- FFmpeg and FFprobe.
- MKVToolNix / `mkvmerge` if you want YAAST to mux translated subtitles into MKV files.
- Internet access for first-run model downloads, unless models are placed manually.

### Python packages

The basic Python packages are listed in `requirements-base.txt`:

```text
numpy
huggingface_hub
tqdm
tomli on Python < 3.11
faster-whisper
pyannote.audio
```

The installers handle these after installing PyTorch.

### GPU / CUDA notes

YAAST can run CPU-only, but practical use expects an NVIDIA GPU. PyTorch publishes OS/package/CUDA-specific install commands through its official selector. When in doubt, use the selector for the user's OS, package manager, Python version, and CUDA target rather than copying a stale command.

`faster-whisper` uses CTranslate2. GPU execution requires CUDA runtime libraries and cuDNN/cuBLAS availability. On Windows, CTranslate2 also requires the Visual C++ runtime. If `faster-whisper` imports successfully but fails at runtime with missing CUDA/cuDNN DLLs or shared objects, this is a system runtime issue, not a YAAST code issue.

`llama-cpp-python` is the GGUF/Qwen backend. Its maintainer provides prebuilt wheels for CPU, CUDA, Metal, ROCm/HIP, and Vulkan, but the correct wheel depends on the user's Python version, CUDA version, platform, and GPU capability. The installers use those wheel indexes when requested.

## Quick start: Windows

Open PowerShell in the YAAST folder.

Default NVIDIA/CUDA 12.4-style install:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1
```

CPU-only test install:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cpu -Llama cpu
```

Install FFmpeg and MKVToolNix with winget too:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cu124 -Llama cu124 -InstallSystemTools
```

Launch:

```powershell
.\.venv\Scripts\python.exe .\yaast-gui.py
```

Manual Windows prerequisites that may still be needed:

- Current NVIDIA driver.
- CUDA Toolkit / CUDA runtime matching the selected wheel family when needed by CTranslate2/faster-whisper.
- cuDNN compatible with the installed CTranslate2/CUDA stack.
- Microsoft Visual C++ Redistributable.
- Visual Studio Build Tools only if you choose to build `llama-cpp-python` from source instead of using a prebuilt wheel.

## Quick start: Linux

Open a terminal in the YAAST folder.

Default NVIDIA/CUDA 12.4-style install:

```bash
chmod +x install_linux.sh
./install_linux.sh
```

CPU-only test install:

```bash
./install_linux.sh --torch cpu --llama cpu
```

Try to install FFmpeg, MKVToolNix, tkinter, and venv packages with your package manager:

```bash
./install_linux.sh --torch cu124 --llama cu124 --install-system-tools
```

Launch:

```bash
.venv/bin/python yaast-gui.py
```

Manual Linux prerequisites that may still be needed:

- Current NVIDIA driver and working `nvidia-smi`.
- CUDA runtime/toolkit and cuDNN compatible with CTranslate2/faster-whisper.
- Distro packages for `ffmpeg`, `mkvtoolnix`, `python3-venv`, and `python3-tk` if the installer cannot install them.
- Build tools only if building `llama-cpp-python` from source.

## Recommended install profiles

### NVIDIA GPU, normal YAAST use

Use matching CUDA-ish wheel choices for PyTorch and llama-cpp-python, usually `cu124` unless you have a reason to choose another channel:

Windows:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cu124 -Llama cu124
```

Linux:

```bash
./install_linux.sh --torch cu124 --llama cu124
```

### CPU-only smoke test

This is useful for checking that the GUI launches and config generation works. It is not recommended for real episode translation.

Windows:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cpu -Llama cpu
```

Linux:

```bash
./install_linux.sh --torch cpu --llama cpu
```

### Vulkan fallback

This may help some non-CUDA systems for the GGUF/Qwen stage, but Whisper/faster-whisper GPU acceleration is still a separate CTranslate2 issue.

Windows:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cpu -Llama vulkan
```

Linux:

```bash
./install_linux.sh --torch cpu --llama vulkan
```

## Manual `llama-cpp-python` source build fallback

Use this only when prebuilt wheels do not work.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:CMAKE_ARGS = "-DGGML_CUDA=on"
python -m pip install --force-reinstall --no-cache-dir llama-cpp-python
```

Linux/macOS shell:

```bash
source .venv/bin/activate
CMAKE_ARGS="-DGGML_CUDA=on" python -m pip install --force-reinstall --no-cache-dir llama-cpp-python
```

Building from source requires compilers, CMake, and a compatible CUDA Toolkit if using CUDA.

## First-run model downloads

YAAST downloads models on first use unless they already exist in the configured model folders.

Default Qwen model:

```toml
[models]
qwen_repo = "bartowski/Qwen_Qwen3-14B-GGUF"
qwen_filename = "Qwen_Qwen3-14B-IQ4_XS.gguf"
```

The GUI also includes VRAM-sized Qwen presets and a Custom option. Custom can accept a full Hugging Face `.gguf` file URL.

## Troubleshooting checklist

1. Run the GUI from the venv's Python, not the system Python.
2. Confirm FFmpeg is available: `ffmpeg -version` or configure `./utils/ffmpeg.exe` on Windows.
3. Confirm MKVToolNix is available if muxing: `mkvmerge --version`.
4. Confirm PyTorch sees CUDA:

   ```bash
   .venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   Windows:

   ```powershell
   .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

5. Confirm `llama-cpp-python` imports:

   ```bash
   .venv/bin/python -c "import llama_cpp; print('llama_cpp OK')"
   ```

6. If faster-whisper fails with missing CUDA/cuDNN libraries, install or repair the CUDA/cuDNN runtime for your OS.
7. If `llama-cpp-python` imports but runs slowly, it may have installed a CPU wheel. Reinstall with the correct GPU wheel index or build from source with `GGML_CUDA=on`.
