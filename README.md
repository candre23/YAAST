# YAAST: Yet Another Automated Subtitling Tool

YAAST is a local subtitle generation and translation pipeline for video files. It is designed for users who want to create usable translated subtitles without sending media, transcripts, or translations to a cloud service.

The current pipeline is focused on Japanese-to-English subtitle generation, but the underlying tools can be configured for other source and target languages.

YAAST combines:

- **Faster-Whisper / CTranslate2** for local speech recognition
- **Whisper large-v3** or large-v3-turbo for transcription
- **GGUF translation models** through `llama-cpp-python`
- **Speaker recognition** for intelligent line splitting via `pyannote/speaker-diarization-community-1`
- Optional speaker/sentence processing
- Optional gap rescue for missed dialogue
- Optional MKV muxing with `mkvmerge`
- A Tkinter GUI for normal use
- A CLI pipeline for batch and scripted workflows


### Why YAAST?

YAAST exists because most open-source subtitle tools fall into one of two buckets: simple Whisper wrappers that generate a transcript/SRT, or broader video-translation/dubbing suites that are powerful but require money, cloud model API access, substantial manual effort, or all three. Many projects either have no GUI at all, or use a web UI aimed primarily at transcription, dubbing, or general video translation workflows rather than a local, batch-oriented subtitle pipeline.

YAAST is focused and as automated as currently possible. It is built around the specific problem of turning foreign-language video into usable translated subtitles locally, with a desktop GUI, and with as little human intervention as we can get away with. The goal is to get the best no-effort transcription/translation possible with the tools currently available.

The arguably important difference is the defensive pipeline. YAAST can do gap-only retranscription, rescue-window deduping, source-boundary protection, ASR confidence hints, translation alignment guarding, native text cleanup, quality passes, suspect-line retry, plausible ASR alternative generation, and optional review. I don't even know what most of that means, but I'm pretty sure it distils down to a whole lot of "looking for fuckups and unfucking them".  Those extra passes are optional because they cost time, but when enabled they can produce better subtitles than a single-pass local transcription/translation workflow, especially on difficult anime, noisy dialogue, or scenes where Whisper misses short lines.

## Main features

### Local-first subtitle pipeline

YAAST runs transcription and translation locally. Your video, audio, transcript, and translated subtitles do not need to leave your machine.

### GUI and CLI support

Most users should start with:

```bash
python yaast-gui.py
```

The GUI creates and edits `yaast.toml`, runs the pipeline, and streams progress logs into a built-in terminal pane.

The CLI entry point is:

```bash
python yaast.py <video-or-folder>
```

### Model presets by VRAM size

The GUI includes recommended translation model presets by approximate VRAM tier:

| VRAM tier | Default preset |
|---:|---|
| 6 GB | Qwen3 8B IQ4_XS |
| 8 GB | Qwen3 8B Q5_K_M |
| 12 GB | Qwen3 14B IQ4_XS |
| 16 GB | Qwen3 14B Q6_K |
| 24 GB | Qwen3 32B Q4_K_M |


Any GGUF model that will run on llamacpp is also supported. 

### Exhaustive checking and reprocessing passes

- **Gap-only retranscription rescue**: Whisper can miss short or quiet dialogue, especially around songs, music, action scenes, transitions, and long gaps. YAAST's `gaps_only` rescue mode looks for suspicious transcript gaps and retranscribes only those sections instead of reprocessing the entire episode.
- **Rescue overlap deduplication**: Gap rescue can produce competing local and fallback candidates for the same audio span. YAAST deduplicates overlapping rescue candidates and keeps the better candidate so corrected lines do not appear twice.
- **Dialogue boundary processing**: The processing stage improves subtitle segmentation by preserving likely dialogue boundaries, short reactions, speaker changes, and sentence breaks. This helps avoid combining two speakers into one subtitle cue when Whisper omits punctuation.
- **Translation alignment guard**: The alignment guard asks the local translation model to echo source text for each subtitle entry and rejects shifted batch output. This helps prevent cascading translation drift where one line's translation gets assigned to the next cue.
- **Native cleanup / source repair**: attempts to clean source-language transcript text before translation.
- **Quality pass**: a second translation pass that tries to improve awkward or overly literal lines.
- **Suspect retry**: retries lines flagged as suspicious or likely mistranslated.
- **Suspect retranscribe**: retranscribes selected suspicious source lines during translation.
- **Plausible ASR alternatives**: asks the translation model to consider likely source-text alternatives for problematic lines.
- **Review**: post-translation consistency review for names, terms, and obvious nonsense.

Most of these phases are optional, and several are disabled by default because they can add significant processing time for only a little quality improvement.  For example, on a RTX3060, running all passes on a 25min video can take 30min.  With only the recommended phases enabled, it's more like 10-12min.  But the option is there if you care more about quality than speed.  These extra passes are especially helpful on low-VRAM GPUs which are limited to smaller, less-capable models.

### MKV muxing

YAAST can call `mkvmerge` to create a new MKV with the translated subtitle track included. It can also preserve subtitle files and intermediate JSON for debugging or later review.

## Output files

Typical output may include:

- `.srt` translated subtitle file
- `.source.srt` optional source-language subtitle file
- `.yaast.json` raw transcription/intermediate data
- `.processed.yaast.json` processed/translatable entries and audit data
- `.eng.review.json` review audit data, if review is enabled
- muxed `.mkv`, if muxing is enabled

The exact set depends on cleanup and mux settings.


## Tkinter GUI

<img width="972" height="989" alt="yaast-translate" src="https://github.com/user-attachments/assets/4fb22cbf-d99d-4a25-9b7e-e4cd049a7f3b" />

<img width="976" height="990" alt="yaast-settings" src="https://github.com/user-attachments/assets/35ae98a7-d45e-465f-9e47-a841b4400df2" />


## Translation Example

https://github.com/user-attachments/assets/ea7359e9-ee6c-43de-95a5-6d7d2fa823b3


## Installation

YAAST requires Python and several multimedia / machine-learning dependencies. Basic Python packages can be installed automatically, but GPU acceleration depends on the user's operating system, NVIDIA driver, CUDA runtime, cuDNN/CTranslate2 compatibility, and `llama-cpp-python` backend.

### See **[INSTALL.md](INSTALL.md)** for detailed installation notes, troubleshooting, and platform-specific guidance.

### Quick Windows install

From PowerShell in the YAAST folder:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1
```

Launch:

```powershell
.\.venv\Scripts\python.exe .\yaast-gui.py
```

### Quick Linux install

From a terminal in the YAAST folder:

```bash
chmod +x install_linux.sh
./install_linux.sh
```

Launch:

```bash
.venv/bin/python yaast-gui.py
```

### CPU-only smoke test

CPU-only mode is useful for confirming the GUI and config generation work, but it is not recommended for real episode translation.

Windows:

```powershell
PowerShell -ExecutionPolicy Bypass -File .\install_windows.ps1 -Torch cpu -Llama cpu
```

Linux:

```bash
./install_linux.sh --torch cpu --llama cpu
```

## Requirements overview

Always required:

- Python 3.10, 3.11, or 3.12; Python 3.11 is recommended
- FFmpeg / FFprobe
- Internet access for first-run model downloads, unless models are installed manually

Recommended for practical use:

- NVIDIA GPU with enough VRAM for the selected Whisper and GGUF model settings
- CUDA-capable PyTorch install
- working faster-whisper/CTranslate2 CUDA runtime
- `llama-cpp-python` installed with a suitable backend, usually CUDA on NVIDIA systems
- MKVToolNix / `mkvmerge` if using muxing

## Basic usage

### GUI

```bash
python yaast-gui.py
```

Choose a video or folder, confirm the desired settings, and click **Run Translation**.

### CLI

Create a default config:

```bash
python yaast.py --init-config
```

Run a video:

```bash
python yaast.py path/to/video.mkv
```

Run a folder:

```bash
python yaast.py path/to/folder
```

The GUI is the easiest way to edit common settings. Detailed CLI and TOML documentation should live in a separate advanced configuration document.

## Suggested production settings

For normal use with a 14b or larger model, the recommended production profile is:

```toml
[transcription]
retranscribe = "gaps_only"

[processing]
enabled = true

[translation]
alignment_guard = true
native_cleanup = false
quality_pass = false
suspect_retry = false
suspect_retranscribe = false
suspect_alternative_generation = false

[review]
enabled = false

[mux]
enabled = true
```

This keeps the highest-value reliability features while avoiding most of the expensive optional passes.  The extra passes, while time-consuming, can help quite a bit with smaller models that struggle with complex translation tasks.

## Limitations

YAAST is an automated subtitle pipeline, not a professional translator or timing editor. Expect occasional errors.

Known limitations:

- Audio-only; on-screen signs and title cards require OCR or manual subtitles.
- Songs, overlapping speech, shouting, heavy music, and action scenes can confuse ASR.
- Very short interjections may be missed or merged.
- Local models can mistranslate idioms, names, titles, and specialized terms.
- Stronger models usually improve translation quality but require more VRAM and runtime.
- Full-retranscription is experimental and not recommended as the default path.
- Nearly all code in this project is AI generated, and therefore definitely inelegant and possibly unreliable.  It *works on my machine* but has not otherwise been tested or verified for safety.  The installer scripts have not been tested at all, so use them at your own risk.


## Project status

YAAST is ready for practical personal use and public testing. The local LLM and GPU backend ecosystem changes quickly, so install steps and model recommendations may need updates over time.

## License

This project is entirely vibeslop and therefore not copywritable.  It is released into the public domain.  
