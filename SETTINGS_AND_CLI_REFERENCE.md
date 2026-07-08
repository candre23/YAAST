# YAAST Settings and CLI Reference
This manual documents the `yaast.toml` configuration file and the command-line arguments accepted by `yaast.py`. It is intended as the detailed reference companion to the main `README.md` and `INSTALL.md` files.
The GUI writes the same TOML settings described here. Command-line arguments are mostly convenience overrides for common settings; the TOML file remains the complete configuration surface.
## Quick start
Create a default configuration file:
```bash
python yaast.py --init-config yaast.toml
```
Run the full pipeline on one file:
```bash
python yaast.py --config yaast.toml "input.mkv"
```
Run on a folder:
```bash
python yaast.py --config yaast.toml --recursive "./videos"
```
Download or verify configured models without processing video:
```bash
python yaast.py --config yaast.toml --download-models
```
## Configuration precedence
YAAST starts with built-in defaults, optionally merges the TOML file supplied with `--config`, then applies any CLI overrides. In other words:
```text
built-in defaults < yaast.toml < command-line arguments
```
Boolean CLI arguments use Python's paired form, such as `--mux` / `--no-mux` or `--review` / `--no-review`. When a boolean CLI argument is omitted, the TOML value is used.
## Recommended profiles
### Default production profile
This is the recommended starting point for most users. It prioritizes good subtitle quality without wasting time on optional passes that often have low return.
```toml
[transcription]
retranscribe = "gaps_only"

[translation]
alignment_guard = true
native_cleanup = false
quality_pass = false
suspect_retranscribe = false
suspect_alternative_generation = false
suspect_retry = false

[review]
enabled = false
```
### Maximum-quality experimental profile
This enables the most aggressive automated checks and repair passes. It can improve difficult files and squeeze the most out of small translation models, but it is slower and can occasionally make a bad revision. Review the output before publishing.
```toml
[transcription]
retranscribe = "gaps_only"
rescue_whole_gap_fallback = true

[translation]
alignment_guard = true
native_cleanup = true
quality_pass = true
suspect_retry = true
suspect_retranscribe = true
suspect_alternative_generation = true

[review]
enabled = true
```
Avoid `retranscribe = "full"` unless you are debugging. It can help in some cases, but it also reopens the whole episode to Whisper boundary drift and is less predictable than gap-only rescue.
## Pipeline stages
| Stage | Tool | Purpose |
|---|---|---|
| Transcribe | `transcribe.py` | Extracts audio, runs faster-whisper, writes source transcript JSON/SRT, and optionally rescues long missing-dialogue gaps. |
| Process | `process.py` | Refines cue boundaries, sentence grouping, short interjections, speaker information, and subtitle-friendly segmentation. |
| Translate | `translate.py` | Starts llama-server, translates source cues with local GGUF model, and optionally runs alignment checks, cleanup, suspect retry, ASR alternative generation, and quality passes. |
| Review | `review.py` | Optional consistency pass for names, honorifics, recurring terms, and conservative patching. |
| Mux | `mkvmerge` | Optionally embeds the translated SRT into a new MKV output. |

Use `--stage` when you want to run only one stage. Intermediate files must already exist for later stages.
## Model presets and custom models
The GUI exposes model presets by approximate VRAM size. Internally these are just TOML values under `[models]`, especially `qwen_repo`, `qwen_revision`, `qwen_filename`, and `qwen_subdir`.
| Approx. VRAM | Preset | Notes |
|---|---|---|
| 6 GB | Qwen3 8B IQ4_XS | Smallest recommended translation preset. |
| 8 GB | Qwen3 8B Q5_K_M | Better quant of the 8B model. |
| 12 GB | Qwen3 14B IQ4_XS | Default balance of quality and speed. |
| 16 GB | Qwen3 14B Q6_K | Higher-quality quant of the 14B model. |
| 24 GB | Qwen3 32B Q4_K_M | Larger dense model for high-VRAM cards. |

Custom translation models can be entered as a Hugging Face repo plus GGUF filename, or as a full Hugging Face `.gguf` file URL in the GUI. A model does not have to be Qwen, but it must behave well with the JSON-style translation prompts used by YAAST.
## Command-line arguments
### General syntax
```bash
python yaast.py [inputs ...] [options]
```
`inputs` may be one or more video files or directories. Directory behavior is controlled by `general.recursive` / `--recursive`.
### CLI reference
| Argument | Destination | Choices | Default | Description |
|---|---|---|---|---|
| `-h, --help` | `help` |  |  | show this help message and exit |
| `inputs` | `inputs` |  | `config/default` | Video files or directories to process. |
| `--config` | `config` |  | "" | Path to a TOML configuration file. |
| `--init-config` | `init_config` |  | `config/default` | Write a commented configuration template and exit. |
| `--overwrite-config` | `overwrite_config` |  | `False` | Allow --init-config to replace an existing file. |
| `--version` | `version` |  |  | show program's version number and exit |
| `--download-models` | `download_models` |  | `False` | Download/verify both configured models and exit unless inputs are supplied. |
| `--force-download` | `force_download` |  | `False` | Re-check and re-download model files. |
| `--stage` | `stage` | all, transcribe, process, translate, review, mux | `all` | Run only one processing stage or the complete pipeline. |
| `-v, --verbose` | `verbose` |  | `0` |  |
| `--output-dir` | `output_dir` |  | `config/default` |  |
| `--work-dir` | `work_dir` |  | `config/default` |  |
| `--recursive, --no-recursive` | `recursive` |  | `config/default` | Search directories recursively. |
| `--overwrite, --no-overwrite` | `overwrite` |  | `config/default` | Replace existing outputs. |
| `--resume, --no-resume` | `resume` |  | `config/default` | Resume completed stages. |
| `--continue-on-error, --no-continue-on-error` | `continue_on_error` |  | `config/default` | Continue processing later files after a failure. |
| `--stage-order` | `stage_order` | by_file, by_stage | `config/default` |  |
| `--log-level` | `log_level` | DEBUG, INFO, WARNING, ERROR | `config/default` |  |
| `--model-dir` | `model_dir` |  | `config/default` |  |
| `--auto-download, --no-auto-download` | `auto_download` |  | `config/default` | Download missing models automatically. |
| `--whisper-repo` | `whisper_repo` |  | `config/default` |  |
| `--qwen-repo` | `qwen_repo` |  | `config/default` |  |
| `--qwen-filename` | `qwen_filename` |  | `config/default` |  |
| `--source-language` | `source_language` |  | `config/default` |  |
| `--audio-track` | `audio_track` |  | `config/default` |  |
| `--compute-type` | `compute_type` |  | `config/default` |  |
| `--beam-size` | `beam_size` |  | `config/default` |  |
| `--processing, --no-processing` | `processing` |  | `config/default` | Run sentence-aware transcript processing before translation. |
| `--diarization, --no-diarization` | `diarization` |  | `config/default` | Run speaker diarization during transcript processing. |
| `--diarization-model` | `diarization_model` |  | `config/default` |  |
| `--diarization-device` | `diarization_device` |  | `config/default` |  |
| `--min-speakers` | `min_speakers` |  | `config/default` |  |
| `--max-speakers` | `max_speakers` |  | `config/default` |  |
| `--target-language` | `target_language` |  | `config/default` |  |
| `--target-language-code` | `target_language_code` |  | `config/default` |  |
| `--translation-batch-size` | `translation_batch_size` |  | `config/default` |  |
| `--context-before` | `context_before` |  | `config/default` |  |
| `--context-after` | `context_after` |  | `config/default` |  |
| `--parallel-batches` | `parallel_batches` |  | `config/default` |  |
| `--server-path` | `server_path` |  | `config/default` |  |
| `--context-size` | `context_size` |  | `config/default` |  |
| `--n-batch` | `n_batch` |  | `config/default` |  |
| `--n-ubatch` | `n_ubatch` |  | `config/default` |  |
| `--flash-attention, --no-flash-attention` | `flash_attention` |  | `config/default` | Enable llama.cpp Flash Attention. |
| `--glossary-file` | `glossary_file` |  | `config/default` |  |
| `--review, --no-review` | `review` |  | `config/default` | Run conservative post-translation consistency review. |
| `--review-parallel-batches` | `review_parallel_batches` |  | `config/default` |  |
| `--max-chars-per-line` | `max_chars_per_line` |  | `config/default` |  |
| `--max-cps` | `max_cps` |  | `config/default` |  |
| `--mux, --no-mux` | `mux` |  | `config/default` | Create an MKV with the translated SRT. |
| `--mkvmerge-path` | `mkvmerge_path` |  | `config/default` |  |
| `--track-name` | `track_name` |  | `config/default` |  |
| `--subtitle-language` | `subtitle_language` |  | `config/default` |  |
| `--default-track, --no-default-track` | `default_track` |  | `config/default` | Mark the new subtitle track as default. |
| `--forced-track, --no-forced-track` | `forced_track` |  | `config/default` | Mark the new subtitle track as forced. |
| `--keep-json, --no-keep-json` | `keep_json` |  | `config/default` | Keep transcript JSON. |
| `--keep-srt, --no-keep-srt` | `keep_srt` |  | `config/default` | Keep translated SRT after muxing. |
| `--keep-work-dir, --no-keep-work-dir` | `keep_work_dir` |  | `config/default` | Keep temporary job directories. |

### CLI-to-TOML mapping
These CLI options override specific TOML settings:

| CLI option | TOML setting |
|---|---|
| `--audio-track` | `transcription.audio_track` |
| `--auto-download / --no-auto-download` | `models.auto_download` |
| `--beam-size` | `transcription.beam_size` |
| `--compute-type` | `transcription.compute_type` |
| `--context-after` | `translation.context_after` |
| `--context-before` | `translation.context_before` |
| `--context-size` | `translation.context_size` |
| `--continue-on-error / --no-continue-on-error` | `general.continue_on_error` |
| `--default-track / --no-default-track` | `mux.default_track` |
| `--diarization / --no-diarization` | `processing.diarization_enabled` |
| `--diarization-device` | `processing.diarization_device` |
| `--diarization-model` | `processing.diarization_model` |
| `--flash-attention / --no-flash-attention` | `translation.flash_attention` |
| `--forced-track / --no-forced-track` | `mux.forced_track` |
| `--glossary-file` | `translation.glossary_file` |
| `--keep-json / --no-keep-json` | `cleanup.keep_json` |
| `--keep-srt / --no-keep-srt` | `cleanup.keep_srt` |
| `--keep-work-dir / --no-keep-work-dir` | `cleanup.keep_work_dir` |
| `--log-level` | `general.log_level` |
| `--max-chars-per-line` | `subtitles.max_chars_per_line` |
| `--max-cps` | `subtitles.max_chars_per_second` |
| `--max-speakers` | `processing.max_speakers` |
| `--min-speakers` | `processing.min_speakers` |
| `--mkvmerge-path` | `mux.mkvmerge_path` |
| `--model-dir` | `models.root_dir` |
| `--mux / --no-mux` | `mux.enabled` |
| `--n-batch` | `translation.n_batch` |
| `--n-ubatch` | `translation.n_ubatch` |
| `--output-dir` | `general.output_dir` |
| `--overwrite / --no-overwrite` | `general.overwrite` |
| `--parallel-batches` | `translation.parallel_batches` |
| `--processing / --no-processing` | `processing.enabled` |
| `--qwen-filename` | `models.qwen_filename` |
| `--qwen-repo` | `models.qwen_repo` |
| `--recursive / --no-recursive` | `general.recursive` |
| `--resume / --no-resume` | `general.resume` |
| `--review / --no-review` | `review.enabled` |
| `--review-parallel-batches` | `review.parallel_batches` |
| `--server-path` | `translation.server_path` |
| `--source-language` | `transcription.source_language` |
| `--stage-order` | `general.stage_order` |
| `--subtitle-language` | `mux.language` |
| `--target-language` | `translation.target_language` |
| `--target-language-code` | `translation.target_language_code` |
| `--track-name` | `mux.track_name` |
| `--translation-batch-size` | `translation.batch_size` |
| `--whisper-repo` | `models.whisper_repo` |
| `--work-dir` | `general.work_dir` |

Options such as `--config`, `--init-config`, `--overwrite-config`, `--version`, `--download-models`, `--force-download`, `--stage`, and `--verbose` control the run itself rather than mapping directly to a TOML setting.
## TOML settings
The tables below list every setting in the default YAAST configuration. Defaults are shown as the current built-in defaults.
### [general]
Batch behavior, output locations, logging, file discovery, and memory cleanup.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `output_dir` | string | `./out` | Where finished subtitles and muxed MKV files are written. Relative paths are resolved from the YAAST folder. |
| `work_dir` | string | `./temp` | Temporary working directory for extracted audio and intermediate stage files. |
| `recursive` | bool | `false` | When processing a folder, include videos in subfolders too. |
| `overwrite` | bool | `false` | Replace existing generated files instead of resuming or skipping them. |
| `resume` | bool | `true` | Reuse completed stage outputs where possible instead of rerunning every stage. |
| `continue_on_error` | bool | `true` | In folder/batch mode, continue to later files if one file fails. |
| `natural_sort` | bool | `true` | Sort filenames in human/natural order, so episode 2 comes before episode 10. |
| `skip_samples` | bool | `true` | Skip files whose names look like sample or trailer clips. |
| `output_suffix` | string | `.yaast` | Suffix added to muxed output filenames. |
| `source_srt_suffix` | string | `.source` | Suffix for optional source-language SRT output. |
| `translated_srt_suffix` | string | "" | Suffix for translated SRT output; leave blank for the default naming. |
| `write_source_srt` | bool | `false` | Write a source-language SRT alongside the translated output. |
| `log_level` | string | `INFO` | Controls how much detail is printed to the terminal and optional log file. |
| `log_file` | string | "" | Optional log file path. Leave blank to log only to the terminal. |
| `stage_order` | string | `by_file` | by_file completes one video at a time; by_stage runs each phase across the whole batch. |
| `sample_name_patterns` | list | `["(^|[._ -])sample([._ -]|$)", "(^|[._ -])trailer([._ -]|$)"]` | Regular expressions used to identify files that should be skipped as samples. |
| `video_extensions` | list | `[".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".wmv", ".mpg", ".mpeg", ".ts", ".m2ts", ".mts"]` | File extensions treated as videos when scanning folders. |
| `release_gpu_memory_between_stages` | bool | `true` | Release model/GPU memory between major pipeline stages. Slower, but helps avoid VRAM exhaustion. |
| `torch_cuda_empty_cache` | bool | `true` | Call torch CUDA cache cleanup between stages when available. |
| `trim_process_working_set` | bool | `true` | Ask the OS to trim this process's working set after memory-heavy stages. |

### [models]
Where models live, how they are downloaded, and which Whisper / GGUF translation models are used.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `root_dir` | string | `./models` | Folder where downloaded Whisper, Qwen, and diarization models are stored. |
| `auto_download` | bool | `true` | Automatically download missing configured models. |
| `huggingface_token` | string | "" | Optional Hugging Face token for private or gated repositories. |
| `whisper_repo` | string | `Systran/faster-whisper-large-v3` | Hugging Face repository for the faster-whisper transcription model. |
| `whisper_revision` | string | `main` | Model revision/branch to download. main is usually correct. |
| `whisper_subdir` | string | `whisper-large-v3` | Local subfolder name for the Whisper model. |
| `qwen_repo` | string | `bartowski/Qwen_Qwen3-14B-GGUF` | Hugging Face repository for the Qwen GGUF translation model. |
| `qwen_revision` | string | `main` | Qwen model revision/branch to download. main is usually correct. |
| `qwen_filename` | string | `Qwen_Qwen3-14B-IQ4_XS.gguf` | Specific GGUF file to download/use, including quantization. |
| `qwen_subdir` | string | `qwen3-14b-iq4-xs` | Local subfolder name for the Qwen model. |
| `download_progress_interval_seconds` | int | `10` | How often large model downloads log progress to the terminal, in seconds. |

### [transcription]
Whisper/faster-whisper settings, audio extraction, and retranscription / gap-rescue behavior.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `source_language` | string | `auto` | Source audio language. Auto-detection is usually best with large non-turbo Whisper models. |
| `audio_track` | string | `auto` | Audio track to use. auto selects the default/main audio track. |
| `device` | string | `cuda` | Device used by Whisper transcription, usually cuda for NVIDIA GPU or cpu. |
| `device_index` | int | `0` | GPU index for systems with multiple CUDA devices. |
| `compute_type` | string | `float16` | Whisper compute precision. float16 is usually best for NVIDIA GPUs. |
| `beam_size` | int | `5` | Higher values can improve transcription quality at the cost of speed. |
| `best_of` | int | `5` | Number of candidates considered by Whisper when decoding. |
| `temperature` | float | `0.0` | Whisper decoding randomness. Zero is deterministic and recommended. |
| `vad_filter` | bool | `false` | Voice activity filtering. Disabled by default because it can drop quiet dialogue. |
| `vad_min_silence_ms` | int | `500` | Minimum silence for VAD segmentation when VAD is enabled. |
| `word_timestamps` | bool | `true` | Required for sentence-aware processing and subtitle timing. |
| `condition_on_previous_text` | bool | `false` | Disabled by default because it can worsen omissions/repetitions in mixed media. |
| `initial_prompt` | string | "" | Optional hint text for Whisper, useful for names or specialized vocabulary. |
| `ffmpeg_path` | string | `./utils/ffmpeg.exe` | Path to ffmpeg executable used for audio extraction. |
| `ffprobe_path` | string | `./utils/ffprobe.exe` | Path to ffprobe executable used to inspect input media. |
| `audio_sample_rate` | int | `16000` | Audio sample rate extracted for transcription and diarization. |
| `audio_channels` | int | `1` | Number of audio channels extracted. Mono is recommended. |
| `retranscribe` | string | `gaps_only` | Choose extra transcription recovery. Recommended: gaps_only. none disables it. full is experimental/debug only and can make timing worse. |
| `rescue_gap_min_seconds` | float | `6.0` | Minimum transcript gap length, in seconds, considered for gap-only retranscription. |
| `rescue_gap_max_seconds` | float | `30.0` | Maximum transcript gap length, in seconds, considered for gap-only retranscription. |
| `rescue_context_seconds` | float | `10.0` | Extra context added before and after each gap before retranscribing, then clipped back to the original gap. |
| `rescue_min_chars` | int | `2` | Minimum recovered text length needed before a rescue segment is accepted. |
| `rescue_max_no_speech_prob` | float | `0.7` | Maximum Whisper no-speech probability accepted for rescued dialogue. Lower is stricter. |
| `rescue_min_avg_logprob` | float | `-1.25` | Minimum average log probability accepted for rescued dialogue. More negative is more permissive. |
| `rescue_vad_filter` | bool | `false` | Use VAD during retranscription rescue passes. Usually leave disabled to avoid dropping quiet dialogue. |
| `rescue_temperature` | string | `0.0` | Whisper temperature for retranscription rescue passes. Zero is deterministic. |
| `rescue_beam_size` | int | `5` | Beam size used during retranscription rescue passes. |
| `rescue_best_of` | int | `5` | Best-of candidate count used during retranscription rescue passes. |
| `retranscribe_window_seconds` | float | `30.0` | Fixed Whisper-size window used by full shifted retranscription. Whisper's native audio window is 30 seconds. |
| `retranscribe_shift_seconds` | float | `15.0` | Offset for the full retranscription pass. Use half the window, normally 15 seconds, to split primary windows. |
| `rescue_max_context_seconds` | float | `2.0` | Maximum extra context around gap-only rescue windows. Lower values reduce contamination from neighboring audio. |
| `rescue_allow_wide_context` | bool | `false` | Allow legacy wide-context gap rescue. Usually leave off because it can contaminate rescued text. |
| `rescue_window_seconds` | float | `12.0` | Local window size used to rescue long transcript gaps. |
| `rescue_window_overlap_seconds` | float | `3.0` | Overlap between adjacent local rescue windows. |
| `rescue_whole_gap_fallback` | bool | `true` | Also try a whole-gap fallback candidate, then dedupe overlaps. Useful for recovering missing lines. |
| `rescue_fallback_context_seconds` | float | `10.0` | Context added around the whole-gap fallback candidate before clipping back to the gap. |
| `rescue_fallback_max_window_seconds` | float | `45.0` | Maximum size allowed for a whole-gap fallback window. |

### [processing]
Sentence boundary cleanup, subtitle cue shaping before translation, and optional speaker diarization.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `enabled` | bool | `true` | Regroup raw Whisper words into sentence-aware translation units. |
| `diarization_enabled` | bool | `true` | Identify speaker turns and prevent different speakers from being merged. |
| `diarization_model` | string | `DroolingPanda/speaker-diarization-community-1` | pyannote-compatible diarization model repository or local folder. |
| `diarization_device` | string | `cuda` | Device for diarization. cuda is much faster when CUDA PyTorch is installed. |
| `sentence_pause` | float | `0.65` | Pause length that suggests a sentence boundary when punctuation agrees. |
| `hard_pause` | float | `1.2` | Longer pause that can force a break unless sentence continuity is obvious. |
| `merge_gap` | float | `0.35` | Small gap threshold used when merging compatible subtitle units. |
| `max_chars_total` | int | `84` | Maximum source text length targeted for one translation unit. |
| `max_duration` | float | `7.0` | Maximum target duration for one processed source segment. |
| `min_duration` | float | `0.8` | Minimum processed segment duration. |
| `min_gap` | float | `0.08` | Minimum gap preserved between adjacent cues. |
| `preserve_complete_sentences` | bool | `true` | Prefer keeping whole grammatical sentences together for translation. |
| `min_speakers` | NoneType | `null` | Optional minimum speaker count if known; leave blank for auto. |
| `max_speakers` | NoneType | `null` | Optional maximum speaker count if known; leave blank for auto. |
| `diarization_model_dir` | string | "" | Optional explicit local folder for the diarization model cache. |
| `orphan_confidence_threshold` | float | `0.2` | Low-confidence isolated words below this threshold may be repaired as orphans. |
| `orphan_gap_threshold` | float | `3.0` | Large timing gap used to identify misplaced orphan words. |
| `raw_boundary_split_gap` | float | `0.5` | Split at raw Whisper segment boundaries when the gap is at least this many seconds, preventing unrelated utterances from being glued together. |
| `raw_boundary_min_chars` | int | `4` | Minimum characters on both sides before a raw-boundary split is enforced. |
| `reaction_phrase_split` | bool | `true` | Split short reaction phrases away from nearby dialogue when doing so improves subtitle boundaries. |
| `reaction_phrase_min_prefix_chars` | int | `6` | Minimum number of characters before a reaction phrase is considered for splitting. |
| `reaction_phrase_min_gap` | float | `0.08` | Minimum pause around a reaction phrase before it is split into its own cue. |

### [translation]
Local llama.cpp translation, batching, context, alignment protection, glossary use, and optional quality-repair passes.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `target_language` | string | `English` | Language Qwen should translate into. |
| `target_language_code` | string | `eng` | Subtitle language code used by muxing tools, such as eng or spa. |
| `source_language_name` | string | "" | Optional human-readable source language override for Qwen prompts. |
| `context_before` | int | `8` | How many prior subtitle entries are provided as translation context. |
| `context_after` | int | `4` | How many following subtitle entries are provided as translation context. |
| `batch_size` | int | `24` | Number of subtitle entries translated per model request. |
| `max_retries` | int | `3` | Number of retries for failed or invalid translation responses. |
| `temperature` | float | `0.15` | Qwen translation randomness. Low values preserve consistency. |
| `top_p` | float | `0.9` | Sampling nucleus value for Qwen. Lower values are more conservative. |
| `top_k` | int | `40` | Limits token choices during Qwen generation. |
| `repeat_penalty` | float | `1.05` | Penalty used to discourage repeated output. |
| `max_tokens` | int | `4096` | Maximum tokens Qwen may generate for one translation request. |
| `context_size` | int | `8192` | llama.cpp context window size. Larger values use more VRAM. |
| `parallel_batches` | int | `2` | Number of concurrent translation requests sent to llama-server. |
| `server_path` | string | `./utils/llama-server.exe` | Path to llama-server executable. |
| `n_batch` | int | `1024` | llama.cpp prompt processing batch size. |
| `n_ubatch` | int | `512` | llama.cpp physical micro-batch size. |
| `flash_attention` | bool | `true` | Enable Flash Attention in llama.cpp when supported. |
| `gpu_layers` | int | `-1` | Number of model layers offloaded to GPU. -1 means all possible layers. |
| `threads` | int | `0` | CPU threads for llama.cpp. Zero lets llama.cpp decide. |
| `batch_threads` | int | `0` | CPU threads for batch processing. Zero lets llama.cpp decide. |
| `seed` | int | `-1` | Random seed for Qwen generation. -1 lets llama.cpp choose. |
| `disable_thinking` | bool | `true` | Ask Qwen3 not to emit hidden thinking-style output. |
| `preserve_honorifics` | bool | `true` | Preserve honorifics such as -san, -chan, and -sama when they matter. |
| `preserve_names` | bool | `true` | Keep proper names rather than translating or paraphrasing them. |
| `translation_notes` | string | "" | Optional instruction text appended to the translation prompt. |
| `glossary_file` | string | "" | Optional user glossary file for names and terms. |
| `request_timeout` | float | `900.0` | Maximum seconds to wait for one llama-server request. |
| `untranslated_placeholder` | string | `[untranslated]` | Text inserted when a line cannot be translated after retries. |
| `skip_pathological_source` | bool | `true` | Skip source chunks that look like hallucinated/repeated garbage. |
| `native_cleanup` | bool | `false` | Run a source-language cleanup pass before translation to repair likely ASR errors while keeping the original language. |
| `native_cleanup_mode` | string | `targeted_asr` | Source cleanup behavior. targeted_asr asks Qwen to repair only likely ASR/transcription mistakes and preserve the source language. |
| `native_cleanup_min_confidence` | float | `0.75` | Minimum confidence required before accepting a model-proposed source repair. Higher is safer; lower may repair more but risks bad changes. |
| `native_cleanup_corrections_file` | string | "" | Optional source-side correction file. Leave blank for fully automatic behavior. |
| `native_cleanup_batch_size` | int | `24` | Number of subtitle entries cleaned per native-cleanup model request. |
| `native_cleanup_context_before` | int | `8` | Prior entries included as context during native cleanup. |
| `native_cleanup_context_after` | int | `4` | Following entries included as context during native cleanup. |
| `native_cleanup_max_retries` | int | `2` | Number of retries for malformed or failed native-cleanup responses. |
| `native_cleanup_temperature` | float | `0.0` | Qwen randomness during native cleanup. Zero is deterministic and recommended. |
| `native_cleanup_top_p` | float | `0.9` | Sampling nucleus value for native cleanup. |
| `native_cleanup_top_k` | int | `40` | Top-k sampling limit for native cleanup. |
| `native_cleanup_repeat_penalty` | float | `1.05` | Penalty used to discourage repeated output during native cleanup. |
| `native_cleanup_max_tokens` | int | `0` | Maximum tokens for one native-cleanup request. Zero lets translate.py choose automatically. |
| `native_cleanup_fail_open` | bool | `true` | If native cleanup fails, keep raw source text instead of failing the job. |
| `native_cleanup_notes` | string | "" | Optional instruction text appended to the native cleanup prompt. |
| `quality_pass` | bool | `false` | Run a second Qwen pass to improve awkward, overly literal, or contextually weak translations while preserving cue IDs and timing. |
| `quality_batch_size` | int | `24` | Number of subtitle entries improved per quality-pass model request. |
| `quality_context_before` | int | `8` | Prior entries included as context during the quality pass. |
| `quality_context_after` | int | `4` | Following entries included as context during the quality pass. |
| `quality_max_retries` | int | `2` | Number of retries for malformed or failed quality-pass responses. |
| `quality_temperature` | float | `0.0` | Qwen randomness during the quality pass. Zero is deterministic and recommended. |
| `quality_top_p` | float | `0.9` | Sampling nucleus value for the quality pass. |
| `quality_top_k` | int | `40` | Top-k sampling limit for the quality pass. |
| `quality_repeat_penalty` | float | `1.05` | Penalty used to discourage repeated output during the quality pass. |
| `quality_max_tokens` | int | `0` | Maximum tokens for one quality-pass request. Zero lets translate.py choose automatically. |
| `quality_fail_open` | bool | `true` | If the quality pass fails, keep first-pass translations instead of failing the job. |
| `alignment_guard` | bool | `true` | Require Qwen to echo source text so shifted batch translations can be rejected and retried. |
| `alignment_guard_batch_size` | int | `12` | Smaller guarded first-pass translation batches reduce cascading alignment drift. |
| `asr_confidence_hints` | bool | `true` | Pass low-confidence Whisper word hints to Qwen so it can be careful around uncertain source text. |
| `asr_low_confidence_threshold` | float | `0.62` | Word probability below this is shown as low-confidence context. |
| `asr_very_low_confidence_threshold` | float | `0.35` | Word probability below this is treated as very low confidence. |
| `asr_hint_max_words` | int | `8` | Maximum low-confidence words shown per subtitle entry. |
| `suspect_retry` | bool | `false` | Optional second translation pass for suspicious lines. Disabled by default because it adds time and has limited value with Qwen3 14B. |
| `suspect_retry_max_lines` | int | `20` | Maximum number of suspicious lines retried in the second translation pass. |
| `suspect_retry_force_priority` | int | `10` | Priority threshold that forces a suspect line into retry consideration. |
| `suspect_retry_batch_size` | int | `6` | Number of suspect lines per retry request. |
| `suspect_retry_context_before` | int | `8` | Prior entries included during suspect retry. |
| `suspect_retry_context_after` | int | `6` | Following entries included during suspect retry. |
| `suspect_retry_max_retries` | int | `2` | Maximum number of model retries for malformed or failed suspect-line retry responses. |
| `suspect_retry_temperature` | float | `0.0` | Sampling temperature for the suspect-line retry pass. |
| `suspect_retry_top_p` | float | `0.9` | Top-p nucleus sampling value for suspect-line retry. |
| `suspect_retry_top_k` | int | `40` | Top-k sampling limit for suspect-line retry. |
| `suspect_retry_repeat_penalty` | float | `1.05` | Repeat penalty used during suspect-line retry. |
| `suspect_retry_max_tokens` | int | `0` | Maximum output tokens for one suspect-line retry request. Zero lets translate.py choose automatically. |
| `suspect_retry_fail_open` | bool | `true` | If suspect-line retry fails, keep the original first-pass translation instead of failing the whole job. |
| `suspect_retry_single_line_fallback` | bool | `true` | Retry high-priority failed suspect lines one at a time. |
| `suspect_retry_audit_raw_responses` | bool | `true` | Save raw model responses for suspect retry debugging. |
| `suspect_retranscribe` | bool | `false` | Optional targeted Whisper re-decode of suspicious translated lines. Disabled by default; use for debugging ASR problems. |
| `suspect_retranscribe_model_path` | string | "" | Optional Whisper model path for targeted suspect retranscription. Blank reuses the configured Whisper model. |
| `suspect_retranscribe_ffmpeg_path` | string | "" | Optional ffmpeg path for targeted suspect retranscription. Blank reuses transcription.ffmpeg_path. |
| `suspect_retranscribe_sample_rate` | int | `16000` | Audio sample rate used for targeted suspect-line retranscription. |
| `suspect_retranscribe_audio_channels` | int | `1` | Audio channel count used for targeted suspect-line retranscription. |
| `suspect_retranscribe_device` | string | "" | Device used for targeted suspect-line retranscription. |
| `suspect_retranscribe_compute_type` | string | "" | Compute type used for targeted suspect-line retranscription. |
| `suspect_retranscribe_device_index` | int | `0` | GPU device index used for targeted suspect-line retranscription. |
| `suspect_retranscribe_language` | string | "" | Language code used for targeted suspect-line retranscription. Usually leave blank or auto unless you know the source language. |
| `suspect_retranscribe_cpu_threads` | int | `0` | CPU thread count for targeted suspect-line retranscription when CPU execution is used. |
| `suspect_retranscribe_beam_sizes` | string | `5,8` | Comma-separated beam sizes to try for targeted suspect retranscription. |
| `suspect_retranscribe_temperatures` | string | `0.0,0.2` | Comma-separated Whisper temperatures to try for targeted suspect retranscription. |
| `suspect_retranscribe_vad_filter` | string | `false` | Whether targeted suspect retranscription uses VAD. Usually false. |
| `suspect_retranscribe_context_prompt` | bool | `true` | Use neighboring dialogue as a hint for targeted suspect retranscription. |
| `suspect_retranscribe_max_variants` | int | `6` | Maximum alternate ASR variants kept per suspect line. |
| `suspect_retranscribe_best_of` | int | `5` | Number of candidates Whisper considers during targeted suspect-line retranscription. |
| `suspect_retranscribe_min_priority` | int | `10` | Minimum priority needed for a line to be targeted for suspect retranscription. |
| `suspect_retranscribe_max_lines` | int | `8` | Maximum lines targeted for suspect retranscription. |
| `suspect_retranscribe_padding_seconds` | float | `0.75` | Audio padding around a suspect line for targeted retranscription. |
| `suspect_retranscribe_max_window_seconds` | float | `8.0` | Maximum audio window for targeted suspect retranscription. |
| `suspect_alternative_generation` | bool | `false` | Optional Qwen pass that proposes plausible source-language ASR alternatives. Disabled by default. |
| `suspect_alternative_min_priority` | int | `10` | Minimum priority needed before generating plausible ASR alternatives. |
| `suspect_alternative_max_lines` | int | `8` | Maximum lines considered for plausible ASR alternatives. |
| `suspect_alternative_batch_size` | int | `4` | Number of suspect lines per plausible-ASR-alternative request. |
| `suspect_alternative_context_before` | int | `8` | Prior entries included while generating plausible ASR alternatives. |
| `suspect_alternative_context_after` | int | `8` | Following entries included while generating plausible ASR alternatives. |
| `suspect_alternative_per_line` | int | `4` | Maximum ASR alternatives requested per suspect line. |
| `suspect_alternative_temperature` | float | `0.2` | Sampling temperature for plausible ASR alternative generation. |
| `suspect_alternative_top_p` | float | `0.9` | Top-p nucleus sampling value for ASR alternative generation. |
| `suspect_alternative_top_k` | int | `40` | Top-k sampling limit for ASR alternative generation. |
| `suspect_alternative_repeat_penalty` | float | `1.05` | Repeat penalty for ASR alternative generation. |
| `suspect_alternative_max_tokens` | int | `0` | Maximum output tokens for one ASR alternative-generation request. Zero lets translate.py choose automatically. |
| `suspect_alternative_max_retries` | int | `2` | Maximum retries for malformed or failed ASR alternative-generation responses. |
| `suspect_alternative_audit_raw_responses` | bool | `true` | Save raw model responses for ASR alternative-generation debugging. |
| `suspect_alternative_notes` | string | "" | Optional instruction text appended to plausible ASR alternative generation. |

### [review]
Optional post-translation consistency review and glossary normalization.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `enabled` | bool | `false` | Run a conservative post-translation consistency review. |
| `parallel_batches` | int | `2` | Number of concurrent review requests sent to llama-server. |
| `batch_size` | int | `40` | Number of subtitle entries reviewed per model request. |
| `glossary_batch_size` | int | `120` | Number of entries scanned at once to infer recurring names and terms. |
| `glossary_overlap` | int | `20` | Overlapping entries between glossary chunks to avoid boundary misses. |
| `context_before` | int | `12` | Prior entries included when reviewing a batch. |
| `context_after` | int | `12` | Following entries included when reviewing a batch. |
| `glossary_min_confidence` | float | `0.88` | Minimum confidence for a model-discovered glossary term to be retained. |
| `glossary_apply_min_confidence` | float | `0.9` | Minimum confidence before deterministic glossary normalization is applied. |
| `glossary_min_variant_chars` | int | `4` | Shortest target-language variant length allowed for automatic replacement. |
| `patch_min_confidence` | float | `0.9` | Minimum confidence for accepting model-proposed corrections. |
| `preserve_honorifics` | bool | `true` | Avoid stripping -san, -chan, -sama, and similar social markers. |
| `preserve_titles` | bool | `true` | Avoid stripping titles such as Mr., Dr., Professor, Captain, or Princess. |
| `glossary_max_tokens` | int | `768` | Maximum output tokens for glossary discovery responses. |
| `glossary_retries` | int | `2` | Retries for malformed glossary JSON. |
| `review_max_tokens` | int | `1536` | Maximum output tokens for review patch responses. |
| `review_retries` | int | `2` | Retries for malformed review patch JSON. |

### [subtitles]
Final SRT formatting, reading-speed limits, cue timing rules, and hallucination filters.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `max_lines` | int | `2` | Maximum subtitle lines per cue. |
| `max_chars_per_line` | int | `42` | Maximum characters allowed on one subtitle line. |
| `max_chars_total` | int | `84` | Maximum total characters in one subtitle cue. |
| `preferred_chars_per_second` | float | `17.0` | Preferred reading speed target for subtitles. |
| `max_chars_per_second` | float | `20.0` | Maximum reading speed before formatter considers splitting or warning. |
| `min_duration` | float | `1.0` | Minimum cue duration in seconds. |
| `max_duration` | float | `7.0` | Maximum cue duration in seconds. |
| `min_gap` | float | `0.08` | Minimum gap between adjacent cues. |
| `sentence_pause` | float | `0.65` | Pause threshold used by subtitle formatting. |
| `hard_pause` | float | `1.2` | Hard pause threshold used by subtitle formatting. |
| `balance_lines` | bool | `true` | Try to split two-line subtitles into visually balanced lines. |
| `allow_post_translation_resegment` | bool | `true` | Allow English subtitle formatting to split long translated cues. |
| `encoding` | string | `utf-8-sig` | Text encoding used when writing SRT files. |
| `filter_hallucinations` | bool | `true` | Enable defensive filtering of obvious Whisper hallucination segments. |
| `hallucination_consecutive_repeat_count` | int | `3` | Repeat count threshold for hallucination detection. |
| `hallucination_min_repetition_length` | int | `12` | Minimum repeated string length considered suspicious. |
| `hallucination_max_unique_ratio` | float | `0.25` | Low uniqueness ratio can indicate repeated hallucinated text. |
| `hallucination_min_repeated_ratio` | float | `0.75` | High repeated text ratio can indicate hallucination. |
| `hallucination_max_source_cps` | float | `35.0` | Source characters-per-second threshold considered suspicious. |
| `hallucination_extreme_source_cps` | float | `60.0` | Extreme source speed threshold for aggressive filtering. |
| `hallucination_max_unit_length` | int | `4` | Maximum repeated unit length used by hallucination detection. |
| `hallucination_min_same_char_run` | int | `10` | Long repeated same-character runs can indicate bad transcription. |
| `hallucination_low_probability` | float | `0.35` | Low word probability threshold used in hallucination scoring. |

### [mux]
MKV muxing settings for embedding the generated subtitle track.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `enabled` | bool | `true` | Create an MKV with the translated subtitle track using mkvmerge. |
| `mkvmerge_path` | string | `./utils/mkvmerge.exe` | Path to mkvmerge executable. |
| `track_name` | string | `Eng (AI)` | Display name for the subtitle track in the output MKV. |
| `language` | string | `eng` | Subtitle language code written into the MKV track metadata. |
| `default_track` | bool | `false` | Mark the new subtitle track as default. |
| `forced_track` | bool | `false` | Mark the new subtitle track as forced. |
| `hearing_impaired` | bool | `false` | Mark the subtitle track as hearing-impaired/SDH. |
| `output_extension` | string | `.mkv` | Container extension for muxed output files. |
| `copy_existing_attachments` | bool | `true` | Preserve existing MKV attachments such as fonts. |
| `copy_existing_chapters` | bool | `true` | Preserve existing MKV chapters. |
| `copy_existing_tags` | bool | `true` | Preserve existing MKV tags. |

### [cleanup]
Which intermediate files are retained after successful or failed jobs.
| Setting | Type | Default | Description |
|---|---:|---|---|
| `keep_json` | bool | `true` | Keep transcript/review JSON files after processing. |
| `keep_srt` | bool | `true` | Keep translated SRT files after muxing. |
| `keep_source_srt` | bool | `false` | Keep optional source-language SRT files. |
| `keep_work_dir` | bool | `false` | Keep temporary working directories after success. |
| `delete_failed_work_dir` | bool | `false` | Delete temporary working directories even when a job fails. |

## Notes on high-impact settings
### Transcription and gap rescue
`transcription.retranscribe = "gaps_only"` is the recommended mode. It looks for suspiciously long gaps and tries to recover missing dialogue without disturbing the rest of the episode. The rescue-window settings control how aggressively that happens. Smaller context windows reduce contamination from neighboring speech or music; whole-gap fallback can recover longer missed sections but may require deduping.
### Alignment guard
`translation.alignment_guard = true` makes the translation model echo the source text for each cue so YAAST can reject shifted or mismatched batch output. This is one of the most important safeguards for long files.
### Optional extra passes
`native_cleanup`, `quality_pass`, `suspect_retry`, `suspect_retranscribe`, `suspect_alternative_generation`, and `review.enabled` are optional quality tools. They can help on difficult files, but they add runtime and may occasionally produce a worse revision. They are best used when you plan to inspect the output or when a file is clearly difficult.
### Batching and parallelism
Larger translation batches can improve throughput but may increase the risk of formatting or alignment failures. Smaller batches are slower but safer. Increasing `parallel_batches` can speed translation when VRAM allows, but it can also increase memory pressure.
### Muxing and cleanup
If `mux.enabled = true`, YAAST creates a muxed MKV with the generated subtitle track. Cleanup settings decide whether JSON, SRT, source SRT, and temporary working directories remain after the run.
