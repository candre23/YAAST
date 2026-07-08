#!/usr/bin/env python3
"""
YAAST GUI - Yet Another Automated Subtitling Tool
A small Tkinter front-end for yaast.py.  It creates/loads a TOML config,
exposes the most common translation controls on the first tab, keeps advanced
settings on a second tab, and streams yaast.py output into a terminal pane.
"""
from __future__ import annotations
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
try:
    import tomllib  # Python 3.11+
except Exception as exc:  # pragma: no cover
    raise SystemExit("YAAST GUI requires Python 3.11+ for tomllib support.") from exc
APP_TITLE = "YAAST"
APP_SUBTITLE = "Yet Another Automated Subtitling Tool"
CONFIG_NAME = "yaast.toml"
LEGACY_CONFIG_NAME = "smartsub.toml"
ENGINE_SCRIPT = "yaast.py"
LEGACY_ENGINE_SCRIPT = "smartsub.py"
VIDEO_EXTENSIONS = [
    ".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm",
    ".wmv", ".mpg", ".mpeg", ".ts", ".m2ts", ".mts",
]
LANGUAGES = [
    ("English", "eng"),
    ("Spanish", "spa"),
    ("French", "fre"),
    ("German", "ger"),
    ("Italian", "ita"),
    ("Portuguese", "por"),
    ("Dutch", "dut"),
    ("Swedish", "swe"),
    ("Norwegian", "nor"),
    ("Danish", "dan"),
    ("Finnish", "fin"),
    ("Polish", "pol"),
    ("Czech", "cze"),
    ("Turkish", "tur"),
    ("Japanese", "jpn"),
    ("Korean", "kor"),
    ("Chinese", "chi"),
    ("Arabic", "ara"),
    ("Hindi", "hin"),
]
SOURCE_LANGUAGES = [
    ("auto", "auto"),
    ("English", "en"),
    ("Japanese", "ja"),
    ("French", "fr"),
    ("Spanish", "es"),
    ("German", "de"),
    ("Italian", "it"),
    ("Portuguese", "pt"),
    ("Korean", "ko"),
    ("Chinese", "zh"),
    ("Russian", "ru"),
    ("Arabic", "ar"),
    ("Hindi", "hi"),
]
WHISPER_PRESETS: dict[str, dict[str, str]] = {
    "Whisper large-v3 (best quality)": {
        "whisper_repo": "Systran/faster-whisper-large-v3",
        "whisper_revision": "main",
        "whisper_subdir": "whisper-large-v3",
    },
    "Whisper large-v3-turbo (faster, lighter)": {
        "whisper_repo": "Systran/faster-whisper-large-v3-turbo",
        "whisper_revision": "main",
        "whisper_subdir": "whisper-large-v3-turbo",
    },
    "Custom / manually entered": {},
}
QWEN_MODEL_PRESETS: dict[str, dict[str, str]] = {
    "6 GB VRAM - Qwen3 8B IQ4_XS": {
        "qwen_repo": "bartowski/Qwen_Qwen3-8B-GGUF",
        "qwen_revision": "main",
        "qwen_filename": "Qwen_Qwen3-8B-IQ4_XS.gguf",
        "qwen_subdir": "qwen3-8b-iq4-xs",
    },
    "8 GB VRAM - Qwen3 8B Q5_K_M": {
        "qwen_repo": "bartowski/Qwen_Qwen3-8B-GGUF",
        "qwen_revision": "main",
        "qwen_filename": "Qwen_Qwen3-8B-Q5_K_M.gguf",
        "qwen_subdir": "qwen3-8b-q5-k-m",
    },
    "12 GB VRAM - Qwen3 14B IQ4_XS (default)": {
        "qwen_repo": "bartowski/Qwen_Qwen3-14B-GGUF",
        "qwen_revision": "main",
        "qwen_filename": "Qwen_Qwen3-14B-IQ4_XS.gguf",
        "qwen_subdir": "qwen3-14b-iq4-xs",
    },
    "16 GB VRAM - Qwen3 14B Q6_K": {
        "qwen_repo": "bartowski/Qwen_Qwen3-14B-GGUF",
        "qwen_revision": "main",
        "qwen_filename": "Qwen_Qwen3-14B-Q6_K.gguf",
        "qwen_subdir": "qwen3-14b-q6-k",
    },
    "24 GB VRAM - Qwen3 32B Q4_K_M": {
        "qwen_repo": "bartowski/Qwen_Qwen3-32B-GGUF",
        "qwen_revision": "main",
        "qwen_filename": "Qwen_Qwen3-32B-Q4_K_M.gguf",
        "qwen_subdir": "qwen3-32b-q4-k-m",
    },
    "Custom / manually entered": {},
}
DEFAULT_CONFIG: dict[str, dict[str, Any]] = {'general': {'output_dir': './out',
             'work_dir': './temp',
             'recursive': False,
             'overwrite': False,
             'resume': True,
             'continue_on_error': True,
             'natural_sort': True,
             'skip_samples': True,
             'output_suffix': '.yaast',
             'source_srt_suffix': '.source',
             'translated_srt_suffix': '',
             'write_source_srt': False,
             'log_level': 'INFO',
             'log_file': '',
             'stage_order': 'by_file',
             'sample_name_patterns': ['(^|[._ -])sample([._ -]|$)', '(^|[._ -])trailer([._ -]|$)'],
             'video_extensions': ['.mkv',
                                  '.mp4',
                                  '.m4v',
                                  '.mov',
                                  '.avi',
                                  '.webm',
                                  '.wmv',
                                  '.mpg',
                                  '.mpeg',
                                  '.ts',
                                  '.m2ts',
                                  '.mts'],
             'release_gpu_memory_between_stages': True,
             'torch_cuda_empty_cache': True,
             'trim_process_working_set': True},
 'models': {'root_dir': './models',
            'auto_download': True,
            'huggingface_token': '',
            'whisper_repo': 'Systran/faster-whisper-large-v3',
            'whisper_revision': 'main',
            'whisper_subdir': 'whisper-large-v3',
            'qwen_repo': 'bartowski/Qwen_Qwen3-14B-GGUF',
            'qwen_revision': 'main',
            'qwen_filename': 'Qwen_Qwen3-14B-IQ4_XS.gguf',
            'qwen_subdir': 'qwen3-14b-iq4-xs',
            'download_progress_interval_seconds': 10},
 'transcription': {'source_language': 'auto',
                   'audio_track': 'auto',
                   'device': 'cuda',
                   'device_index': 0,
                   'compute_type': 'float16',
                   'beam_size': 5,
                   'best_of': 5,
                   'temperature': 0.0,
                   'vad_filter': False,
                   'vad_min_silence_ms': 500,
                   'word_timestamps': True,
                   'condition_on_previous_text': False,
                   'initial_prompt': '',
                   'ffmpeg_path': './utils/ffmpeg.exe',
                   'ffprobe_path': './utils/ffprobe.exe',
                   'audio_sample_rate': 16000,
                   'audio_channels': 1,
                   'retranscribe': 'gaps_only',
                   'rescue_gap_min_seconds': 6.0,
                   'rescue_gap_max_seconds': 30.0,
                   'rescue_context_seconds': 10.0,
                   'rescue_min_chars': 2,
                   'rescue_max_no_speech_prob': 0.7,
                   'rescue_min_avg_logprob': -1.25,
                   'rescue_vad_filter': False,
                   'rescue_temperature': '0.0',
                   'rescue_beam_size': 5,
                   'rescue_best_of': 5,
                   'retranscribe_window_seconds': 30.0,
                   'retranscribe_shift_seconds': 15.0,
                   'rescue_max_context_seconds': 2.0,
                   'rescue_allow_wide_context': False,
                   'rescue_window_seconds': 12.0,
                   'rescue_window_overlap_seconds': 3.0,
                   'rescue_whole_gap_fallback': True,
                   'rescue_fallback_context_seconds': 10.0,
                   'rescue_fallback_max_window_seconds': 45.0},
 'processing': {'enabled': True,
                'diarization_enabled': True,
                'diarization_model': 'DroolingPanda/speaker-diarization-community-1',
                'diarization_device': 'cuda',
                'sentence_pause': 0.65,
                'hard_pause': 1.2,
                'merge_gap': 0.35,
                'max_chars_total': 84,
                'max_duration': 7.0,
                'min_duration': 0.8,
                'min_gap': 0.08,
                'preserve_complete_sentences': True,
                'min_speakers': None,
                'max_speakers': None,
                'diarization_model_dir': '',
                'orphan_confidence_threshold': 0.2,
                'orphan_gap_threshold': 3.0,
                'raw_boundary_split_gap': 0.5,
                'raw_boundary_min_chars': 4,
                'reaction_phrase_split': True,
                'reaction_phrase_min_prefix_chars': 6,
                'reaction_phrase_min_gap': 0.08},
 'translation': {'target_language': 'English',
                 'target_language_code': 'eng',
                 'source_language_name': '',
                 'context_before': 8,
                 'context_after': 4,
                 'batch_size': 24,
                 'max_retries': 3,
                 'temperature': 0.15,
                 'top_p': 0.9,
                 'top_k': 40,
                 'repeat_penalty': 1.05,
                 'max_tokens': 4096,
                 'context_size': 8192,
                 'parallel_batches': 2,
                 'server_path': './utils/llama-server.exe',
                 'n_batch': 1024,
                 'n_ubatch': 512,
                 'flash_attention': True,
                 'gpu_layers': -1,
                 'threads': 0,
                 'batch_threads': 0,
                 'seed': -1,
                 'disable_thinking': True,
                 'preserve_honorifics': True,
                 'preserve_names': True,
                 'translation_notes': '',
                 'glossary_file': '',
                 'request_timeout': 900.0,
                 'untranslated_placeholder': '[untranslated]',
                 'skip_pathological_source': True,
                 'native_cleanup': False,
                 'native_cleanup_mode': 'targeted_asr',
                 'native_cleanup_min_confidence': 0.75,
                 'native_cleanup_corrections_file': '',
                 'native_cleanup_batch_size': 24,
                 'native_cleanup_context_before': 8,
                 'native_cleanup_context_after': 4,
                 'native_cleanup_max_retries': 2,
                 'native_cleanup_temperature': 0.0,
                 'native_cleanup_top_p': 0.9,
                 'native_cleanup_top_k': 40,
                 'native_cleanup_repeat_penalty': 1.05,
                 'native_cleanup_max_tokens': 0,
                 'native_cleanup_fail_open': True,
                 'native_cleanup_notes': '',
                 'quality_pass': False,
                 'quality_batch_size': 24,
                 'quality_context_before': 8,
                 'quality_context_after': 4,
                 'quality_max_retries': 2,
                 'quality_temperature': 0.0,
                 'quality_top_p': 0.9,
                 'quality_top_k': 40,
                 'quality_repeat_penalty': 1.05,
                 'quality_max_tokens': 0,
                 'quality_fail_open': True,
                 'alignment_guard': True,
                 'alignment_guard_batch_size': 12,
                 'asr_confidence_hints': True,
                 'asr_low_confidence_threshold': 0.62,
                 'asr_very_low_confidence_threshold': 0.35,
                 'asr_hint_max_words': 8,
                 'suspect_retry': False,
                 'suspect_retry_max_lines': 20,
                 'suspect_retry_force_priority': 10,
                 'suspect_retry_batch_size': 6,
                 'suspect_retry_context_before': 8,
                 'suspect_retry_context_after': 6,
                 'suspect_retry_max_retries': 2,
                 'suspect_retry_temperature': 0.0,
                 'suspect_retry_top_p': 0.9,
                 'suspect_retry_top_k': 40,
                 'suspect_retry_repeat_penalty': 1.05,
                 'suspect_retry_max_tokens': 0,
                 'suspect_retry_fail_open': True,
                 'suspect_retry_single_line_fallback': True,
                 'suspect_retry_audit_raw_responses': True,
                 'suspect_retranscribe': False,
                 'suspect_retranscribe_model_path': '',
                 'suspect_retranscribe_ffmpeg_path': '',
                 'suspect_retranscribe_sample_rate': 16000,
                 'suspect_retranscribe_audio_channels': 1,
                 'suspect_retranscribe_device': '',
                 'suspect_retranscribe_compute_type': '',
                 'suspect_retranscribe_device_index': 0,
                 'suspect_retranscribe_language': '',
                 'suspect_retranscribe_cpu_threads': 0,
                 'suspect_retranscribe_beam_sizes': '5,8',
                 'suspect_retranscribe_temperatures': '0.0,0.2',
                 'suspect_retranscribe_vad_filter': 'false',
                 'suspect_retranscribe_context_prompt': True,
                 'suspect_retranscribe_max_variants': 6,
                 'suspect_retranscribe_best_of': 5,
                 'suspect_retranscribe_min_priority': 10,
                 'suspect_retranscribe_max_lines': 8,
                 'suspect_retranscribe_padding_seconds': 0.75,
                 'suspect_retranscribe_max_window_seconds': 8.0,
                 'suspect_alternative_generation': False,
                 'suspect_alternative_min_priority': 10,
                 'suspect_alternative_max_lines': 8,
                 'suspect_alternative_batch_size': 4,
                 'suspect_alternative_context_before': 8,
                 'suspect_alternative_context_after': 8,
                 'suspect_alternative_per_line': 4,
                 'suspect_alternative_temperature': 0.2,
                 'suspect_alternative_top_p': 0.9,
                 'suspect_alternative_top_k': 40,
                 'suspect_alternative_repeat_penalty': 1.05,
                 'suspect_alternative_max_tokens': 0,
                 'suspect_alternative_max_retries': 2,
                 'suspect_alternative_audit_raw_responses': True,
                 'suspect_alternative_notes': ''},
 'review': {'enabled': False,
            'parallel_batches': 2,
            'batch_size': 40,
            'glossary_batch_size': 120,
            'glossary_overlap': 20,
            'context_before': 12,
            'context_after': 12,
            'glossary_min_confidence': 0.88,
            'glossary_apply_min_confidence': 0.9,
            'glossary_min_variant_chars': 4,
            'patch_min_confidence': 0.9,
            'preserve_honorifics': True,
            'preserve_titles': True,
            'glossary_max_tokens': 768,
            'glossary_retries': 2,
            'review_max_tokens': 1536,
            'review_retries': 2},
 'subtitles': {'max_lines': 2,
               'max_chars_per_line': 42,
               'max_chars_total': 84,
               'preferred_chars_per_second': 17.0,
               'max_chars_per_second': 20.0,
               'min_duration': 1.0,
               'max_duration': 7.0,
               'min_gap': 0.08,
               'sentence_pause': 0.65,
               'hard_pause': 1.2,
               'balance_lines': True,
               'allow_post_translation_resegment': True,
               'encoding': 'utf-8-sig',
               'filter_hallucinations': True,
               'hallucination_consecutive_repeat_count': 3,
               'hallucination_min_repetition_length': 12,
               'hallucination_max_unique_ratio': 0.25,
               'hallucination_min_repeated_ratio': 0.75,
               'hallucination_max_source_cps': 35.0,
               'hallucination_extreme_source_cps': 60.0,
               'hallucination_max_unit_length': 4,
               'hallucination_min_same_char_run': 10,
               'hallucination_low_probability': 0.35},
 'mux': {'enabled': True,
         'mkvmerge_path': './utils/mkvmerge.exe',
         'track_name': 'Eng (AI)',
         'language': 'eng',
         'default_track': False,
         'forced_track': False,
         'hearing_impaired': False,
         'output_extension': '.mkv',
         'copy_existing_attachments': True,
         'copy_existing_chapters': True,
         'copy_existing_tags': True},
 'cleanup': {'keep_json': True,
             'keep_srt': True,
             'keep_source_srt': False,
             'keep_work_dir': False,
             'delete_failed_work_dir': False}}
TOOLTIPS: dict[str, str] = {
    "general.output_dir": "Where finished subtitles and muxed MKV files are written. Relative paths are resolved from the YAAST folder.",
    "general.work_dir": "Temporary working directory for extracted audio and intermediate stage files.",
    "general.recursive": "When processing a folder, include videos in subfolders too.",
    "general.overwrite": "Replace existing generated files instead of resuming or skipping them.",
    "general.resume": "Reuse completed stage outputs where possible instead of rerunning every stage.",
    "general.run_mode": "Choose whether to reuse completed stages or replace existing outputs. These modes are mutually exclusive.",
    "general.continue_on_error": "In folder/batch mode, continue to later files if one file fails.",
    "general.natural_sort": "Sort filenames in human/natural order, so episode 2 comes before episode 10.",
    "general.skip_samples": "Skip files whose names look like sample or trailer clips.",
    "general.output_suffix": "Suffix added to muxed output filenames.",
    "general.source_srt_suffix": "Suffix for optional source-language SRT output.",
    "general.translated_srt_suffix": "Suffix for translated SRT output; leave blank for the default naming.",
    "general.write_source_srt": "Write a source-language SRT alongside the translated output.",
    "general.log_level": "Controls how much detail is printed to the terminal and optional log file.",
    "general.log_file": "Optional log file path. Leave blank to log only to the terminal.",
    "general.stage_order": "by_file completes one video at a time; by_stage runs each phase across the whole batch.",
    "general.sample_name_patterns": "Regular expressions used to identify files that should be skipped as samples.",
    "general.video_extensions": "File extensions treated as videos when scanning folders.",
    "models.root_dir": "Folder where downloaded Whisper, Qwen, and diarization models are stored.",
    "models.auto_download": "Automatically download missing configured models.",
    "models.huggingface_token": "Optional Hugging Face token for private or gated repositories.",
    "models.whisper_repo": "Hugging Face repository for the faster-whisper transcription model.",
    "models.whisper_revision": "Model revision/branch to download. main is usually correct.",
    "models.whisper_subdir": "Local subfolder name for the Whisper model.",
    "models.qwen_repo": "Hugging Face repository for the Qwen GGUF translation model.",
    "models.qwen_revision": "Qwen model revision/branch to download. main is usually correct.",
    "models.qwen_filename": "Specific GGUF file to download/use, including quantization.",
    "models.qwen_subdir": "Local subfolder name for the Qwen model.",
    "transcription.source_language": "Source audio language. Auto-detection is usually best with large non-turbo Whisper models.",
    "transcription.audio_track": "Audio track to use. auto selects the default/main audio track.",
    "transcription.device": "Device used by Whisper transcription, usually cuda for NVIDIA GPU or cpu.",
    "transcription.device_index": "GPU index for systems with multiple CUDA devices.",
    "transcription.compute_type": "Whisper compute precision. float16 is usually best for NVIDIA GPUs.",
    "transcription.beam_size": "Higher values can improve transcription quality at the cost of speed.",
    "transcription.best_of": "Number of candidates considered by Whisper when decoding.",
    "transcription.temperature": "Whisper decoding randomness. Zero is deterministic and recommended.",
    "transcription.vad_filter": "Voice activity filtering. Disabled by default because it can drop quiet dialogue.",
    "transcription.vad_min_silence_ms": "Minimum silence for VAD segmentation when VAD is enabled.",
    "transcription.word_timestamps": "Required for sentence-aware processing and subtitle timing.",
    "transcription.condition_on_previous_text": "Disabled by default because it can worsen omissions/repetitions in mixed media.",
    "transcription.initial_prompt": "Optional hint text for Whisper, useful for names or specialized vocabulary.",
    "transcription.ffmpeg_path": "Path to ffmpeg executable used for audio extraction.",
    "transcription.ffprobe_path": "Path to ffprobe executable used to inspect input media.",
    "transcription.audio_sample_rate": "Audio sample rate extracted for transcription and diarization.",
    "transcription.audio_channels": "Number of audio channels extracted. Mono is recommended.",
    "transcription.retranscribe": "Choose extra transcription recovery. Recommended: gaps_only. none disables it. full is experimental/debug only and can make timing worse.",
    "transcription.rescue_gap_min_seconds": "Minimum transcript gap length, in seconds, considered for gap-only retranscription.",
    "transcription.rescue_gap_max_seconds": "Maximum transcript gap length, in seconds, considered for gap-only retranscription.",
    "transcription.rescue_context_seconds": "Extra context added before and after each gap before retranscribing, then clipped back to the original gap.",
    "transcription.rescue_min_chars": "Minimum recovered text length needed before a rescue segment is accepted.",
    "transcription.rescue_max_no_speech_prob": "Maximum Whisper no-speech probability accepted for rescued dialogue. Lower is stricter.",
    "transcription.rescue_min_avg_logprob": "Minimum average log probability accepted for rescued dialogue. More negative is more permissive.",
    "transcription.rescue_vad_filter": "Use VAD during retranscription rescue passes. Usually leave disabled to avoid dropping quiet dialogue.",
    "transcription.rescue_temperature": "Whisper temperature for retranscription rescue passes. Zero is deterministic.",
    "transcription.rescue_beam_size": "Beam size used during retranscription rescue passes.",
    "transcription.rescue_best_of": "Best-of candidate count used during retranscription rescue passes.",
    "transcription.retranscribe_window_seconds": "Fixed Whisper-size window used by full shifted retranscription. Whisper's native audio window is 30 seconds.",
    "transcription.retranscribe_shift_seconds": "Offset for the full retranscription pass. Use half the window, normally 15 seconds, to split primary windows.",
    "processing.enabled": "Regroup raw Whisper words into sentence-aware translation units.",
    "processing.diarization_enabled": "Identify speaker turns and prevent different speakers from being merged.",
    "processing.diarization_model": "pyannote-compatible diarization model repository or local folder.",
    "processing.diarization_model_dir": "Optional explicit local folder for the diarization model cache.",
    "processing.diarization_device": "Device for diarization. cuda is much faster when CUDA PyTorch is installed.",
    "processing.min_speakers": "Optional minimum speaker count if known; leave blank for auto.",
    "processing.max_speakers": "Optional maximum speaker count if known; leave blank for auto.",
    "processing.sentence_pause": "Pause length that suggests a sentence boundary when punctuation agrees.",
    "processing.hard_pause": "Longer pause that can force a break unless sentence continuity is obvious.",
    "processing.merge_gap": "Small gap threshold used when merging compatible subtitle units.",
    "processing.max_chars_total": "Maximum source text length targeted for one translation unit.",
    "processing.max_duration": "Maximum target duration for one processed source segment.",
    "processing.min_duration": "Minimum processed segment duration.",
    "processing.min_gap": "Minimum gap preserved between adjacent cues.",
    "processing.preserve_complete_sentences": "Prefer keeping whole grammatical sentences together for translation.",
    "processing.orphan_confidence_threshold": "Low-confidence isolated words below this threshold may be repaired as orphans.",
    "processing.orphan_gap_threshold": "Large timing gap used to identify misplaced orphan words.",
    "processing.raw_boundary_split_gap": "Split at raw Whisper segment boundaries when the gap is at least this many seconds, preventing unrelated utterances from being glued together.",
    "processing.raw_boundary_min_chars": "Minimum characters on both sides before a raw-boundary split is enforced.",
    "translation.target_language": "Language Qwen should translate into.",
    "translation.target_language_code": "Subtitle language code used by muxing tools, such as eng or spa.",
    "translation.source_language_name": "Optional human-readable source language override for Qwen prompts.",
    "translation.context_before": "How many prior subtitle entries are provided as translation context.",
    "translation.context_after": "How many following subtitle entries are provided as translation context.",
    "translation.batch_size": "Number of subtitle entries translated per model request.",
    "translation.max_retries": "Number of retries for failed or invalid translation responses.",
    "translation.temperature": "Qwen translation randomness. Low values preserve consistency.",
    "translation.top_p": "Sampling nucleus value for Qwen. Lower values are more conservative.",
    "translation.top_k": "Limits token choices during Qwen generation.",
    "translation.repeat_penalty": "Penalty used to discourage repeated output.",
    "translation.max_tokens": "Maximum tokens Qwen may generate for one translation request.",
    "translation.context_size": "llama.cpp context window size. Larger values use more VRAM.",
    "translation.parallel_batches": "Number of concurrent translation requests sent to llama-server.",
    "translation.server_path": "Path to llama-server executable.",
    "translation.n_batch": "llama.cpp prompt processing batch size.",
    "translation.n_ubatch": "llama.cpp physical micro-batch size.",
    "translation.flash_attention": "Enable Flash Attention in llama.cpp when supported.",
    "translation.gpu_layers": "Number of model layers offloaded to GPU. -1 means all possible layers.",
    "translation.threads": "CPU threads for llama.cpp. Zero lets llama.cpp decide.",
    "translation.batch_threads": "CPU threads for batch processing. Zero lets llama.cpp decide.",
    "translation.seed": "Random seed for Qwen generation. -1 lets llama.cpp choose.",
    "translation.disable_thinking": "Ask Qwen3 not to emit hidden thinking-style output.",
    "translation.preserve_honorifics": "Preserve honorifics such as -san, -chan, and -sama when they matter.",
    "translation.preserve_names": "Keep proper names rather than translating or paraphrasing them.",
    "translation.translation_notes": "Optional instruction text appended to the translation prompt.",
    "translation.glossary_file": "Optional user glossary file for names and terms.",
    "translation.request_timeout": "Maximum seconds to wait for one llama-server request.",
    "translation.untranslated_placeholder": "Text inserted when a line cannot be translated after retries.",
    "translation.skip_pathological_source": "Skip source chunks that look like hallucinated/repeated garbage.",
    "translation.native_cleanup": "Run a source-language cleanup pass before translation to repair likely ASR errors while keeping the original language.",
    "translation.native_cleanup_mode": "Source cleanup behavior. targeted_asr asks Qwen to repair only likely ASR/transcription mistakes and preserve the source language.",
    "translation.native_cleanup_min_confidence": "Minimum confidence required before accepting a model-proposed source repair. Higher is safer; lower may repair more but risks bad changes.",
    "translation.native_cleanup_corrections_file": "Optional source-side correction file. Leave blank for fully automatic behavior.",
    "translation.native_cleanup_batch_size": "Number of subtitle entries cleaned per native-cleanup model request.",
    "translation.native_cleanup_context_before": "Prior entries included as context during native cleanup.",
    "translation.native_cleanup_context_after": "Following entries included as context during native cleanup.",
    "translation.native_cleanup_max_retries": "Number of retries for malformed or failed native-cleanup responses.",
    "translation.native_cleanup_temperature": "Qwen randomness during native cleanup. Zero is deterministic and recommended.",
    "translation.native_cleanup_top_p": "Sampling nucleus value for native cleanup.",
    "translation.native_cleanup_top_k": "Top-k sampling limit for native cleanup.",
    "translation.native_cleanup_repeat_penalty": "Penalty used to discourage repeated output during native cleanup.",
    "translation.native_cleanup_max_tokens": "Maximum tokens for one native-cleanup request. Zero lets translate.py choose automatically.",
    "translation.native_cleanup_fail_open": "If native cleanup fails, keep raw source text instead of failing the job.",
    "translation.native_cleanup_notes": "Optional instruction text appended to the native cleanup prompt.",
    "translation.quality_pass": "Run a second Qwen pass to improve awkward, overly literal, or contextually weak translations while preserving cue IDs and timing.",
    "translation.quality_batch_size": "Number of subtitle entries improved per quality-pass model request.",
    "translation.quality_context_before": "Prior entries included as context during the quality pass.",
    "translation.quality_context_after": "Following entries included as context during the quality pass.",
    "translation.quality_max_retries": "Number of retries for malformed or failed quality-pass responses.",
    "translation.quality_temperature": "Qwen randomness during the quality pass. Zero is deterministic and recommended.",
    "translation.quality_top_p": "Sampling nucleus value for the quality pass.",
    "translation.quality_top_k": "Top-k sampling limit for the quality pass.",
    "translation.quality_repeat_penalty": "Penalty used to discourage repeated output during the quality pass.",
    "translation.quality_max_tokens": "Maximum tokens for one quality-pass request. Zero lets translate.py choose automatically.",
    "translation.quality_fail_open": "If the quality pass fails, keep first-pass translations instead of failing the job.",
    "review.enabled": "Run a conservative post-translation consistency review.",
    "review.parallel_batches": "Number of concurrent review requests sent to llama-server.",
    "review.batch_size": "Number of subtitle entries reviewed per model request.",
    "review.glossary_batch_size": "Number of entries scanned at once to infer recurring names and terms.",
    "review.glossary_overlap": "Overlapping entries between glossary chunks to avoid boundary misses.",
    "review.context_before": "Prior entries included when reviewing a batch.",
    "review.context_after": "Following entries included when reviewing a batch.",
    "review.glossary_min_confidence": "Minimum confidence for a model-discovered glossary term to be retained.",
    "review.glossary_apply_min_confidence": "Minimum confidence before deterministic glossary normalization is applied.",
    "review.glossary_min_variant_chars": "Shortest target-language variant length allowed for automatic replacement.",
    "review.patch_min_confidence": "Minimum confidence for accepting model-proposed corrections.",
    "review.preserve_honorifics": "Avoid stripping -san, -chan, -sama, and similar social markers.",
    "review.preserve_titles": "Avoid stripping titles such as Mr., Dr., Professor, Captain, or Princess.",
    "review.glossary_max_tokens": "Maximum output tokens for glossary discovery responses.",
    "review.glossary_retries": "Retries for malformed glossary JSON.",
    "review.review_max_tokens": "Maximum output tokens for review patch responses.",
    "review.review_retries": "Retries for malformed review patch JSON.",
    "subtitles.max_lines": "Maximum subtitle lines per cue.",
    "subtitles.max_chars_per_line": "Maximum characters allowed on one subtitle line.",
    "subtitles.max_chars_total": "Maximum total characters in one subtitle cue.",
    "subtitles.preferred_chars_per_second": "Preferred reading speed target for subtitles.",
    "subtitles.max_chars_per_second": "Maximum reading speed before formatter considers splitting or warning.",
    "subtitles.min_duration": "Minimum cue duration in seconds.",
    "subtitles.max_duration": "Maximum cue duration in seconds.",
    "subtitles.min_gap": "Minimum gap between adjacent cues.",
    "subtitles.sentence_pause": "Pause threshold used by subtitle formatting.",
    "subtitles.hard_pause": "Hard pause threshold used by subtitle formatting.",
    "subtitles.balance_lines": "Try to split two-line subtitles into visually balanced lines.",
    "subtitles.allow_post_translation_resegment": "Allow English subtitle formatting to split long translated cues.",
    "subtitles.encoding": "Text encoding used when writing SRT files.",
    "subtitles.filter_hallucinations": "Enable defensive filtering of obvious Whisper hallucination segments.",
    "subtitles.hallucination_consecutive_repeat_count": "Repeat count threshold for hallucination detection.",
    "subtitles.hallucination_min_repetition_length": "Minimum repeated string length considered suspicious.",
    "subtitles.hallucination_max_unique_ratio": "Low uniqueness ratio can indicate repeated hallucinated text.",
    "subtitles.hallucination_min_repeated_ratio": "High repeated text ratio can indicate hallucination.",
    "subtitles.hallucination_max_source_cps": "Source characters-per-second threshold considered suspicious.",
    "subtitles.hallucination_extreme_source_cps": "Extreme source speed threshold for aggressive filtering.",
    "subtitles.hallucination_max_unit_length": "Maximum repeated unit length used by hallucination detection.",
    "subtitles.hallucination_min_same_char_run": "Long repeated same-character runs can indicate bad transcription.",
    "subtitles.hallucination_low_probability": "Low word probability threshold used in hallucination scoring.",
    "mux.enabled": "Create an MKV with the translated subtitle track using mkvmerge.",
    "mux.mkvmerge_path": "Path to mkvmerge executable.",
    "mux.track_name": "Display name for the subtitle track in the output MKV.",
    "mux.language": "Subtitle language code written into the MKV track metadata.",
    "mux.default_track": "Mark the new subtitle track as default.",
    "mux.forced_track": "Mark the new subtitle track as forced.",
    "mux.hearing_impaired": "Mark the subtitle track as hearing-impaired/SDH.",
    "mux.output_extension": "Container extension for muxed output files.",
    "mux.copy_existing_attachments": "Preserve existing MKV attachments such as fonts.",
    "mux.copy_existing_chapters": "Preserve existing MKV chapters.",
    "mux.copy_existing_tags": "Preserve existing MKV tags.",
    "cleanup.keep_json": "Keep transcript/review JSON files after processing.",
    "cleanup.keep_srt": "Keep translated SRT files after muxing.",
    "cleanup.keep_source_srt": "Keep optional source-language SRT files.",
    "cleanup.keep_work_dir": "Keep temporary working directories after success.",
    "cleanup.delete_failed_work_dir": "Delete temporary working directories even when a job fails.",
}
TOOLTIPS.update({
    "general.release_gpu_memory_between_stages": "Release model/GPU memory between major pipeline stages. Slower, but helps avoid VRAM exhaustion.",
    "general.torch_cuda_empty_cache": "Call torch CUDA cache cleanup between stages when available.",
    "general.trim_process_working_set": "Ask the OS to trim this process's working set after memory-heavy stages.",
    "models.download_progress_interval_seconds": "How often large model downloads log progress to the terminal, in seconds.",
    "transcription.rescue_max_context_seconds": "Maximum extra context around gap-only rescue windows. Lower values reduce contamination from neighboring audio.",
    "transcription.rescue_allow_wide_context": "Allow legacy wide-context gap rescue. Usually leave off because it can contaminate rescued text.",
    "transcription.rescue_window_seconds": "Local window size used to rescue long transcript gaps.",
    "transcription.rescue_window_overlap_seconds": "Overlap between adjacent local rescue windows.",
    "transcription.rescue_whole_gap_fallback": "Also try a whole-gap fallback candidate, then dedupe overlaps. Useful for recovering missing lines.",
    "transcription.rescue_fallback_context_seconds": "Context added around the whole-gap fallback candidate before clipping back to the gap.",
    "transcription.rescue_fallback_max_window_seconds": "Maximum size allowed for a whole-gap fallback window.",
    "translation.alignment_guard": "Require Qwen to echo source text so shifted batch translations can be rejected and retried.",
    "translation.alignment_guard_batch_size": "Smaller guarded first-pass translation batches reduce cascading alignment drift.",
    "translation.asr_confidence_hints": "Pass low-confidence Whisper word hints to Qwen so it can be careful around uncertain source text.",
    "translation.asr_low_confidence_threshold": "Word probability below this is shown as low-confidence context.",
    "translation.asr_very_low_confidence_threshold": "Word probability below this is treated as very low confidence.",
    "translation.asr_hint_max_words": "Maximum low-confidence words shown per subtitle entry.",
    "translation.suspect_retry": "Optional second translation pass for suspicious lines. Disabled by default because it adds time and has limited value with Qwen3 14B.",
    "translation.suspect_retry_max_lines": "Maximum number of suspicious lines retried in the second translation pass.",
    "translation.suspect_retry_force_priority": "Priority threshold that forces a suspect line into retry consideration.",
    "translation.suspect_retry_batch_size": "Number of suspect lines per retry request.",
    "translation.suspect_retry_context_before": "Prior entries included during suspect retry.",
    "translation.suspect_retry_context_after": "Following entries included during suspect retry.",
    "translation.suspect_retry_single_line_fallback": "Retry high-priority failed suspect lines one at a time.",
    "translation.suspect_retry_audit_raw_responses": "Save raw model responses for suspect retry debugging.",
    "translation.suspect_retranscribe": "Optional targeted Whisper re-decode of suspicious translated lines. Disabled by default; use for debugging ASR problems.",
    "translation.suspect_retranscribe_model_path": "Optional Whisper model path for targeted suspect retranscription. Blank reuses the configured Whisper model.",
    "translation.suspect_retranscribe_ffmpeg_path": "Optional ffmpeg path for targeted suspect retranscription. Blank reuses transcription.ffmpeg_path.",
    "translation.suspect_retranscribe_beam_sizes": "Comma-separated beam sizes to try for targeted suspect retranscription.",
    "translation.suspect_retranscribe_temperatures": "Comma-separated Whisper temperatures to try for targeted suspect retranscription.",
    "translation.suspect_retranscribe_vad_filter": "Whether targeted suspect retranscription uses VAD. Usually false.",
    "translation.suspect_retranscribe_context_prompt": "Use neighboring dialogue as a hint for targeted suspect retranscription.",
    "translation.suspect_retranscribe_max_variants": "Maximum alternate ASR variants kept per suspect line.",
    "translation.suspect_retranscribe_min_priority": "Minimum priority needed for a line to be targeted for suspect retranscription.",
    "translation.suspect_retranscribe_max_lines": "Maximum lines targeted for suspect retranscription.",
    "translation.suspect_retranscribe_padding_seconds": "Audio padding around a suspect line for targeted retranscription.",
    "translation.suspect_retranscribe_max_window_seconds": "Maximum audio window for targeted suspect retranscription.",
    "translation.suspect_alternative_generation": "Optional Qwen pass that proposes plausible source-language ASR alternatives. Disabled by default.",
    "translation.suspect_alternative_min_priority": "Minimum priority needed before generating plausible ASR alternatives.",
    "translation.suspect_alternative_max_lines": "Maximum lines considered for plausible ASR alternatives.",
    "translation.suspect_alternative_batch_size": "Number of suspect lines per plausible-ASR-alternative request.",
    "translation.suspect_alternative_context_before": "Prior entries included while generating plausible ASR alternatives.",
    "translation.suspect_alternative_context_after": "Following entries included while generating plausible ASR alternatives.",
    "translation.suspect_alternative_per_line": "Maximum ASR alternatives requested per suspect line.",
    "translation.suspect_alternative_notes": "Optional instruction text appended to plausible ASR alternative generation.",
})
PRIMARY_KEYS = {
    "general.output_dir",
    "general.work_dir",
    "general.recursive",
    "general.overwrite",
    "general.resume",
    "general.continue_on_error",
    "general.stage_order",
    "transcription.source_language",
    "transcription.retranscribe",
    "processing.enabled",
    "review.enabled",
    "mux.enabled",
    "cleanup.keep_json",
    "cleanup.keep_srt",
    "cleanup.keep_source_srt",
    "cleanup.keep_work_dir",
    "cleanup.delete_failed_work_dir",
    "translation.target_language",
    "translation.target_language_code",
    "translation.alignment_guard",
    "translation.native_cleanup",
    "translation.quality_pass",
    "translation.suspect_retry",
    "translation.suspect_retranscribe",
    "models.whisper_repo",
    "models.whisper_revision",
    "models.whisper_subdir",
    "models.qwen_repo",
    "models.qwen_revision",
    "models.qwen_filename",
    "models.qwen_subdir",
}
SETTING_ORDER = [
    "general", "models", "transcription", "processing", "translation", "review", "subtitles", "mux", "cleanup",
]
class ToolTip:
    def __init__(self, widget: tk.Widget, text: str):
        self.widget = widget
        self.text = text
        self.tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)
    def show(self, _event: tk.Event | None = None) -> None:
        if self.tip or not self.text:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            self.tip,
            text=self.text,
            justify="left",
            wraplength=420,
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=6,
            background="#ffffe0",
        )
        label.pack()
    def hide(self, _event: tk.Event | None = None) -> None:
        if self.tip:
            self.tip.destroy()
            self.tip = None
class ScrollableFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget):
        super().__init__(parent)
        canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.inner = ttk.Frame(canvas)
        self.inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        self.window = canvas.create_window((0, 0), window=self.inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(self.window, width=e.width))
        self.canvas = canvas
@dataclass
class FieldSpec:
    section: str
    key: str
    default: Any
    tooltip: str
    @property
    def path(self) -> str:
        return f"{self.section}.{self.key}"
class YAASTGui(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{APP_TITLE} - {APP_SUBTITLE}")
        self.geometry("980x960")
        self.minsize(880, 780)
        self.base_dir = Path(__file__).resolve().parent
        self.config_path = self.base_dir / CONFIG_NAME
        self.engine_path = self.find_engine_script()
        self.config: dict[str, Any] = {}
        self.vars: dict[str, tk.Variable] = {}
        self.proc: subprocess.Popen[str] | None = None
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.text_widgets: dict[str, tk.Text] = {}
        self.section_frames: dict[str, ttk.LabelFrame] = {}
        self.notebook: ttk.Notebook | None = None
        self.settings_canvas: tk.Canvas | None = None
        self.ensure_config_exists()
        self.config = self.load_config()
        self.create_widgets()
        self.populate_model_preset_vars()
        self.after(100, self.drain_output_queue)
    def find_engine_script(self) -> Path:
        preferred = self.base_dir / ENGINE_SCRIPT
        if preferred.exists():
            return preferred
        legacy = self.base_dir / LEGACY_ENGINE_SCRIPT
        if legacy.exists():
            return legacy
        return preferred
    def ensure_config_exists(self) -> None:
        if self.config_path.exists():
            return
        legacy = self.base_dir / LEGACY_CONFIG_NAME
        if legacy.exists():
            shutil.copy2(legacy, self.config_path)
            return
        if self.engine_path.exists():
            try:
                subprocess.run(
                    [sys.executable, str(self.engine_path), "--init-config", str(self.config_path), "--overwrite-config"],
                    cwd=str(self.base_dir),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                if self.config_path.exists():
                    return
            except Exception:
                pass
        self.save_config_dict(DEFAULT_CONFIG)
    def load_config(self) -> dict[str, Any]:
        config = deep_copy(DEFAULT_CONFIG)
        try:
            with self.config_path.open("rb") as f:
                loaded = tomllib.load(f)
            merge_dict(config, loaded)
        except Exception as exc:
            messagebox.showwarning(
                "Config load warning",
                f"Could not read {self.config_path.name}. Using built-in defaults.\n\n{exc}",
            )
        return config
    def create_widgets(self) -> None:
        header = ttk.Frame(self, padding=(12, 10, 12, 4))
        header.pack(fill="x")
        ttk.Label(header, text=APP_TITLE, font=("Segoe UI", 18, "bold")).pack(side="left")
        ttk.Label(header, text=f"  {APP_SUBTITLE}", font=("Segoe UI", 11)).pack(side="left", padx=(6, 0))
        self.config_label = ttk.Label(header, text=f"Config: {self.config_path}")
        self.config_label.pack(side="right")
        notebook = ttk.Notebook(self)
        self.notebook = notebook
        notebook.pack(fill="both", expand=True, padx=10, pady=8)
        self.translation_tab = ttk.Frame(notebook, padding=10)
        self.settings_tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.translation_tab, text="Translation")
        notebook.add(self.settings_tab, text="Settings")
        self.build_translation_tab()
        self.build_settings_tab()
    def build_translation_tab(self) -> None:
        top = ttk.Frame(self.translation_tab)
        top.pack(fill="x")
        def add_inline_check(parent: ttk.Widget, text: str, path: str, padx: tuple[int, int] = (0, 12)) -> ttk.Checkbutton:
            var = self.get_var(path, bool(self.get_value(path)), bool_var=True)
            cb = ttk.Checkbutton(parent, text=text, variable=var)
            cb.pack(side="left", padx=padx)
            ToolTip(cb, TOOLTIPS.get(path, ""))
            return cb
        input_box = ttk.LabelFrame(top, text="Input", padding=10)
        input_box.pack(fill="x", pady=(0, 8))
        self.input_path = tk.StringVar(value="")
        ttk.Label(input_box, text="Video or folder:").grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(input_box, textvariable=self.input_path)
        entry.grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(input_box, text="Browse File", command=self.browse_file).grid(row=0, column=2, padx=3)
        ttk.Button(input_box, text="Browse Folder", command=self.browse_folder).grid(row=0, column=3, padx=3)
        input_box.columnconfigure(1, weight=1)
        paths_box = ttk.LabelFrame(top, text="Output and intermediates", padding=10)
        paths_box.pack(fill="x", pady=(0, 8))
        self.add_path_row(paths_box, 0, "Destination directory", "general.output_dir", directory=True)
        self.add_path_row(paths_box, 1, "Work/intermediate directory", "general.work_dir", directory=True)
        self.run_mode = tk.StringVar(value=self.run_mode_from_config())
        self.get_var("general.overwrite", bool(self.get_value("general.overwrite")), bool_var=True)
        self.get_var("general.resume", bool(self.get_value("general.resume")), bool_var=True)
        row2 = ttk.Frame(paths_box)
        row2.grid(row=2, column=0, columnspan=4, sticky="w", pady=3)
        add_inline_check(row2, "Search folders recursively", "general.recursive", padx=(0, 14))
        ttk.Label(row2, text="Existing outputs:").pack(side="left")
        run_mode_combo = ttk.Combobox(
            row2,
            textvariable=self.run_mode,
            values=["Resume completed stages", "Overwrite existing outputs", "Skip existing outputs"],
            state="readonly",
            width=24,
        )
        run_mode_combo.pack(side="left", padx=(6, 14))
        run_mode_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_run_mode())
        ToolTip(run_mode_combo, TOOLTIPS.get("general.run_mode", ""))
        add_inline_check(row2, "Continue after errors", "general.continue_on_error", padx=(0, 14))
        ttk.Label(row2, text="Batch order:").pack(side="left")
        batch_combo = ttk.Combobox(
            row2,
            textvariable=self.get_var("general.stage_order", self.get_value("general.stage_order")),
            values=["by_file", "by_stage"],
            state="readonly",
            width=12,
        )
        batch_combo.pack(side="left", padx=(6, 0))
        ToolTip(batch_combo, TOOLTIPS.get("general.stage_order", ""))
        row4 = ttk.Frame(paths_box)
        row4.grid(row=3, column=0, columnspan=4, sticky="w", pady=3)
        add_inline_check(row4, "Keep JSON files", "cleanup.keep_json", padx=(0, 14))
        add_inline_check(row4, "Keep translated SRT", "cleanup.keep_srt", padx=(0, 14))
        add_inline_check(row4, "Keep source SRT", "cleanup.keep_source_srt", padx=(0, 14))
        add_inline_check(row4, "Keep work dir", "cleanup.keep_work_dir", padx=(0, 14))
        add_inline_check(row4, "Delete failed work dirs", "cleanup.delete_failed_work_dir", padx=(0, 0))
        lang_phase_box = ttk.LabelFrame(top, text="Languages and main options", padding=10)
        lang_phase_box.pack(fill="x", pady=(0, 8))
        source_values = [x[0] for x in SOURCE_LANGUAGES]
        target_values = [x[0] for x in LANGUAGES]
        self.source_language_display = tk.StringVar(value=self.language_display_from_code(self.get_value("transcription.source_language"), SOURCE_LANGUAGES))
        self.target_language_display = tk.StringVar(value=str(self.get_value("translation.target_language")))
        lang_row1 = ttk.Frame(lang_phase_box)
        lang_row1.pack(fill="x", pady=(0, 4))
        ttk.Label(lang_row1, text="Source language:").pack(side="left")
        source_combo = ttk.Combobox(lang_row1, textvariable=self.source_language_display, values=source_values, state="readonly", width=16)
        source_combo.pack(side="left", padx=(6, 16))
        ToolTip(source_combo, TOOLTIPS["transcription.source_language"])
        ttk.Label(lang_row1, text="Translated language:").pack(side="left")
        target_combo = ttk.Combobox(lang_row1, textvariable=self.target_language_display, values=target_values, width=16)
        target_combo.pack(side="left", padx=(6, 16))
        target_combo.bind("<<ComboboxSelected>>", lambda e: self.update_target_language_code())
        ToolTip(target_combo, TOOLTIPS["translation.target_language"])
        ttk.Label(lang_row1, text="Retranscribe:").pack(side="left")
        retrans_combo = ttk.Combobox(
            lang_row1,
            textvariable=self.get_var("transcription.retranscribe", self.get_value("transcription.retranscribe")),
            values=["gaps_only", "none", "full"],
            state="readonly",
            width=12,
        )
        retrans_combo.pack(side="left", padx=(6, 0))
        ToolTip(retrans_combo, TOOLTIPS.get("transcription.retranscribe", ""))
        lang_row2 = ttk.Frame(lang_phase_box)
        lang_row2.pack(fill="x", pady=2)
        add_inline_check(lang_row2, "Run processing", "processing.enabled")
        add_inline_check(lang_row2, "Mux into MKV", "mux.enabled")
        add_inline_check(lang_row2, "Alignment guard", "translation.alignment_guard")
        add_inline_check(lang_row2, "Review", "review.enabled", padx=(0, 0))
        lang_row3 = ttk.Frame(lang_phase_box)
        lang_row3.pack(fill="x", pady=2)
        add_inline_check(lang_row3, "Native cleanup", "translation.native_cleanup")
        add_inline_check(lang_row3, "Quality pass", "translation.quality_pass")
        add_inline_check(lang_row3, "Suspect retry", "translation.suspect_retry")
        add_inline_check(lang_row3, "Suspect retranscribe", "translation.suspect_retranscribe", padx=(0, 0))
        hint = ttk.Label(lang_phase_box, text="Default profile: gaps-only retranscribe + alignment guard; expensive cleanup/review/retry passes off.", foreground="#555555")
        hint.pack(anchor="w", pady=(5, 0))
        model_box = ttk.LabelFrame(top, text="Models", padding=10)
        model_box.pack(fill="x", pady=(0, 8))
        self.whisper_preset = tk.StringVar()
        self.qwen_preset = tk.StringVar()
        self.whisper_custom_frame = ttk.Frame(model_box)
        self.qwen_custom_frame = ttk.Frame(model_box)
        model_row = ttk.Frame(model_box)
        model_row.pack(fill="x")
        ttk.Label(model_row, text="Whisper model:").pack(side="left")
        whisper_combo = ttk.Combobox(model_row, textvariable=self.whisper_preset, values=list(WHISPER_PRESETS), state="readonly", width=28)
        whisper_combo.pack(side="left", padx=(6, 14))
        whisper_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_whisper_preset())
        ToolTip(whisper_combo, "Choose large-v3 for quality or large-v3-turbo for faster/lighter transcription. Choose Custom to enter a repository manually.")
        ttk.Label(model_row, text="Translation model:").pack(side="left")
        qwen_combo = ttk.Combobox(model_row, textvariable=self.qwen_preset, values=list(QWEN_MODEL_PRESETS), state="readonly", width=30)
        qwen_combo.pack(side="left", padx=(6, 14))
        qwen_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_qwen_preset())
        ToolTip(qwen_combo, "Choose a specific recommended GGUF translation model by approximate VRAM size. Default is the 12 GB Qwen3 14B IQ4_XS preset. Choose Custom to paste a Hugging Face file URL or enter repo/file fields manually.")
        ttk.Button(model_row, text="Show/edit model details on Settings tab", command=self.show_model_settings).pack(side="left")
        self.build_custom_model_fields(model_box)
        action_bar = ttk.Frame(top)
        action_bar.pack(fill="x", pady=(4, 8))
        left_actions = ttk.Frame(action_bar)
        left_actions.pack(side="left")
        self.run_button = tk.Button(
            left_actions,
            text="Run Translation",
            command=self.run_translation,
            bg="#1e9e36",
            fg="white",
            activebackground="#157a29",
            activeforeground="white",
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=4,
            relief="raised",
            borderwidth=2,
        )
        self.run_button.pack(side="left")
        ttk.Button(left_actions, text="Stop", command=self.stop_process).pack(side="left", padx=(8, 0))
        right_actions = ttk.Frame(action_bar)
        right_actions.pack(side="right")
        ttk.Button(right_actions, text="Save Settings", command=self.save_from_gui).pack(side="left", padx=(0, 8))
        ttk.Button(right_actions, text="Open Config Folder", command=self.open_config_folder).pack(side="left")
        term_box = ttk.LabelFrame(self.translation_tab, text="Terminal output", padding=6)
        term_box.pack(fill="both", expand=True)
        progress_row = ttk.Frame(term_box)
        progress_row.pack(fill="x", pady=(0, 6))
        self.phase_status = tk.StringVar(value="Ready")
        self.phase_label = ttk.Label(progress_row, textvariable=self.phase_status, font=("Segoe UI", 10, "bold"))
        self.phase_label.pack(side="left")
        self.phase_bar = ttk.Progressbar(progress_row, mode="determinate", maximum=5, value=0)
        self.phase_bar.pack(side="right", fill="x", expand=True, padx=(12, 0))
        self.terminal = ScrolledText(term_box, height=14, wrap="word", font=("Consolas", 10))
        self.terminal.pack(fill="both", expand=True)
        self.terminal.configure(state="disabled")
    def build_settings_tab(self) -> None:
        outer = ttk.Frame(self.settings_tab)
        outer.pack(fill="both", expand=True)
        scroll = ScrollableFrame(outer)
        scroll.pack(fill="both", expand=True)
        self.settings_canvas = scroll.canvas
        row = 0
        for section in SETTING_ORDER:
            data = DEFAULT_CONFIG.get(section, {})
            lf = ttk.LabelFrame(scroll.inner, text=f"[{section}]", padding=10)
            self.section_frames[section] = lf
            lf.grid(row=row, column=0, sticky="ew", pady=(0, 10))
            lf.columnconfigure(1, weight=1)
            r = 0
            for key, default in data.items():
                path = f"{section}.{key}"
                if path in PRIMARY_KEYS:
                    continue
                self.add_setting_widget(lf, r, section, key, default)
                r += 1
            row += 1
        scroll.inner.columnconfigure(0, weight=1)
        buttons = ttk.Frame(self.settings_tab)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Save Settings", command=self.save_from_gui).pack(side="left")
        ttk.Button(buttons, text="Reload From TOML", command=self.reload_from_disk).pack(side="left", padx=8)
        ttk.Button(buttons, text="Write Fresh Default TOML", command=self.reset_to_defaults).pack(side="right")
    def build_custom_model_fields(self, parent: ttk.LabelFrame) -> None:
        """Create inline fields for custom model selections on the Translation tab."""
        # model_box uses pack for the compact row above, so custom frames must use pack too.
        # Tkinter does not allow mixing grid and pack within the same parent.
        self.whisper_custom_frame.pack(fill="x", pady=(8, 0))
        self.qwen_custom_frame.pack(fill="x", pady=(8, 0))
        self.whisper_custom_frame.columnconfigure(1, weight=1)
        self.whisper_custom_frame.columnconfigure(3, weight=1)
        self.qwen_custom_frame.columnconfigure(1, weight=1)
        self.qwen_custom_frame.columnconfigure(3, weight=1)
        ttk.Label(self.whisper_custom_frame, text="Custom Whisper repo:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.whisper_custom_frame, textvariable=self.get_var("models.whisper_repo", self.get_value("models.whisper_repo"))).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(self.whisper_custom_frame, text="Revision:").grid(row=0, column=2, sticky="w", padx=(12, 6), pady=2)
        ttk.Entry(self.whisper_custom_frame, textvariable=self.get_var("models.whisper_revision", self.get_value("models.whisper_revision")), width=12).grid(row=0, column=3, sticky="ew", pady=2)
        ttk.Label(self.whisper_custom_frame, text="Local subfolder:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.whisper_custom_frame, textvariable=self.get_var("models.whisper_subdir", self.get_value("models.whisper_subdir"))).grid(row=1, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(self.qwen_custom_frame, text="Model URL or repo:").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.qwen_custom_frame, textvariable=self.get_var("models.qwen_repo", self.get_value("models.qwen_repo"))).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(self.qwen_custom_frame, text="Revision:").grid(row=0, column=2, sticky="w", padx=(12, 6), pady=2)
        ttk.Entry(self.qwen_custom_frame, textvariable=self.get_var("models.qwen_revision", self.get_value("models.qwen_revision")), width=12).grid(row=0, column=3, sticky="ew", pady=2)
        ttk.Label(self.qwen_custom_frame, text="Local subfolder:").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.qwen_custom_frame, textvariable=self.get_var("models.qwen_subdir", self.get_value("models.qwen_subdir"))).grid(row=1, column=1, columnspan=3, sticky="ew", pady=2)
        ttk.Label(self.qwen_custom_frame, text="GGUF filename or URL:").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(self.qwen_custom_frame, textvariable=self.get_var("models.qwen_filename", self.get_value("models.qwen_filename"))).grid(row=2, column=1, columnspan=3, sticky="ew", pady=2)
        for child in self.whisper_custom_frame.winfo_children() + self.qwen_custom_frame.winfo_children():
            if isinstance(child, ttk.Entry):
                # These all edit model fields; detailed per-setting help is available on the Settings tab too.
                ToolTip(child, "For Qwen, you may paste a full Hugging Face .gguf URL here; the GUI will split it into repo, revision, and filename when saving.")
        self.update_custom_model_visibility()
    def update_custom_model_visibility(self) -> None:
        whisper_custom = self.whisper_preset.get() == "Custom / manually entered"
        qwen_custom = self.qwen_preset.get() == "Custom / manually entered"
        if whisper_custom:
            self.whisper_custom_frame.pack(fill="x", pady=(8, 0))
        else:
            self.whisper_custom_frame.pack_forget()
        if qwen_custom:
            self.qwen_custom_frame.pack(fill="x", pady=(8, 0))
        else:
            self.qwen_custom_frame.pack_forget()
    def show_model_settings(self) -> None:
        if self.notebook is not None:
            self.notebook.select(self.settings_tab)
        self.after(50, self.scroll_to_model_settings)
    def scroll_to_model_settings(self) -> None:
        if self.settings_canvas is None:
            return
        frame = self.section_frames.get("models")
        if frame is None:
            return
        self.settings_canvas.update_idletasks()
        bbox = self.settings_canvas.bbox("all")
        if not bbox:
            return
        total_height = max(1, bbox[3] - bbox[1])
        y = max(0, frame.winfo_y() - 12)
        self.settings_canvas.yview_moveto(min(1.0, y / total_height))
    def run_mode_from_config(self) -> str:
        overwrite = bool(self.get_value("general.overwrite"))
        resume = bool(self.get_value("general.resume"))
        if overwrite:
            return "Overwrite existing outputs"
        if resume:
            return "Resume completed stages"
        return "Skip existing outputs"
    def apply_run_mode(self) -> None:
        mode = self.run_mode.get()
        overwrite = mode == "Overwrite existing outputs"
        resume = mode == "Resume completed stages"
        self.set_value("general.overwrite", overwrite)
        self.set_value("general.resume", resume)
    def active_phases(self) -> list[tuple[str, str]]:
        phases: list[tuple[str, str]] = [("transcribe", "Transcribing")]
        if bool(self.get_value("processing.enabled")):
            phases.append(("process", "Processing speakers/sentences"))
        native_cleanup = bool(self.get_value("translation.native_cleanup"))
        quality_pass = bool(self.get_value("translation.quality_pass"))
        suspect_retry = bool(self.get_value("translation.suspect_retry"))
        suspect_retranscribe = bool(self.get_value("translation.suspect_retranscribe"))
        translate_bits = []
        if native_cleanup:
            translate_bits.append("native cleanup")
        translate_bits.append("translating")
        if quality_pass:
            translate_bits.append("quality pass")
        if suspect_retry:
            translate_bits.append("suspect retry")
        if suspect_retranscribe:
            translate_bits.append("targeted retranscribe")
        phases.append(("translate", " + ".join(bit[:1].upper() + bit[1:] for bit in translate_bits)))
        if bool(self.get_value("review.enabled")):
            phases.append(("review", "Reviewing consistency"))
        if bool(self.get_value("mux.enabled")):
            phases.append(("mux", "Muxing output"))
        return phases
    def set_phase_status(self, stage: str | None = None, done: bool = False, failed: bool = False) -> None:
        if not hasattr(self, "phase_status"):
            return
        phases = self.active_phases()
        total = len(phases) or 1
        if failed:
            self.phase_status.set("Failed")
            if hasattr(self, "phase_bar"):
                self.phase_bar.configure(maximum=total, value=0)
            return
        if done:
            self.phase_status.set("Complete")
            if hasattr(self, "phase_bar"):
                self.phase_bar.configure(maximum=total, value=total)
            return
        if stage is None:
            self.phase_status.set("Ready")
            if hasattr(self, "phase_bar"):
                self.phase_bar.configure(maximum=total, value=0)
            return
        for i, (key, label) in enumerate(phases, start=1):
            if key == stage:
                self.phase_status.set(f"Phase {i}/{total} in progress: {label}")
                if hasattr(self, "phase_bar"):
                    self.phase_bar.configure(maximum=total, value=i - 0.5)
                return
        self.phase_status.set("Running")
    def update_phase_from_output(self, text: str) -> None:
        lower = text.lower()
        if "[transcribe]" in lower or "transcribing extracted audio" in lower or "loading whisper" in lower:
            self.set_phase_status("transcribe")
        elif "[process]" in lower or "process.py build" in lower or "running speaker diarization" in lower or "extracting mono 16 khz audio for diarization" in lower:
            self.set_phase_status("process")
        elif "[translate]" in lower or "translate.py build" in lower or "translating " in lower or "translation batch" in lower or "quality pass" in lower or "native cleanup" in lower:
            self.set_phase_status("translate")
        elif "[review]" in lower or "review.py build" in lower or "reviewing " in lower or "review batch" in lower or "review glossary" in lower:
            self.set_phase_status("review")
        elif "[mux]" in lower or "muxing" in lower or "mkvmerge" in lower:
            self.set_phase_status("mux")
        if "yaast finished with exit code 0" in lower:
            self.set_phase_status(done=True)
        elif "yaast finished with exit code" in lower or "failed" in lower and "yaast finished" in lower:
            self.set_phase_status(failed=True)
    def add_path_row(self, parent: ttk.Frame, row: int, label: str, path: str, directory: bool = False) -> None:
        section, key = path.split(".", 1)
        var = self.get_var(path, self.get_value(path))
        ttk.Label(parent, text=label + ":").grid(row=row, column=0, sticky="w", pady=3)
        entry = ttk.Entry(parent, textvariable=var)
        entry.grid(row=row, column=1, columnspan=3, sticky="ew", padx=6, pady=3)
        parent.columnconfigure(1, weight=1)
        btn = ttk.Button(parent, text="Browse", command=lambda: self.browse_for_var(var, directory))
        btn.grid(row=row, column=4, padx=3, pady=3)
        ToolTip(entry, TOOLTIPS.get(path, ""))
        ToolTip(btn, TOOLTIPS.get(path, ""))
    def add_check(self, parent: ttk.Frame, row: int, col: int, label: str, path: str) -> None:
        var = self.get_var(path, bool(self.get_value(path)), bool_var=True)
        cb = ttk.Checkbutton(parent, text=label, variable=var)
        cb.grid(row=row, column=col, sticky="w", padx=(0, 16), pady=3)
        ToolTip(cb, TOOLTIPS.get(path, ""))
    def add_combo(self, parent: ttk.Frame, row: int, col: int, label: str, path: str, values: list[str], width: int = 18) -> None:
        var = self.get_var(path, self.get_value(path))
        ttk.Label(parent, text=label + ":").grid(row=row, column=col, sticky="w", pady=3)
        combo = ttk.Combobox(parent, textvariable=var, values=values, width=width)
        combo.grid(row=row, column=col + 1, sticky="w", padx=(6, 18), pady=3)
        ToolTip(combo, TOOLTIPS.get(path, ""))
    def add_setting_widget(self, parent: ttk.Frame, row: int, section: str, key: str, default: Any) -> None:
        path = f"{section}.{key}"
        label = ttk.Label(parent, text=key)
        label.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ToolTip(label, TOOLTIPS.get(path, ""))
        value = self.get_value(path)
        if isinstance(default, bool):
            var = self.get_var(path, bool(value), bool_var=True)
            widget = ttk.Checkbutton(parent, variable=var)
            widget.grid(row=row, column=1, sticky="w", pady=3)
        elif isinstance(default, list):
            var = self.get_var(path, "\n".join(str(x) for x in (value or [])))
            frame = ttk.Frame(parent)
            frame.grid(row=row, column=1, sticky="nsew", pady=3)
            frame.columnconfigure(0, weight=1)
            widget = tk.Text(frame, height=4, width=60, wrap="none")
            widget.insert("1.0", var.get())
            yscroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
            xscroll = ttk.Scrollbar(frame, orient="horizontal", command=widget.xview)
            widget.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
            widget.grid(row=0, column=0, sticky="nsew")
            yscroll.grid(row=0, column=1, sticky="ns")
            xscroll.grid(row=1, column=0, sticky="ew")
            self.text_widgets[path] = widget
            widget.bind("<FocusOut>", lambda e, p=path, w=widget: self.vars[p].set(w.get("1.0", "end").strip()))
        else:
            var = self.get_var(path, "" if value is None else str(value))
            widget = ttk.Entry(parent, textvariable=var)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
        ToolTip(widget, TOOLTIPS.get(path, ""))
    def get_var(self, path: str, value: Any, bool_var: bool = False) -> tk.Variable:
        if path in self.vars:
            return self.vars[path]
        if bool_var:
            var: tk.Variable = tk.BooleanVar(value=bool(value))
        else:
            var = tk.StringVar(value="" if value is None else str(value))
        self.vars[path] = var
        return var
    def get_value(self, path: str) -> Any:
        section, key = path.split(".", 1)
        return self.config.get(section, {}).get(key, DEFAULT_CONFIG.get(section, {}).get(key))
    def set_value(self, path: str, value: Any) -> None:
        section, key = path.split(".", 1)
        self.config.setdefault(section, {})[key] = value
        if path in self.vars:
            var = self.vars[path]
            if isinstance(var, tk.BooleanVar):
                var.set(bool(value))
            else:
                var.set("" if value is None else str(value))
    def browse_file(self) -> None:
        filetypes = [("Video files", " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)), ("All files", "*.*")]
        path = filedialog.askopenfilename(title="Select video", filetypes=filetypes)
        if path:
            self.input_path.set(path)
    def browse_folder(self) -> None:
        path = filedialog.askdirectory(title="Select folder of videos")
        if path:
            self.input_path.set(path)
    def browse_for_var(self, var: tk.Variable, directory: bool) -> None:
        if directory:
            path = filedialog.askdirectory(title="Select folder")
        else:
            path = filedialog.askopenfilename(title="Select file")
        if path:
            var.set(path)
    def language_display_from_code(self, code: Any, table: list[tuple[str, str]]) -> str:
        code = str(code or "auto")
        for name, value in table:
            if value == code or name.lower() == code.lower():
                return name
        return code
    def update_target_language_code(self) -> None:
        name = self.target_language_display.get().strip() or "English"
        code = next((c for n, c in LANGUAGES if n.lower() == name.lower()), "eng")
        self.set_value("translation.target_language", name)
        self.set_value("translation.target_language_code", code)
        self.set_value("mux.language", code)
        if code == "eng" and str(self.get_value("mux.track_name")).startswith("Eng"):
            self.set_value("mux.track_name", "Eng (AI)")
    @staticmethod
    def parse_hf_model_file_url(value: str) -> tuple[str, str, str] | None:
        """Return (repo_id, revision, filename) for a Hugging Face .gguf file URL."""
        text = str(value or "").strip()
        if not text or "://" not in text:
            return None
        parsed = urlparse(text)
        host = parsed.netloc.lower()
        if host not in {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}:
            return None
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        marker_index = None
        for marker in ("blob", "resolve", "raw"):
            if marker in parts:
                marker_index = parts.index(marker)
                break
        if marker_index is None or marker_index < 2 or marker_index + 2 >= len(parts):
            return None
        repo_id = "/".join(parts[:marker_index])
        revision = parts[marker_index + 1] or "main"
        filename = "/".join(parts[marker_index + 2:])
        if not repo_id or not filename.lower().endswith(".gguf"):
            return None
        return repo_id, revision, filename
    def normalize_custom_qwen_url_fields(self) -> None:
        """If a custom Qwen field contains a full HF URL, split it into TOML fields."""
        # The filename URL wins if both fields contain URLs.
        for path in ("models.qwen_repo", "models.qwen_filename"):
            parsed = self.parse_hf_model_file_url(str(self.get_value(path)))
            if parsed is None:
                continue
            repo_id, revision, filename = parsed
            self.set_value("models.qwen_repo", repo_id)
            self.set_value("models.qwen_revision", revision)
            self.set_value("models.qwen_filename", filename)
            current_subdir = str(self.get_value("models.qwen_subdir", "")).strip()
            if not current_subdir or current_subdir in {"qwen3-14b-iq4-xs", "qwen3-8b", "qwen3-4b"}:
                safe = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename).stem).strip("-._").lower()
                if safe:
                    self.set_value("models.qwen_subdir", safe)
    def populate_model_preset_vars(self) -> None:
        whisper_repo = str(self.get_value("models.whisper_repo"))
        for name, data in WHISPER_PRESETS.items():
            if data.get("whisper_repo") == whisper_repo:
                self.whisper_preset.set(name)
                break
        else:
            self.whisper_preset.set("Custom / manually entered")
        qwen_repo = str(self.get_value("models.qwen_repo"))
        qwen_filename = str(self.get_value("models.qwen_filename"))
        for name, data in QWEN_MODEL_PRESETS.items():
            if data.get("qwen_repo") == qwen_repo and data.get("qwen_filename") == qwen_filename:
                self.qwen_preset.set(name)
                break
        else:
            self.qwen_preset.set("Custom / manually entered")
        if hasattr(self, "whisper_custom_frame"):
            self.update_custom_model_visibility()
    def apply_whisper_preset(self) -> None:
        data = WHISPER_PRESETS.get(self.whisper_preset.get(), {})
        for key, value in data.items():
            self.set_value(f"models.{key}", value)
        self.update_custom_model_visibility()
    def apply_qwen_preset(self) -> None:
        data = QWEN_MODEL_PRESETS.get(self.qwen_preset.get(), {})
        for key, value in data.items():
            self.set_value(f"models.{key}", value)
        self.update_custom_model_visibility()
    def collect_gui_values(self) -> dict[str, Any]:
        self.normalize_custom_qwen_url_fields()
        if hasattr(self, "run_mode"):
            self.apply_run_mode()
        for path, widget in self.text_widgets.items():
            if path in self.vars:
                self.vars[path].set(widget.get("1.0", "end").strip())
        self.update_target_language_code()
        source_name = self.source_language_display.get().strip() or "auto"
        source_code = next((c for n, c in SOURCE_LANGUAGES if n.lower() == source_name.lower()), source_name)
        self.set_value("transcription.source_language", source_code)
        config = deep_copy(self.config)
        for section, defaults in DEFAULT_CONFIG.items():
            for key, default in defaults.items():
                path = f"{section}.{key}"
                if path not in self.vars:
                    continue
                raw = self.vars[path].get()
                value = coerce_value(raw, default)
                config.setdefault(section, {})[key] = value
        return config
    def save_from_gui(self) -> None:
        self.config = self.collect_gui_values()
        try:
            self.save_config_dict(self.config)
            self.append_terminal(f"Saved settings to {self.config_path}\n")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
    def save_config_dict(self, config: dict[str, Any]) -> None:
        text = dump_toml(config)
        self.config_path.write_text(text, encoding="utf-8")
    def reload_from_disk(self) -> None:
        self.config = self.load_config()
        for path, var in self.vars.items():
            value = self.get_value(path)
            if isinstance(var, tk.BooleanVar):
                var.set(bool(value))
            else:
                default = get_default(path)
                if isinstance(default, list):
                    var.set("\n".join(str(x) for x in (value or [])))
                else:
                    var.set("" if value is None else str(value))
        for path, widget in self.text_widgets.items():
            widget.delete("1.0", "end")
            widget.insert("1.0", self.vars[path].get())
        self.source_language_display.set(self.language_display_from_code(self.get_value("transcription.source_language"), SOURCE_LANGUAGES))
        self.target_language_display.set(str(self.get_value("translation.target_language")))
        self.populate_model_preset_vars()
        self.update_custom_model_visibility()
        if hasattr(self, "run_mode"):
            self.run_mode.set(self.run_mode_from_config())
        self.set_phase_status()
        self.append_terminal("Reloaded settings from TOML.\n")
    def reset_to_defaults(self) -> None:
        if not messagebox.askyesno("Write defaults", "Replace the current TOML with built-in YAAST defaults?"):
            return
        self.config = deep_copy(DEFAULT_CONFIG)
        self.save_config_dict(self.config)
        self.reload_from_disk()
    def run_translation(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showinfo("Already running", "A YAAST job is already running.")
            return
        input_path = self.input_path.get().strip()
        if not input_path:
            messagebox.showwarning("No input selected", "Select a video file or a folder of videos first.")
            return
        if not Path(input_path).exists():
            messagebox.showerror("Input not found", input_path)
            return
        self.save_from_gui()
        if not self.engine_path.exists():
            messagebox.showerror(
                "Engine not found",
                f"Could not find {ENGINE_SCRIPT} beside the GUI.\nExpected: {self.engine_path}",
            )
            return
        cmd = [sys.executable, str(self.engine_path), input_path, "--config", str(self.config_path)]
        self.append_terminal("\n" + "=" * 80 + "\n")
        self.append_terminal("Running: " + " ".join(quote_arg(x) for x in cmd) + "\n")
        self.append_terminal("=" * 80 + "\n")
        self.set_phase_status()
        thread = threading.Thread(target=self.run_process_thread, args=(cmd,), daemon=True)
        thread.start()
    def run_process_thread(self, cmd: list[str]) -> None:
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.base_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self.output_queue.put(line)
            rc = self.proc.wait()
            self.output_queue.put(f"\nYAAST finished with exit code {rc}.\n")
        except Exception as exc:
            self.output_queue.put(f"\nGUI failed to start YAAST: {exc}\n")
        finally:
            self.proc = None
    def stop_process(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if messagebox.askyesno("Stop YAAST", "Terminate the running YAAST process?"):
            self.proc.terminate()
            self.append_terminal("\nRequested process termination.\n")
    def drain_output_queue(self) -> None:
        try:
            while True:
                self.append_terminal(self.output_queue.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self.drain_output_queue)
    def append_terminal(self, text: str) -> None:
        if not hasattr(self, "terminal"):
            return
        self.update_phase_from_output(text)
        self.terminal.configure(state="normal")
        self.terminal.insert("end", text)
        self.terminal.see("end")
        self.terminal.configure(state="disabled")
    def open_config_folder(self) -> None:
        path = str(self.base_dir)
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
def deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: deep_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [deep_copy(v) for v in value]
    return value
def merge_dict(base: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_dict(base[key], value)
        else:
            base[key] = value
def get_default(path: str) -> Any:
    section, key = path.split(".", 1)
    return DEFAULT_CONFIG.get(section, {}).get(key)
def coerce_value(raw: Any, default: Any) -> Any:
    if isinstance(default, bool):
        return bool(raw)
    if isinstance(default, int) and not isinstance(default, bool):
        s = str(raw).strip()
        if s == "" and default is None:
            return None
        return int(s or 0)
    if isinstance(default, float):
        s = str(raw).strip()
        return float(s or 0.0)
    if isinstance(default, list):
        if isinstance(raw, list):
            return raw
        return [line.strip() for line in str(raw).splitlines() if line.strip()]
    if default is None:
        s = str(raw).strip()
        if s == "":
            return None
        try:
            return int(s)
        except ValueError:
            try:
                return float(s)
            except ValueError:
                return s
    return str(raw)
def dump_toml(config: dict[str, Any]) -> str:
    lines: list[str] = [
        "# YAAST configuration",
        "# Yet Another Automated Subtitling Tool",
        "# Command-line arguments override values in this file.",
        "",
    ]
    for section in SETTING_ORDER:
        data = config.get(section, {})
        lines.append(f"[{section}]")
        for key, value in data.items():
            if value is None:
                lines.append(f"# {key} = ")
            else:
                lines.extend(format_toml_key_value(key, value))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
def format_toml_key_value(key: str, value: Any) -> list[str]:
    if isinstance(value, list):
        if not value:
            return [f"{key} = []"]
        lines = [f"{key} = ["]
        for item in value:
            lines.append(f"    {toml_value(item)},")
        lines.append("]")
        return lines
    return [f"{key} = {toml_value(value)}"]
def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if value is None:
        return '""'
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'
def quote_arg(arg: str) -> str:
    if any(ch.isspace() for ch in arg):
        return f'"{arg}"'
    return arg
def main() -> int:
    app = YAASTGui()
    app.mainloop()
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
