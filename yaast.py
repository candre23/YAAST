#!/usr/bin/env python3
"""
YAAST orchestration layer.

This script handles:
- command-line and TOML configuration
- single-file and directory batch processing
- input discovery and output naming
- local model storage and automatic model downloads
- transcription/processing/translation quality/review stage orchestration
- checkpoint/resume behavior
- MKV soft-subtitle muxing with mkvmerge
- cleanup of JSON, SRT, and temporary working files
- batch logging and summaries

The AI work itself is delegated to:
    transcribe.py
    process.py
    translate.py
    review.py

Expected module interfaces
--------------------------

transcribe.py must provide:

    def transcribe_media(
        media_path: pathlib.Path,
        json_path: pathlib.Path,
        work_dir: pathlib.Path,
        model_path: pathlib.Path,
        settings: dict,
    ) -> pathlib.Path | str | None:
        ...

translate.py must provide:

    def translate_subtitles(
        json_path: pathlib.Path,
        srt_path: pathlib.Path,
        model_path: pathlib.Path,
        settings: dict,
    ) -> pathlib.Path | str | None:
        ...

review.py must provide:

    def review_subtitles(
        json_path: pathlib.Path,
        srt_path: pathlib.Path,
        model_path: pathlib.Path,
        settings: dict,
    ) -> pathlib.Path | str | None:
        ...

Each function should raise an exception on failure. Returning None is treated as
success when the expected output file exists.

Python 3.11+ is recommended. Python 3.10 can be used if the `tomli` package is
installed.
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from urllib.parse import unquote, urlparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


APP_NAME = "YAAST"
APP_VERSION = "1.4.6"

VIDEO_EXTENSIONS = {
    ".mkv",
    ".mp4",
    ".m4v",
    ".mov",
    ".avi",
    ".webm",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m2ts",
    ".mts",
}

DEFAULT_CONFIG: dict[str, Any] = {'general': {'output_dir': './out',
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


CONFIG_TEMPLATE = r'''# YAAST configuration
#
# Command-line arguments override values in this file.
# Paths may be absolute or relative to the current working directory.
#
# Default profile: Qwen3 14B IQ4_XS, safe gaps-only retranscription, source/translation
# alignment guard enabled, and the expensive optional cleanup/review passes disabled.

[general]
# Default output and temporary folders are relative to the YAAST working directory.
output_dir = "./out"
work_dir = "./temp"

recursive = false
overwrite = false
resume = true
continue_on_error = true
natural_sort = true
skip_samples = true
output_suffix = ".yaast"
source_srt_suffix = ".source"
translated_srt_suffix = ""
write_source_srt = false
log_level = "INFO"
log_file = ""

# "by_file" finishes each file before starting the next.
# "by_stage" completes each stage for the whole batch before moving to the next stage.
stage_order = "by_file"

sample_name_patterns = [
    '(^|[._ -])sample([._ -]|$)',
    '(^|[._ -])trailer([._ -]|$)',
]

video_extensions = [
    ".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm",
    ".wmv", ".mpg", ".mpeg", ".ts", ".m2ts", ".mts",
]

# Release PyTorch/CUDA caches after GPU-heavy stages before the next model loads.
release_gpu_memory_between_stages = true
torch_cuda_empty_cache = true

# Windows-only: ask the OS to trim this process's working set after each stage.
trim_process_working_set = true

[models]
root_dir = "./models"
auto_download = true
huggingface_token = ""

whisper_repo = "Systran/faster-whisper-large-v3"
whisper_revision = "main"
whisper_subdir = "whisper-large-v3"

# Default Qwen model: Qwen3 14B IQ4_XS GGUF from bartowski.
# This is slower than 8B but substantially better on tricky subtitle lines.
qwen_repo = "bartowski/Qwen_Qwen3-14B-GGUF"
qwen_revision = "main"
qwen_filename = "Qwen_Qwen3-14B-IQ4_XS.gguf"
qwen_subdir = "qwen3-14b-iq4-xs"

# Terminal heartbeat for large Hugging Face model downloads.
download_progress_interval_seconds = 10

[transcription]
source_language = "auto"
audio_track = "auto"
device = "cuda"
device_index = 0
compute_type = "float16"
beam_size = 5
best_of = 5
temperature = 0.0
vad_filter = false
vad_min_silence_ms = 500
word_timestamps = true
condition_on_previous_text = false
initial_prompt = ""
ffmpeg_path = "./utils/ffmpeg.exe"
ffprobe_path = "./utils/ffprobe.exe"
audio_sample_rate = 16000
audio_channels = 1

# Retranscription can recover dialogue missed due to Whisper window/timestamp behavior.
# none = one pass only.
# gaps_only = production/default: retry only long missing-dialogue gaps.
# full = experimental/debug only; it may improve one area while damaging others.
retranscribe = "gaps_only"

# Gap rescue thresholds.
rescue_gap_min_seconds = 6.0
rescue_gap_max_seconds = 30.0
rescue_min_chars = 2
rescue_max_no_speech_prob = 0.70
rescue_min_avg_logprob = -1.25
rescue_vad_filter = false
rescue_temperature = "0.0"
rescue_beam_size = 5
rescue_best_of = 5

# Safe gap rescue windows. Keep local context capped so neighboring dialogue or songs
# do not contaminate the rescued gap.
rescue_context_seconds = 10.0
rescue_max_context_seconds = 2.0
rescue_allow_wide_context = false
rescue_window_seconds = 12.0
rescue_window_overlap_seconds = 3.0

# Whole-gap fallback is used as an additional candidate source, then overlap-deduped.
rescue_whole_gap_fallback = true
rescue_fallback_context_seconds = 10.0
rescue_fallback_max_window_seconds = 45.0

# Full retranscribe mode settings. Full mode is experimental.
retranscribe_window_seconds = 30.0
retranscribe_shift_seconds = 15.0

[processing]
enabled = true
diarization_enabled = true
diarization_model = "DroolingPanda/speaker-diarization-community-1"
diarization_device = "cuda"

# Leave these commented unless the approximate speaker count is known.
# min_speakers = 2
# max_speakers = 8

# Leave blank to store the diarization model under models.root_dir using the repository name.
diarization_model_dir = ""

sentence_pause = 0.65
hard_pause = 1.2
merge_gap = 0.35
max_chars_total = 84
max_duration = 7.0
min_duration = 0.8
min_gap = 0.08
preserve_complete_sentences = true
orphan_confidence_threshold = 0.20
orphan_gap_threshold = 3.0

# Preserve raw Whisper utterance boundaries when there is a meaningful pause.
raw_boundary_split_gap = 0.50
raw_boundary_min_chars = 4

# Split short reaction phrases that Whisper sometimes glues onto the previous line.
reaction_phrase_split = true
reaction_phrase_min_prefix_chars = 6
reaction_phrase_min_gap = 0.08

[translation]
target_language = "English"
target_language_code = "eng"
source_language_name = ""
context_before = 8
context_after = 4
batch_size = 24

# Require Qwen to echo source text and cap first-pass batch size when enabled.
# This prevents shifted batch output after songs, gaps, or short interjections.
alignment_guard = true
alignment_guard_batch_size = 12

max_retries = 3
temperature = 0.15
top_p = 0.9
top_k = 40
repeat_penalty = 1.05
max_tokens = 4096
context_size = 8192
parallel_batches = 2
server_path = "./utils/llama-server.exe"
n_batch = 1024
n_ubatch = 512
flash_attention = true
gpu_layers = -1
threads = 0
batch_threads = 0
seed = -1
disable_thinking = true
preserve_honorifics = true
preserve_names = true
translation_notes = ""
glossary_file = ""
request_timeout = 900.0
untranslated_placeholder = "[untranslated]"
skip_pathological_source = true

# Include ASR confidence hints in the translation prompt.
asr_confidence_hints = true
asr_low_confidence_threshold = 0.62
asr_very_low_confidence_threshold = 0.35
asr_hint_max_words = 8

# Native/source-language cleanup before translation. Disabled by default for Qwen3 14B
# because it was expensive and rarely changed full-episode output.
native_cleanup = false
native_cleanup_mode = "targeted_asr"
native_cleanup_min_confidence = 0.75
native_cleanup_corrections_file = ""
native_cleanup_batch_size = 24
native_cleanup_context_before = 8
native_cleanup_context_after = 4
native_cleanup_max_retries = 2
native_cleanup_temperature = 0.0
native_cleanup_top_p = 0.9
native_cleanup_top_k = 40
native_cleanup_repeat_penalty = 1.05
native_cleanup_max_tokens = 0
native_cleanup_fail_open = true
native_cleanup_notes = ""

# Second-pass translation quality refinement. Disabled by default for Qwen3 14B.
quality_pass = false
quality_batch_size = 24
quality_context_before = 8
quality_context_after = 4
quality_max_retries = 2
quality_temperature = 0.0
quality_top_p = 0.9
quality_top_k = 40
quality_repeat_penalty = 1.05
quality_max_tokens = 0
quality_fail_open = true

# Suspect retry / second translation pass. Disabled by default; useful only for
# slow maximum-quality testing on especially troublesome clips.
suspect_retry = false
suspect_retry_max_lines = 20
suspect_retry_force_priority = 10
suspect_retry_batch_size = 6
suspect_retry_context_before = 8
suspect_retry_context_after = 6
suspect_retry_max_retries = 2
suspect_retry_temperature = 0.0
suspect_retry_top_p = 0.9
suspect_retry_top_k = 40
suspect_retry_repeat_penalty = 1.05
suspect_retry_max_tokens = 0
suspect_retry_fail_open = true
suspect_retry_single_line_fallback = true
suspect_retry_audit_raw_responses = true

# Optional audio-window retranscription for suspect lines during translation.
# Disabled by default because normal gaps_only transcription now handles the main need.
suspect_retranscribe = false
suspect_retranscribe_model_path = ""
suspect_retranscribe_ffmpeg_path = ""
suspect_retranscribe_sample_rate = 16000
suspect_retranscribe_audio_channels = 1
suspect_retranscribe_device = ""
suspect_retranscribe_compute_type = ""
suspect_retranscribe_device_index = 0
suspect_retranscribe_language = ""
suspect_retranscribe_cpu_threads = 0
suspect_retranscribe_beam_sizes = "5,8"
suspect_retranscribe_temperatures = "0.0,0.2"
suspect_retranscribe_vad_filter = "false"
suspect_retranscribe_context_prompt = true
suspect_retranscribe_max_variants = 6
suspect_retranscribe_best_of = 5
suspect_retranscribe_min_priority = 10
suspect_retranscribe_max_lines = 8
suspect_retranscribe_padding_seconds = 0.75
suspect_retranscribe_max_window_seconds = 8.0

# Optional Qwen-generated plausible ASR alternatives for suspicious lines.
# Disabled by default; mostly useful for debugging bad Whisper lines.
suspect_alternative_generation = false
suspect_alternative_min_priority = 10
suspect_alternative_max_lines = 8
suspect_alternative_batch_size = 4
suspect_alternative_context_before = 8
suspect_alternative_context_after = 8
suspect_alternative_per_line = 4
suspect_alternative_temperature = 0.2
suspect_alternative_top_p = 0.9
suspect_alternative_top_k = 40
suspect_alternative_repeat_penalty = 1.05
suspect_alternative_max_tokens = 0
suspect_alternative_max_retries = 2
suspect_alternative_audit_raw_responses = true
suspect_alternative_notes = ""

[review]
# Disabled by default. The review pass can help with name consistency, but it also
# introduced occasional meaning regressions. Prefer an explicit glossary_file instead.
enabled = false
parallel_batches = 2
batch_size = 40
glossary_batch_size = 120
glossary_overlap = 20
context_before = 12
context_after = 12
glossary_min_confidence = 0.88
glossary_apply_min_confidence = 0.90
glossary_min_variant_chars = 4
patch_min_confidence = 0.90
preserve_honorifics = true
preserve_titles = true
glossary_max_tokens = 768
glossary_retries = 2
review_max_tokens = 1536
review_retries = 2

[subtitles]
max_lines = 2
max_chars_per_line = 42
max_chars_total = 84
preferred_chars_per_second = 17.0
max_chars_per_second = 20.0
min_duration = 1.0
max_duration = 7.0
min_gap = 0.08
sentence_pause = 0.65
hard_pause = 1.2
balance_lines = true
allow_post_translation_resegment = true
encoding = "utf-8-sig"
filter_hallucinations = true
hallucination_consecutive_repeat_count = 3
hallucination_min_repetition_length = 12
hallucination_max_unique_ratio = 0.25
hallucination_min_repeated_ratio = 0.75
hallucination_max_source_cps = 35.0
hallucination_extreme_source_cps = 60.0
hallucination_max_unit_length = 4
hallucination_min_same_char_run = 10
hallucination_low_probability = 0.35

[mux]
enabled = true
mkvmerge_path = "./utils/mkvmerge.exe"
track_name = "Eng (AI)"
language = "eng"
default_track = false
forced_track = false
hearing_impaired = false
output_extension = ".mkv"
copy_existing_attachments = true
copy_existing_chapters = true
copy_existing_tags = true

[cleanup]
keep_json = true
keep_srt = true
keep_source_srt = false
keep_work_dir = false
delete_failed_work_dir = false
'''


@dataclass
class JobPaths:
    source: Path
    output_dir: Path
    work_dir: Path
    json_path: Path
    processed_json_path: Path
    source_srt_path: Path
    translated_srt_path: Path
    muxed_path: Path
    status_path: Path
    log_path: Path


@dataclass
class JobResult:
    source: Path
    success: bool
    stage: str
    message: str = ""
    elapsed_seconds: float = 0.0
    outputs: list[Path] = field(default_factory=list)


class YaastError(RuntimeError):
    pass


class DependencyError(YaastError):
    pass


class StageError(YaastError):
    pass


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def set_nested(config: dict[str, Any], section: str, key: str, value: Any) -> None:
    if value is None:
        return
    config.setdefault(section, {})[key] = value


def expand_path(value: str | os.PathLike[str], base_dir: Path | None = None) -> Path:
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def read_toml(path: Path) -> dict[str, Any]:
    if tomllib is None:
        raise DependencyError(
            "TOML support requires Python 3.11+ or the 'tomli' package."
        )
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as exc:
        raise YaastError(f"Config file not found: {path}") from exc
    except Exception as exc:
        raise YaastError(f"Could not read config file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise YaastError(f"Config file does not contain a TOML table: {path}")
    return data


def write_config_template(path: Path, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise YaastError(
            f"Config file already exists: {path}. Use --overwrite-config to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CONFIG_TEMPLATE, encoding="utf-8")


def natural_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name.casefold())
    return [int(part) if part.isdigit() else part for part in parts]


def normalize_extensions(values: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for value in values:
        value = str(value).strip().lower()
        if not value:
            continue
        if not value.startswith("."):
            value = "." + value
        result.add(value)
    return result


def is_probably_sample(path: Path, patterns: Sequence[str]) -> bool:
    name = path.stem.casefold()
    for pattern in patterns:
        try:
            if re.search(pattern, name, flags=re.IGNORECASE):
                return True
        except re.error as exc:
            raise YaastError(f"Invalid sample_name_patterns regex {pattern!r}: {exc}")
    return False


def discover_media(
    inputs: Sequence[str],
    recursive: bool,
    extensions: set[str],
    skip_samples: bool,
    sample_patterns: Sequence[str],
    natural_sort: bool,
) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        candidate = expand_path(raw)
        if not candidate.exists():
            logging.warning("Input does not exist and will be skipped: %s", candidate)
            continue

        if candidate.is_file():
            files = [candidate]
        else:
            iterator = candidate.rglob("*") if recursive else candidate.glob("*")
            files = [item for item in iterator if item.is_file()]

        for item in files:
            resolved = item.resolve()
            if resolved.suffix.lower() not in extensions:
                continue
            if skip_samples and is_probably_sample(resolved, sample_patterns):
                logging.info("Skipping probable sample/trailer: %s", resolved)
                continue
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)

    found.sort(key=natural_key if natural_sort else lambda p: str(p).casefold())
    return found


def sanitize_filename_component(text: str) -> str:
    text = text.strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .") or "subtitle"


def build_job_paths(source: Path, config: Mapping[str, Any]) -> JobPaths:
    general = config["general"]
    translation = config["translation"]
    mux = config["mux"]

    configured_output = str(general.get("output_dir", "")).strip()
    output_dir = (
        expand_path(configured_output)
        if configured_output
        else source.parent.resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    target_code = sanitize_filename_component(
        str(translation.get("target_language_code", "eng"))
    )
    stem = source.stem
    translated_suffix = str(general.get("translated_srt_suffix", ""))
    source_suffix = str(general.get("source_srt_suffix", ".source"))
    output_suffix = str(general.get("output_suffix", ".yaast"))
    output_extension = str(mux.get("output_extension", ".mkv"))
    if not output_extension.startswith("."):
        output_extension = "." + output_extension

    translated_srt_name = f"{stem}{translated_suffix}.{target_code}.srt"
    source_language = str(config["transcription"].get("source_language", "auto"))
    source_code = "source" if source_language == "auto" else source_language
    source_srt_name = f"{stem}{source_suffix}.{source_code}.srt"
    muxed_name = f"{stem}{output_suffix}{output_extension}"

    configured_work = str(general.get("work_dir", "")).strip()
    if configured_work:
        work_root = expand_path(configured_work)
        unique = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem)
        work_dir = work_root / unique
    else:
        work_dir = output_dir / ".yaast-work" / source.stem

    json_path = output_dir / f"{stem}.yaast.json"
    processed_json_path = output_dir / f"{stem}.processed.yaast.json"
    source_srt_path = output_dir / source_srt_name
    translated_srt_path = output_dir / translated_srt_name
    muxed_path = output_dir / muxed_name
    status_path = work_dir / "status.json"
    log_path = work_dir / "job.log"

    return JobPaths(
        source=source,
        output_dir=output_dir,
        work_dir=work_dir,
        json_path=json_path,
        processed_json_path=processed_json_path,
        source_srt_path=source_srt_path,
        translated_srt_path=translated_srt_path,
        muxed_path=muxed_path,
        status_path=status_path,
        log_path=log_path,
    )


def load_status(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        logging.warning("Ignoring unreadable status file: %s", path)
        return {}


def save_status(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp_path.replace(path)


def update_status(paths: JobPaths, stage: str, success: bool, message: str = "") -> None:
    status = load_status(paths.status_path)
    status.update(
        {
            "source": str(paths.source),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "last_stage": stage,
            "success": success,
            "message": message,
        }
    )
    stages = status.setdefault("stages", {})
    stages[stage] = {
        "success": success,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "message": message,
    }
    save_status(paths.status_path, status)


def stage_succeeded(paths: JobPaths, stage: str) -> bool:
    status = load_status(paths.status_path)
    info = status.get("stages", {}).get(stage, {})
    if not info.get("success"):
        return False

    if stage == "transcribe":
        return paths.json_path.exists() and paths.json_path.stat().st_size > 0
    if stage == "process":
        return paths.processed_json_path.exists() and paths.processed_json_path.stat().st_size > 0
    if stage == "translate":
        return paths.translated_srt_path.exists() and paths.translated_srt_path.stat().st_size > 0
    if stage == "review":
        if not (paths.translated_srt_path.exists() and paths.translated_srt_path.stat().st_size > 0):
            return False
        if not paths.processed_json_path.exists():
            return False
        try:
            payload = json.loads(paths.processed_json_path.read_text(encoding="utf-8-sig"))
            return isinstance(payload.get("review"), dict)
        except Exception:
            return False
    if stage == "mux":
        return paths.muxed_path.exists() and paths.muxed_path.stat().st_size > 0
    return False


def resolve_executable(value: str, name: str) -> str:
    expanded = os.path.expandvars(os.path.expanduser(value))
    candidate = Path(expanded)
    if candidate.parent != Path(".") or candidate.is_absolute():
        if candidate.exists():
            return str(candidate.resolve())
        raise DependencyError(f"{name} was not found at configured path: {candidate}")

    resolved = shutil.which(expanded)
    if not resolved:
        raise DependencyError(
            f"{name} executable was not found. Install it or set its full path in the config."
        )
    return resolved


def run_command(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    capture: bool = False,
    allowed_returncodes: Sequence[int] = (0,),
) -> subprocess.CompletedProcess[str]:
    logging.debug("Running command: %s", subprocess.list2cmdline(list(command)))
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd) if cwd else None,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
    except FileNotFoundError as exc:
        raise DependencyError(f"Executable not found: {command[0]}") from exc

    if completed.returncode not in set(allowed_returncodes):
        details = ""
        if completed.stdout:
            details += f"\nstdout:\n{completed.stdout.strip()}"
        if completed.stderr:
            details += f"\nstderr:\n{completed.stderr.strip()}"
        raise StageError(
            f"Command failed with exit code {completed.returncode}: "
            f"{subprocess.list2cmdline(list(command))}{details}"
        )

    return completed


class ModelManager:
    def __init__(self, config: Mapping[str, Any]):
        self.config = config
        model_cfg = config["models"]
        self.root = expand_path(str(model_cfg["root_dir"]))
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def whisper_dir(self) -> Path:
        return self.root / str(self.config["models"]["whisper_subdir"])

    @property
    def qwen_dir(self) -> Path:
        return self.root / str(self.config["models"]["qwen_subdir"])

    @property
    def qwen_file(self) -> Path:
        return self.qwen_dir / str(self.config["models"]["qwen_filename"])

    @staticmethod
    def _parse_hf_model_file_url(value: str) -> tuple[str, str, str] | None:
        """Return (repo_id, revision, filename) for a Hugging Face file URL.

        Supports URLs such as:
            https://huggingface.co/org/repo/blob/main/model.gguf
            https://huggingface.co/org/repo/resolve/main/path/model.gguf
            https://hf.co/org/repo/blob/main/model.gguf
        """
        text = str(value or "").strip()
        if not text or "://" not in text:
            return None
        parsed = urlparse(text)
        host = parsed.netloc.lower()
        if host not in {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}:
            return None
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if len(parts) < 5:
            return None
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

    def _configured_qwen_filename(self) -> str:
        return str(self.config["models"].get("qwen_filename", "")).strip()

    @staticmethod
    def _extract_gguf_quant(filename_or_quant: str) -> str | None:
        """Return a likely GGUF quant token from a filename or shorthand."""
        text = str(filename_or_quant or "").strip()
        if not text:
            return None
        upper = text.upper()
        patterns = [
            r"IQ\d(?:_[A-Z0-9]+)+",
            r"Q\d_K_[A-Z]",
            r"Q\d_[0-9]",
            r"Q\d",
            r"F16",
            r"BF16",
        ]
        for pattern in patterns:
            match = re.search(pattern, upper)
            if match:
                return match.group(0)
        return None

    @staticmethod
    def _qwen_filename_score(name: str, quant: str | None) -> tuple[int, int, str]:
        """Lower scores are better when choosing among matching GGUFs."""
        base = Path(name).name
        upper = base.upper()
        if not base.lower().endswith(".gguf"):
            return (999, 999, base)
        score = 0
        if quant and quant.upper() not in upper:
            score += 100
        # Prefer standard single-file quants over imatrix/helper/test files.
        for bad in ("IMATRIX", "IMPORT", "TOKENIZER", "MMproj".upper()):
            if bad in upper:
                score += 20
        if "F16" in upper or "BF16" in upper:
            score += 10
        return (score, len(base), base)

    def _find_local_qwen_file(self, configured_filename: str) -> Path | None:
        """Find an already-downloaded GGUF in the configured local subfolder."""
        if not self.qwen_dir.is_dir():
            return None
        configured_filename = configured_filename.strip()
        if configured_filename and configured_filename.lower() not in {"auto", "best"}:
            exact = self.qwen_dir / configured_filename
            if exact.exists() and exact.stat().st_size > 0:
                return exact
        ggufs = [path for path in self.qwen_dir.rglob("*.gguf") if path.is_file() and path.stat().st_size > 0]
        if not ggufs:
            return None
        quant = self._extract_gguf_quant(configured_filename)
        if quant:
            matching = [path for path in ggufs if quant.upper() in path.name.upper()]
            if matching:
                return sorted(matching, key=lambda path: self._qwen_filename_score(path.name, quant))[0]
        if len(ggufs) == 1:
            return ggufs[0]
        return sorted(ggufs, key=lambda path: self._qwen_filename_score(path.name, quant))[0]

    def _list_hf_repo_files(self, repo_id: str, revision: str) -> list[str]:
        try:
            from huggingface_hub import list_repo_files
        except ModuleNotFoundError as exc:
            raise DependencyError(
                "Automatic model downloads require 'huggingface-hub'. "
                "Install it with: pip install huggingface-hub"
            ) from exc

        token = str(self.config["models"].get("huggingface_token", "")).strip() or None
        try:
            return list_repo_files(repo_id=repo_id, revision=revision, token=token)
        except Exception as exc:
            raise YaastError(f"Could not list model repository {repo_id}: {exc}") from exc

    def _resolve_qwen_repo_filename(self, repo_id: str, revision: str, configured_filename: str) -> str:
        """Resolve a configured GGUF filename against a Hugging Face repo.

        The GUI often changes the repo/subfolder but leaves the previous filename in
        place.  For example, changing from Qwen3-8B to Qwen3-14B while keeping
        Qwen3-8B-Q4_K_M.gguf should resolve to Qwen3-14B-Q4_K_M.gguf when that
        quant exists in the new repo.
        """
        configured_filename = configured_filename.strip()
        repo_files = self._list_hf_repo_files(repo_id, revision)
        ggufs = [name for name in repo_files if name.lower().endswith(".gguf")]
        if not ggufs:
            raise YaastError(f"No .gguf files were found in Hugging Face repo {repo_id}.")

        if configured_filename and configured_filename.lower() not in {"auto", "best"}:
            # Exact path or exact basename match.
            for name in ggufs:
                if name == configured_filename or Path(name).name == configured_filename:
                    return name

            quant = self._extract_gguf_quant(configured_filename)
            if quant:
                candidates = [name for name in ggufs if quant.upper() in Path(name).name.upper()]
                if candidates:
                    chosen = sorted(candidates, key=lambda name: self._qwen_filename_score(name, quant))[0]
                    logging.warning(
                        "Configured Qwen file %s was not found in %s; using matching %s file %s instead.",
                        configured_filename,
                        repo_id,
                        quant,
                        chosen,
                    )
                    return chosen

            raise YaastError(
                f"Qwen file {configured_filename!r} was not found in repo {repo_id}. "
                f"Available GGUF files include: {', '.join(Path(n).name for n in ggufs[:12])}"
            )

        # Auto mode: pick a reasonable default quant if present.
        preferred_quants = ["Q5_K_M", "Q4_K_M", "Q4_K_L", "Q4_K_S", "Q6_K", "Q8_0"]
        for quant in preferred_quants:
            candidates = [name for name in ggufs if quant in Path(name).name.upper()]
            if candidates:
                chosen = sorted(candidates, key=lambda name: self._qwen_filename_score(name, quant))[0]
                logging.info("Auto-selected Qwen GGUF file %s from %s", chosen, repo_id)
                return chosen
        chosen = sorted(ggufs, key=lambda name: self._qwen_filename_score(name, None))[0]
        logging.info("Auto-selected Qwen GGUF file %s from %s", chosen, repo_id)
        return chosen

    def ensure_all(self, force: bool = False) -> tuple[Path, Path]:
        return self.ensure_whisper(force=force), self.ensure_qwen(force=force)

    def ensure_whisper(self, force: bool = False) -> Path:
        required = {"model.bin", "config.json"}
        if (
            not force
            and self.whisper_dir.is_dir()
            and all((self.whisper_dir / name).exists() for name in required)
        ):
            logging.info("Using Whisper model: %s", self.whisper_dir)
            return self.whisper_dir

        self._require_auto_download("Whisper", self.whisper_dir)
        repo = str(self.config["models"]["whisper_repo"])
        revision = str(self.config["models"].get("whisper_revision", "main"))
        logging.info("Downloading Whisper model %s to %s", repo, self.whisper_dir)
        self._snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=self.whisper_dir,
        )
        if not all((self.whisper_dir / name).exists() for name in required):
            raise YaastError(
                f"Whisper download completed, but the expected CTranslate2 files "
                f"were not found in {self.whisper_dir}."
            )
        return self.whisper_dir

    def ensure_qwen(self, force: bool = False) -> Path:
        repo = str(self.config["models"]["qwen_repo"]).strip()
        revision = str(self.config["models"].get("qwen_revision", "main")).strip() or "main"
        configured_filename = self._configured_qwen_filename()

        # Allow either qwen_repo or qwen_filename to contain a full Hugging Face file URL.
        # The filename field takes precedence when both are URLs.
        repo_url = self._parse_hf_model_file_url(repo)
        filename_url = self._parse_hf_model_file_url(configured_filename)
        if repo_url is not None:
            repo, revision, configured_filename = repo_url
            logging.info("Parsed Qwen model URL from qwen_repo: repo=%s revision=%s file=%s", repo, revision, configured_filename)
        if filename_url is not None:
            repo, revision, configured_filename = filename_url
            logging.info("Parsed Qwen model URL from qwen_filename: repo=%s revision=%s file=%s", repo, revision, configured_filename)

        if not force:
            local_model = self._find_local_qwen_file(configured_filename)
            if local_model is not None:
                logging.info("Using Qwen model: %s", local_model)
                return local_model

        self._require_auto_download("Qwen", self.qwen_dir / (configured_filename or "auto"))

        resolved_filename = self._resolve_qwen_repo_filename(repo, revision, configured_filename)
        expected_path = self.qwen_dir / resolved_filename
        logging.info("Downloading Qwen model %s/%s to %s", repo, resolved_filename, self.qwen_dir)
        downloaded_path = self._hf_hub_download_file(
            repo_id=repo,
            revision=revision,
            filename=resolved_filename,
            local_dir=self.qwen_dir,
        )
        if downloaded_path.exists():
            logging.info("Using Qwen model: %s", downloaded_path)
            return downloaded_path
        if not expected_path.exists():
            # Some hub versions flatten exact basename downloads differently.
            local_model = self._find_local_qwen_file(resolved_filename)
            if local_model is not None:
                logging.info("Using Qwen model: %s", local_model)
                return local_model
            raise YaastError(
                f"Qwen download completed, but {Path(resolved_filename).name} was not found in {self.qwen_dir}."
            )
        return expected_path

    def _require_auto_download(self, model_name: str, expected_path: Path) -> None:
        if not bool(self.config["models"].get("auto_download", True)):
            raise YaastError(
                f"{model_name} model not found at {expected_path}, and automatic "
                f"downloads are disabled."
            )

    def _download_progress_class(self, label: str):
        """Return a tqdm subclass that also writes periodic log messages.

        Some front-ends do not repaint tqdm's byte-level progress until a large
        Hugging Face file is complete.  Logging from the progress callback gives
        users visible proof that a multi-GB model download is still moving.
        """
        import time
        try:
            from tqdm.auto import tqdm
        except ModuleNotFoundError:  # pragma: no cover - huggingface-hub depends on tqdm
            return None

        raw_interval = self.config.get("models", {}).get("download_progress_interval_seconds", 10)
        try:
            log_interval = max(2.0, float(raw_interval))
        except Exception:
            log_interval = 10.0

        def _fmt_bytes(value: float | None) -> str:
            if value is None:
                return "?"
            value = float(value)
            units = ["B", "KiB", "MiB", "GiB", "TiB"]
            idx = 0
            while abs(value) >= 1024 and idx < len(units) - 1:
                value /= 1024.0
                idx += 1
            return f"{value:.1f} {units[idx]}" if idx else f"{int(value)} {units[idx]}"

        def _fmt_seconds(value: float | None) -> str:
            if value is None or value != value or value < 0:
                return "?"
            value = int(value)
            if value < 60:
                return f"{value}s"
            minutes, seconds = divmod(value, 60)
            if minutes < 60:
                return f"{minutes}m {seconds:02d}s"
            hours, minutes = divmod(minutes, 60)
            return f"{hours}h {minutes:02d}m"

        class YaastDownloadTqdm(tqdm):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._yaast_last_log = time.monotonic()
                self._yaast_start = self._yaast_last_log
                self._yaast_logged_start = False
                self._yaast_label = self.desc or label
                self._yaast_log(force=True, starting=True)

            def update(self, n=1):
                result = super().update(n)
                self._yaast_log()
                return result

            def close(self):
                self._yaast_log(force=True, closing=True)
                return super().close()

            def _yaast_log(self, force: bool = False, starting: bool = False, closing: bool = False):
                now = time.monotonic()
                if not force and now - self._yaast_last_log < log_interval:
                    return
                self._yaast_last_log = now

                total = self.total
                current = self.n
                # Avoid noisy duplicate file-count messages; the byte progress is
                # the useful part for large GGUF downloads.
                if self.unit == "it" and total is not None and total <= 10 and not closing:
                    return

                if total:
                    percent = min(100.0, max(0.0, (current / total) * 100.0))
                    progress = f"{_fmt_bytes(current)} / {_fmt_bytes(total)} ({percent:.1f}%)"
                else:
                    progress = f"{_fmt_bytes(current)} downloaded"

                elapsed = max(0.001, now - self._yaast_start)
                rate = current / elapsed if current else None
                eta = ((total - current) / rate) if (total and rate and rate > 0) else None

                if starting and not current:
                    logging.info("Download started: %s", self._yaast_label)
                elif closing:
                    logging.info("Download finished: %s - %s", self._yaast_label, progress)
                else:
                    logging.info(
                        "Download progress: %s - %s, %s/s, ETA %s",
                        self._yaast_label,
                        progress,
                        _fmt_bytes(rate),
                        _fmt_seconds(eta),
                    )

        return YaastDownloadTqdm

    def _snapshot_download(
        self,
        *,
        repo_id: str,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> None:
        try:
            from huggingface_hub import snapshot_download
        except ModuleNotFoundError as exc:
            raise DependencyError(
                "Automatic model downloads require 'huggingface-hub'. "
                "Install it with: pip install huggingface-hub"
            ) from exc

        token = str(self.config["models"].get("huggingface_token", "")).strip() or None
        local_dir.mkdir(parents=True, exist_ok=True)
        progress_class = self._download_progress_class(f"{repo_id}")
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                token=token,
                tqdm_class=progress_class,
            )
        except Exception as exc:
            raise YaastError(
                f"Could not download model repository {repo_id}: {exc}"
            ) from exc

    def _hf_hub_download_file(
        self,
        *,
        repo_id: str,
        revision: str,
        filename: str,
        local_dir: Path,
    ) -> Path:
        try:
            from huggingface_hub import hf_hub_download
        except ModuleNotFoundError as exc:
            raise DependencyError(
                "Automatic model downloads require 'huggingface-hub'. "
                "Install it with: pip install huggingface-hub"
            ) from exc

        token = str(self.config["models"].get("huggingface_token", "")).strip() or None
        local_dir.mkdir(parents=True, exist_ok=True)
        progress_class = self._download_progress_class(f"{repo_id}/{Path(filename).name}")
        logging.info("Downloading file %s/%s", repo_id, filename)
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_dir=str(local_dir),
                token=token,
                tqdm_class=progress_class,
            )
        except Exception as exc:
            raise YaastError(
                f"Could not download model file {repo_id}/{filename}: {exc}"
            ) from exc
        return Path(downloaded)



def release_stage_memory(stage: str, config: Mapping[str, Any]) -> None:
    """Best-effort cleanup of CPU/GPU memory retained by prior stages.

    YAAST runs stages in one Python process so resume/status handling can stay simple.
    GPU libraries may keep allocator caches after their objects go out of scope; pyannote
    in process.py is the most visible case because it can leave CUDA memory cached right
    before translate.py tries to load Qwen. This cleanup is intentionally best-effort:
    it must never fail the job.
    """
    general = config.get("general", {}) if isinstance(config, Mapping) else {}
    if not bool(general.get("release_gpu_memory_between_stages", True)):
        return

    try:
        gc.collect()
    except Exception:
        logging.debug("Python garbage collection failed after %s stage.", stage, exc_info=True)

    if bool(general.get("torch_cuda_empty_cache", True)):
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    logging.debug("torch.cuda.synchronize() failed after %s stage.", stage, exc_info=True)
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    logging.debug("torch.cuda.ipc_collect() failed after %s stage.", stage, exc_info=True)
                logging.debug("Released PyTorch CUDA cache after %s stage.", stage)
        except ModuleNotFoundError:
            pass
        except Exception:
            logging.debug("Could not release PyTorch CUDA cache after %s stage.", stage, exc_info=True)

    if bool(general.get("trim_process_working_set", True)) and platform.system().lower() == "windows":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(handle)
            logging.debug("Trimmed Windows process working set after %s stage.", stage)
        except Exception:
            logging.debug("Could not trim Windows process working set after %s stage.", stage, exc_info=True)

def import_stage_module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            raise DependencyError(
                f"Required module '{name}.py' was not found beside yaast.py "
                f"or on Python's module search path."
            ) from exc
        raise


def call_transcriber(
    paths: JobPaths,
    model_path: Path,
    config: Mapping[str, Any],
) -> None:
    module = import_stage_module("transcribe")
    function = getattr(module, "transcribe_media", None)
    if not callable(function):
        raise DependencyError(
            "transcribe.py must define a callable transcribe_media(...) function."
        )

    paths.work_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "transcription": copy.deepcopy(config["transcription"]),
        "subtitles": copy.deepcopy(config["subtitles"]),
        "general": copy.deepcopy(config["general"]),
        "source_srt_path": str(paths.source_srt_path),
    }
    result = function(
        media_path=paths.source,
        json_path=paths.json_path,
        work_dir=paths.work_dir,
        model_path=model_path,
        settings=settings,
    )
    if result is not None:
        returned = expand_path(str(result))
        if returned != paths.json_path.resolve() and returned.exists():
            shutil.copy2(returned, paths.json_path)

    if not paths.json_path.exists() or paths.json_path.stat().st_size == 0:
        raise StageError(
            f"Transcription completed without creating a usable JSON file: {paths.json_path}"
        )


def call_processor(
    paths: JobPaths,
    config: Mapping[str, Any],
) -> None:
    module = import_stage_module("process")
    function = getattr(module, "process_transcript", None)
    if not callable(function):
        raise DependencyError(
            "process.py must define a callable process_transcript(...) function."
        )

    processing = copy.deepcopy(config["processing"])
    enabled = bool(processing.pop("enabled", True))
    if not enabled:
        logging.info("Processing disabled; copying raw transcript to processed transcript path.")
        shutil.copy2(paths.json_path, paths.processed_json_path)
        return

    diarization_enabled = bool(processing.get("diarization_enabled", True))
    hf_token = str(config["models"].get("huggingface_token", "")).strip() or None
    ffmpeg_path = str(config["transcription"].get("ffmpeg_path", "ffmpeg"))

    result = function(
        transcript_path=paths.json_path,
        output_path=paths.processed_json_path,
        settings=processing,
        skip_diarization=not diarization_enabled,
        hf_token=hf_token,
        ffmpeg_path=ffmpeg_path,
    )
    if result is not None:
        returned = expand_path(str(result))
        if returned != paths.processed_json_path.resolve() and returned.exists():
            shutil.copy2(returned, paths.processed_json_path)

    if not paths.processed_json_path.exists() or paths.processed_json_path.stat().st_size == 0:
        raise StageError(
            "Processing completed without creating a usable processed JSON file: "
            f"{paths.processed_json_path}"
        )


def call_translator(
    paths: JobPaths,
    model_path: Path,
    config: Mapping[str, Any],
) -> None:
    module = import_stage_module("translate")
    function = getattr(module, "translate_subtitles", None)
    if not callable(function):
        raise DependencyError(
            "translate.py must define a callable translate_subtitles(...) function."
        )

    settings = {
        "translation": copy.deepcopy(config["translation"]),
        "subtitles": copy.deepcopy(config["subtitles"]),
        "general": copy.deepcopy(config["general"]),
    }
    result = function(
        json_path=paths.processed_json_path,
        srt_path=paths.translated_srt_path,
        model_path=model_path,
        settings=settings,
    )
    if result is not None:
        returned = expand_path(str(result))
        if returned != paths.translated_srt_path.resolve() and returned.exists():
            shutil.copy2(returned, paths.translated_srt_path)

    if (
        not paths.translated_srt_path.exists()
        or paths.translated_srt_path.stat().st_size == 0
    ):
        raise StageError(
            "Translation completed without creating a usable SRT file: "
            f"{paths.translated_srt_path}"
        )

    # translate.py v0.6+ can run an internal native cleanup pass before translation,
    # and v0.5+ can run an internal second-pass quality refinement after translation.
    try:
        payload = read_json(paths.processed_json_path)
        native_cleanup = payload.get("translation", {}).get("native_cleanup")
        if isinstance(native_cleanup, dict):
            if native_cleanup.get("enabled"):
                mode = native_cleanup.get("mode") or native_cleanup.get("cleanup_mode") or "native_cleanup"
                changed = native_cleanup.get("changed_count", native_cleanup.get("model_change_count", 0))
                rejected = native_cleanup.get("rejected_model_change_count", 0)
                logging.info(
                    "Native cleanup/source repair pass complete for %s: mode=%s, %s accepted change(s), %s rejected proposal(s).",
                    paths.source.name,
                    mode,
                    changed,
                    rejected,
                )
            else:
                logging.info("Native cleanup/source repair pass disabled for %s.", paths.source.name)
        quality = payload.get("translation", {}).get("quality_pass")
        if isinstance(quality, dict):
            if quality.get("enabled"):
                logging.info(
                    "Translation quality pass complete for %s: %s change(s).",
                    paths.source.name,
                    quality.get("changed_count", 0),
                )
            else:
                logging.info("Translation quality pass disabled for %s.", paths.source.name)
    except Exception:
        logging.debug("Could not read translation cleanup/quality-pass metadata.", exc_info=True)


def call_reviewer(
    paths: JobPaths,
    model_path: Path,
    config: Mapping[str, Any],
) -> None:
    module = import_stage_module("review")
    function = getattr(module, "review_subtitles", None)
    if not callable(function):
        raise DependencyError(
            "review.py must define a callable review_subtitles(...) function."
        )

    settings = {
        "review": copy.deepcopy(config["review"]),
        "translation": copy.deepcopy(config["translation"]),
        "subtitles": copy.deepcopy(config["subtitles"]),
        "general": copy.deepcopy(config["general"]),
    }
    result = function(
        json_path=paths.processed_json_path,
        srt_path=paths.translated_srt_path,
        model_path=model_path,
        settings=settings,
    )
    if result is not None:
        returned = expand_path(str(result))
        if returned != paths.translated_srt_path.resolve() and returned.exists():
            shutil.copy2(returned, paths.translated_srt_path)

    if (
        not paths.translated_srt_path.exists()
        or paths.translated_srt_path.stat().st_size == 0
    ):
        raise StageError(
            "Review completed without leaving a usable SRT file: "
            f"{paths.translated_srt_path}"
        )


def get_mkvmerge_help(mkvmerge: str) -> str:
    """Return mkvmerge help text for feature detection.

    MKVToolNix has renamed several track metadata options over its lifetime.
    Checking the executable's own help output is more reliable than guessing
    from a version number, especially for old Windows builds.
    """
    try:
        completed = run_command([mkvmerge, "--help"], capture=True)
    except Exception as exc:
        logging.warning(
            "Could not inspect mkvmerge capabilities; using conservative legacy syntax: %s",
            exc,
        )
        return ""
    return f"{completed.stdout or ''}\n{completed.stderr or ''}"


def append_mkvmerge_track_flags(
    command: list[str],
    help_text: str,
    mux_cfg: Mapping[str, Any],
) -> None:
    """Append track flags using syntax supported by this mkvmerge build."""
    default_enabled = bool(mux_cfg.get("default_track", False))
    forced_enabled = bool(mux_cfg.get("forced_track", False))
    hearing_enabled = bool(mux_cfg.get("hearing_impaired", False))

    default_value = "1" if default_enabled else "0"
    forced_value = "1" if forced_enabled else "0"
    hearing_value = "1" if hearing_enabled else "0"

    if "--default-track-flag" in help_text:
        command.extend(["--default-track-flag", f"0:{default_value}"])
    elif "--default-track" in help_text or not help_text:
        command.extend([
            "--default-track",
            f"0:{'yes' if default_enabled else 'no'}",
        ])
    else:
        logging.warning(
            "This mkvmerge build does not expose a default-track option; "
            "the requested default_track setting will be ignored."
        )

    if "--forced-display-flag" in help_text:
        command.extend(["--forced-display-flag", f"0:{forced_value}"])
    elif "--forced-track" in help_text or not help_text:
        command.extend([
            "--forced-track",
            f"0:{'yes' if forced_enabled else 'no'}",
        ])
    else:
        logging.warning(
            "This mkvmerge build does not expose a forced-track option; "
            "the requested forced_track setting will be ignored."
        )

    if "--hearing-impaired-flag" in help_text:
        command.extend(["--hearing-impaired-flag", f"0:{hearing_value}"])
    elif hearing_enabled:
        logging.warning(
            "This mkvmerge build does not support the hearing-impaired track flag; "
            "that setting will be ignored."
        )



SRT_TIMECODE_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2},\d{3})(.*)$"
)


def parse_srt_timecode(value: str) -> int:
    """Return an SRT timecode as milliseconds."""
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    return (
        int(hours) * 3_600_000
        + int(minutes) * 60_000
        + int(seconds) * 1_000
        + int(millis)
    )


def normalize_srt_before_mux(srt_path: Path) -> None:
    """Sort SRT cues by start time and renumber them before mkvmerge.

    mkvmerge can recover from out-of-order SRT entries, but it returns exit code
    1 for warnings. Sorting the generated SRT before muxing prevents avoidable
    warning-only mux results and keeps the standalone SRT clean too.

    If the file does not look like a normal SRT, leave it untouched and let
    mkvmerge report the real problem.
    """
    try:
        raw = srt_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = srt_path.read_text(encoding="utf-8", errors="replace")

    newline = "\r\n" if "\r\n" in raw else "\n"
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return

    blocks = re.split(r"\n\s*\n", normalized)
    cues: list[tuple[int, int, int, list[str]]] = []
    sortable_count = 0

    for original_pos, block in enumerate(blocks):
        lines = block.split("\n")
        if not lines:
            continue

        timing_idx = None
        match = None
        for idx, line in enumerate(lines[:3]):
            match = SRT_TIMECODE_RE.match(line)
            if match:
                timing_idx = idx
                break

        if timing_idx is None or match is None:
            logging.warning(
                "Could not safely parse SRT block %s in %s; leaving SRT order unchanged.",
                original_pos + 1,
                srt_path,
            )
            return

        start_ms = parse_srt_timecode(match.group(1))
        end_ms = parse_srt_timecode(match.group(2))
        cues.append((start_ms, end_ms, original_pos, lines))
        sortable_count += 1

    if sortable_count < 2:
        return

    sorted_cues = sorted(cues, key=lambda cue: (cue[0], cue[1], cue[2]))
    already_sorted = all(cues[i][2] == sorted_cues[i][2] for i in range(len(cues)))
    if already_sorted:
        return

    rewritten_blocks: list[str] = []
    for new_index, (_start_ms, _end_ms, _original_pos, lines) in enumerate(sorted_cues, start=1):
        timing_idx = None
        for idx, line in enumerate(lines[:3]):
            if SRT_TIMECODE_RE.match(line):
                timing_idx = idx
                break

        if timing_idx is None:
            # Should not happen because we validated above, but fail open.
            return

        if timing_idx == 0:
            new_lines = [str(new_index)] + lines
        else:
            new_lines = list(lines)
            new_lines[0] = str(new_index)

        rewritten_blocks.append("\n".join(new_lines))

    srt_path.write_text((newline + newline).join(rewritten_blocks) + newline, encoding="utf-8")
    logging.warning(
        "Sorted %s SRT cues by start time before muxing: %s",
        len(sorted_cues),
        srt_path,
    )


def mux_subtitle(paths: JobPaths, config: Mapping[str, Any]) -> None:
    mux_cfg = config["mux"]
    general = config["general"]

    if not paths.translated_srt_path.exists():
        raise StageError(f"Translated SRT does not exist: {paths.translated_srt_path}")

    normalize_srt_before_mux(paths.translated_srt_path)

    if paths.muxed_path.exists():
        if bool(general.get("overwrite", False)):
            paths.muxed_path.unlink()
        else:
            raise StageError(
                f"Muxed output already exists: {paths.muxed_path}. "
                f"Use --overwrite to replace it."
            )

    mkvmerge = resolve_executable(str(mux_cfg["mkvmerge_path"]), "mkvmerge")
    language = str(mux_cfg.get("language", "eng"))
    track_name = str(mux_cfg.get("track_name", "English AI Translation"))
    help_text = get_mkvmerge_help(mkvmerge)

    command = [
        mkvmerge,
        "--output",
        str(paths.muxed_path),
    ]

    if not bool(mux_cfg.get("copy_existing_attachments", True)):
        command.append("--no-attachments")
    if not bool(mux_cfg.get("copy_existing_chapters", True)):
        command.append("--no-chapters")
    if not bool(mux_cfg.get("copy_existing_tags", True)):
        command.extend(["--no-global-tags", "--no-track-tags"])

    command.append(str(paths.source))

    # Options placed immediately before an input apply to that input.
    command.extend(
        [
            "--language",
            f"0:{language}",
            "--track-name",
            f"0:{track_name}",
        ]
    )
    append_mkvmerge_track_flags(command, help_text, mux_cfg)
    command.extend(
        [
            "--sub-charset",
            "0:UTF-8",
            str(paths.translated_srt_path),
        ]
    )

    paths.muxed_path.parent.mkdir(parents=True, exist_ok=True)

    # mkvmerge return codes:
    #   0 = success
    #   1 = muxing completed with warnings
    #   2 = fatal error
    #
    # Warnings are common for recoverable subtitle issues such as out-of-order
    # SRT cues. mkvmerge may still create a valid file, so treat code 1 as a
    # warning instead of failing the whole YAAST job.
    completed = run_command(command, allowed_returncodes=(0, 1))
    if completed.returncode == 1:
        logging.warning(
            "mkvmerge completed with warnings for %s. Output will be kept if usable.",
            paths.source.name,
        )

    if not paths.muxed_path.exists() or paths.muxed_path.stat().st_size == 0:
        raise StageError(f"mkvmerge did not create a usable file: {paths.muxed_path}")


def safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:
        logging.warning("Could not delete %s: %s", path, exc)


def cleanup_after_success(paths: JobPaths, config: Mapping[str, Any]) -> None:
    cleanup = config["cleanup"]
    mux_enabled = bool(config["mux"].get("enabled", True))
    mux_exists = paths.muxed_path.exists()

    if not bool(cleanup.get("keep_json", True)):
        safe_unlink(paths.json_path)
        safe_unlink(paths.processed_json_path)

    if mux_enabled and mux_exists and not bool(cleanup.get("keep_srt", True)):
        safe_unlink(paths.translated_srt_path)

    if not bool(cleanup.get("keep_source_srt", False)):
        safe_unlink(paths.source_srt_path)

    if not bool(cleanup.get("keep_work_dir", False)) and paths.work_dir.exists():
        try:
            shutil.rmtree(paths.work_dir)
        except Exception as exc:
            logging.warning("Could not remove work directory %s: %s", paths.work_dir, exc)


def cleanup_after_failure(paths: JobPaths, config: Mapping[str, Any]) -> None:
    if bool(config["cleanup"].get("delete_failed_work_dir", False)):
        try:
            shutil.rmtree(paths.work_dir, ignore_errors=False)
        except FileNotFoundError:
            pass
        except Exception as exc:
            logging.warning("Could not remove failed work directory %s: %s", paths.work_dir, exc)


def should_skip_whole_job(paths: JobPaths, config: Mapping[str, Any], stages: set[str]) -> bool:
    resume = bool(config["general"].get("resume", True))
    overwrite = bool(config["general"].get("overwrite", False))

    if overwrite or not resume:
        return False

    if "mux" in stages and bool(config["mux"].get("enabled", True)):
        return paths.muxed_path.exists() and paths.muxed_path.stat().st_size > 0
    if "review" in stages:
        return stage_succeeded(paths, "review")
    if "translate" in stages:
        return (
            paths.translated_srt_path.exists()
            and paths.translated_srt_path.stat().st_size > 0
        )
    if "process" in stages:
        return (
            paths.processed_json_path.exists()
            and paths.processed_json_path.stat().st_size > 0
        )
    if "transcribe" in stages:
        return paths.json_path.exists() and paths.json_path.stat().st_size > 0
    return False


def run_stage(
    stage: str,
    paths: JobPaths,
    config: Mapping[str, Any],
    models: ModelManager,
) -> None:
    resume = bool(config["general"].get("resume", True))
    overwrite = bool(config["general"].get("overwrite", False))

    if resume and not overwrite and stage_succeeded(paths, stage):
        logging.info("Resuming: %s stage already complete for %s", stage, paths.source.name)
        return

    logging.info("[%s] %s", stage.upper(), paths.source.name)
    update_status(paths, stage, False, "started")

    try:
        if stage == "transcribe":
            if paths.json_path.exists() and overwrite:
                safe_unlink(paths.json_path)
            call_transcriber(paths, models.ensure_whisper(), config)

        elif stage == "process":
            if not paths.json_path.exists():
                raise StageError(
                    f"Cannot process because the raw JSON transcript is missing: {paths.json_path}"
                )
            if paths.processed_json_path.exists() and overwrite:
                safe_unlink(paths.processed_json_path)
            call_processor(paths, config)

        elif stage == "translate":
            if not paths.processed_json_path.exists():
                raise StageError(
                    "Cannot translate because the processed JSON transcript is missing: "
                    f"{paths.processed_json_path}. Run the process stage first."
                )
            if paths.translated_srt_path.exists() and overwrite:
                safe_unlink(paths.translated_srt_path)
            call_translator(paths, models.ensure_qwen(), config)

        elif stage == "review":
            if not bool(config["review"].get("enabled", True)):
                logging.info("Translation review disabled; leaving translated SRT unchanged.")
                update_status(paths, stage, True, "disabled")
                return
            if not paths.processed_json_path.exists():
                raise StageError(
                    "Cannot review because the processed JSON transcript is missing: "
                    f"{paths.processed_json_path}. Run translation first."
                )
            if not paths.translated_srt_path.exists():
                raise StageError(
                    "Cannot review because the translated SRT is missing: "
                    f"{paths.translated_srt_path}. Run translation first."
                )
            call_reviewer(paths, models.ensure_qwen(), config)

        elif stage == "mux":
            if not bool(config["mux"].get("enabled", True)):
                logging.info("Muxing disabled; leaving external SRT in place.")
                update_status(paths, stage, True, "disabled")
                return
            mux_subtitle(paths, config)

        else:
            raise YaastError(f"Unknown processing stage: {stage}")

    except Exception as exc:
        update_status(paths, stage, False, str(exc))
        raise
    else:
        update_status(paths, stage, True, "complete")
    finally:
        release_stage_memory(stage, config)


def process_one(
    source: Path,
    config: Mapping[str, Any],
    models: ModelManager,
    stages: Sequence[str],
    cleanup: bool = True,
) -> JobResult:
    started = time.monotonic()
    paths = build_job_paths(source, config)
    paths.work_dir.mkdir(parents=True, exist_ok=True)

    if should_skip_whole_job(paths, config, set(stages)):
        message = "Output already exists; skipped due to resume settings."
        logging.info("%s: %s", source.name, message)
        return JobResult(
            source=source,
            success=True,
            stage="skip",
            message=message,
            elapsed_seconds=time.monotonic() - started,
            outputs=[p for p in (paths.translated_srt_path, paths.muxed_path) if p.exists()],
        )

    current_stage = "prepare"
    try:
        for current_stage in stages:
            run_stage(current_stage, paths, config, models)
        if cleanup:
            cleanup_after_success(paths, config)

        outputs = [
            path
            for path in (
                paths.json_path,
                paths.processed_json_path,
                paths.source_srt_path,
                paths.translated_srt_path,
                paths.muxed_path,
            )
            if path.exists()
        ]
        return JobResult(
            source=source,
            success=True,
            stage=current_stage,
            message="Complete",
            elapsed_seconds=time.monotonic() - started,
            outputs=outputs,
        )
    except Exception as exc:
        logging.error("%s failed during %s: %s", source.name, current_stage, exc)
        logging.debug("Failure traceback:\n%s", traceback.format_exc())
        cleanup_after_failure(paths, config)
        return JobResult(
            source=source,
            success=False,
            stage=current_stage,
            message=str(exc),
            elapsed_seconds=time.monotonic() - started,
        )


def process_by_stage(
    sources: Sequence[Path],
    config: Mapping[str, Any],
    models: ModelManager,
    stages: Sequence[str],
) -> list[JobResult]:
    state: dict[Path, JobResult] = {
        source: JobResult(source=source, success=True, stage="prepare")
        for source in sources
    }
    active = list(sources)
    started: dict[Path, float] = {source: time.monotonic() for source in sources}
    continue_on_error = bool(config["general"].get("continue_on_error", True))

    for stage in stages:
        next_active: list[Path] = []
        for source in active:
            paths = build_job_paths(source, config)
            paths.work_dir.mkdir(parents=True, exist_ok=True)
            try:
                run_stage(stage, paths, config, models)
                state[source].stage = stage
                next_active.append(source)
            except Exception as exc:
                logging.error("%s failed during %s: %s", source.name, stage, exc)
                logging.debug("Failure traceback:\n%s", traceback.format_exc())
                cleanup_after_failure(paths, config)
                state[source] = JobResult(
                    source=source,
                    success=False,
                    stage=stage,
                    message=str(exc),
                    elapsed_seconds=time.monotonic() - started[source],
                )
                if not continue_on_error:
                    for pending in sources:
                        if pending not in state or state[pending].stage == "prepare":
                            state[pending] = JobResult(
                                source=pending,
                                success=False,
                                stage="not_started",
                                message="Batch stopped after an earlier failure.",
                            )
                    return list(state.values())
        active = next_active

    for source in active:
        paths = build_job_paths(source, config)
        cleanup_after_success(paths, config)
        state[source] = JobResult(
            source=source,
            success=True,
            stage=stages[-1] if stages else "complete",
            message="Complete",
            elapsed_seconds=time.monotonic() - started[source],
            outputs=[
                path
                for path in (
                    paths.json_path,
                    paths.processed_json_path,
                    paths.source_srt_path,
                    paths.translated_srt_path,
                    paths.muxed_path,
                )
                if path.exists()
            ],
        )

    return [state[source] for source in sources]


def determine_stages(args: argparse.Namespace, config: Mapping[str, Any]) -> list[str]:
    if args.stage == "all":
        stages = ["transcribe", "process", "translate"]
        if bool(config["review"].get("enabled", True)):
            stages.append("review")
        if bool(config["mux"].get("enabled", True)):
            stages.append("mux")
        return stages
    return [args.stage]


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    result = copy.deepcopy(config)

    set_nested(result, "general", "output_dir", args.output_dir)
    set_nested(result, "general", "work_dir", args.work_dir)
    set_nested(result, "general", "recursive", args.recursive)
    set_nested(result, "general", "overwrite", args.overwrite)
    set_nested(result, "general", "resume", args.resume)
    set_nested(result, "general", "continue_on_error", args.continue_on_error)
    set_nested(result, "general", "stage_order", args.stage_order)
    set_nested(result, "general", "log_level", args.log_level)

    set_nested(result, "models", "root_dir", args.model_dir)
    set_nested(result, "models", "auto_download", args.auto_download)
    set_nested(result, "models", "whisper_repo", args.whisper_repo)
    set_nested(result, "models", "qwen_repo", args.qwen_repo)
    set_nested(result, "models", "qwen_filename", args.qwen_filename)

    set_nested(result, "transcription", "source_language", args.source_language)
    set_nested(result, "transcription", "audio_track", args.audio_track)
    set_nested(result, "transcription", "compute_type", args.compute_type)
    set_nested(result, "transcription", "beam_size", args.beam_size)

    set_nested(result, "processing", "enabled", args.processing)
    set_nested(result, "processing", "diarization_enabled", args.diarization)
    set_nested(result, "processing", "diarization_model", args.diarization_model)
    set_nested(result, "processing", "diarization_device", args.diarization_device)
    set_nested(result, "processing", "min_speakers", args.min_speakers)
    set_nested(result, "processing", "max_speakers", args.max_speakers)

    set_nested(result, "translation", "target_language", args.target_language)
    set_nested(result, "translation", "target_language_code", args.target_language_code)
    set_nested(result, "translation", "batch_size", args.translation_batch_size)
    set_nested(result, "translation", "context_before", args.context_before)
    set_nested(result, "translation", "context_after", args.context_after)
    set_nested(result, "translation", "parallel_batches", args.parallel_batches)
    set_nested(result, "translation", "server_path", args.server_path)
    set_nested(result, "translation", "context_size", args.context_size)
    set_nested(result, "translation", "n_batch", args.n_batch)
    set_nested(result, "translation", "n_ubatch", args.n_ubatch)
    set_nested(result, "translation", "flash_attention", args.flash_attention)
    set_nested(result, "translation", "glossary_file", args.glossary_file)

    set_nested(result, "review", "enabled", args.review)
    set_nested(result, "review", "parallel_batches", args.review_parallel_batches)

    set_nested(result, "subtitles", "max_chars_per_line", args.max_chars_per_line)
    set_nested(result, "subtitles", "max_chars_per_second", args.max_cps)

    set_nested(result, "mux", "enabled", args.mux)
    set_nested(result, "mux", "mkvmerge_path", args.mkvmerge_path)
    set_nested(result, "mux", "track_name", args.track_name)
    set_nested(result, "mux", "language", args.subtitle_language)
    set_nested(result, "mux", "default_track", args.default_track)
    set_nested(result, "mux", "forced_track", args.forced_track)

    set_nested(result, "cleanup", "keep_json", args.keep_json)
    set_nested(result, "cleanup", "keep_srt", args.keep_srt)
    set_nested(result, "cleanup", "keep_work_dir", args.keep_work_dir)

    return result


def validate_config(config: Mapping[str, Any]) -> None:
    required_sections = {
        "general",
        "models",
        "transcription",
        "processing",
        "translation",
        "review",
        "subtitles",
        "mux",
        "cleanup",
    }
    missing = sorted(required_sections.difference(config))
    if missing:
        raise YaastError(f"Missing required config sections: {', '.join(missing)}")

    transcription = config["transcription"]
    retranscribe = str(transcription.get("retranscribe", "gaps_only")).lower()
    if retranscribe not in {"none", "gaps_only", "full"}:
        raise YaastError("transcription.retranscribe must be one of: none, gaps_only, full.")
    if float(transcription.get("rescue_gap_min_seconds", 0.0)) < 0:
        raise YaastError("transcription.rescue_gap_min_seconds cannot be negative.")
    if float(transcription.get("rescue_gap_max_seconds", 0.0)) < 0:
        raise YaastError("transcription.rescue_gap_max_seconds cannot be negative.")
    if float(transcription.get("retranscribe_window_seconds", 30.0)) <= 0:
        raise YaastError("transcription.retranscribe_window_seconds must be greater than zero.")
    if float(transcription.get("retranscribe_shift_seconds", 15.0)) < 0:
        raise YaastError("transcription.retranscribe_shift_seconds cannot be negative.")

    processing = config["processing"]
    min_speakers = processing.get("min_speakers")
    max_speakers = processing.get("max_speakers")
    if min_speakers is not None and int(min_speakers) < 1:
        raise YaastError("processing.min_speakers must be at least 1 when set.")
    if max_speakers is not None and int(max_speakers) < 1:
        raise YaastError("processing.max_speakers must be at least 1 when set.")
    if min_speakers is not None and max_speakers is not None and int(min_speakers) > int(max_speakers):
        raise YaastError("processing.min_speakers cannot exceed processing.max_speakers.")
    if float(processing["sentence_pause"]) < 0 or float(processing["hard_pause"]) < 0:
        raise YaastError("processing pause values cannot be negative.")
    if float(processing["hard_pause"]) < float(processing["sentence_pause"]):
        raise YaastError("processing.hard_pause cannot be less than processing.sentence_pause.")
    if int(processing["max_chars_total"]) < 1:
        raise YaastError("processing.max_chars_total must be at least 1.")
    if float(processing["max_duration"]) <= 0:
        raise YaastError("processing.max_duration must be greater than zero.")
    if float(processing.get("raw_boundary_split_gap", 0.5)) < 0:
        raise YaastError("processing.raw_boundary_split_gap cannot be negative.")
    if int(processing.get("raw_boundary_min_chars", 4)) < 0:
        raise YaastError("processing.raw_boundary_min_chars cannot be negative.")
    if int(processing.get("reaction_phrase_min_prefix_chars", 6)) < 0:
        raise YaastError("processing.reaction_phrase_min_prefix_chars cannot be negative.")
    if float(processing.get("reaction_phrase_min_gap", 0.08)) < 0:
        raise YaastError("processing.reaction_phrase_min_gap cannot be negative.")

    if int(config["translation"]["batch_size"]) < 1:
        raise YaastError("translation.batch_size must be at least 1.")
    if int(config["translation"]["context_before"]) < 0:
        raise YaastError("translation.context_before cannot be negative.")
    if int(config["translation"]["context_after"]) < 0:
        raise YaastError("translation.context_after cannot be negative.")
    if int(config["translation"]["parallel_batches"]) < 1:
        raise YaastError("translation.parallel_batches must be at least 1.")
    if int(config["translation"].get("native_cleanup_batch_size", 24)) < 1:
        raise YaastError("translation.native_cleanup_batch_size must be at least 1.")
    if int(config["translation"].get("native_cleanup_context_before", 8)) < 0:
        raise YaastError("translation.native_cleanup_context_before cannot be negative.")
    if int(config["translation"].get("native_cleanup_context_after", 4)) < 0:
        raise YaastError("translation.native_cleanup_context_after cannot be negative.")
    native_mode = str(config["translation"].get("native_cleanup_mode", "targeted_asr")).strip().lower()
    if native_mode not in {"targeted_asr", "cleanup", "native_cleanup"}:
        raise YaastError('translation.native_cleanup_mode must be "targeted_asr".')
    native_min_confidence = float(config["translation"].get("native_cleanup_min_confidence", 0.75))
    if native_min_confidence < 0 or native_min_confidence > 1:
        raise YaastError("translation.native_cleanup_min_confidence must be between 0 and 1.")
    native_corrections_file = str(config["translation"].get("native_cleanup_corrections_file", "")).strip()
    if native_corrections_file:
        corrections_path = Path(native_corrections_file).expanduser()
        if not corrections_path.is_absolute():
            corrections_path = Path.cwd() / corrections_path
        if not corrections_path.exists():
            raise YaastError(f"translation.native_cleanup_corrections_file does not exist: {corrections_path}")
    if int(config["translation"].get("native_cleanup_max_retries", 2)) < 0:
        raise YaastError("translation.native_cleanup_max_retries cannot be negative.")
    if int(config["translation"].get("native_cleanup_max_tokens", 0)) < 0:
        raise YaastError("translation.native_cleanup_max_tokens cannot be negative.")
    if int(config["translation"].get("quality_batch_size", 24)) < 1:
        raise YaastError("translation.quality_batch_size must be at least 1.")
    if int(config["translation"].get("quality_context_before", 8)) < 0:
        raise YaastError("translation.quality_context_before cannot be negative.")
    if int(config["translation"].get("quality_context_after", 4)) < 0:
        raise YaastError("translation.quality_context_after cannot be negative.")
    if int(config["translation"].get("quality_max_retries", 2)) < 0:
        raise YaastError("translation.quality_max_retries cannot be negative.")
    if int(config["translation"].get("quality_max_tokens", 0)) < 0:
        raise YaastError("translation.quality_max_tokens cannot be negative.")
    if int(config["translation"]["context_size"]) < 2048:
        raise YaastError("translation.context_size must be at least 2048.")
    if int(config["translation"]["n_batch"]) < 32:
        raise YaastError("translation.n_batch must be at least 32.")
    if int(config["translation"]["n_ubatch"]) < 32:
        raise YaastError("translation.n_ubatch must be at least 32.")
    if int(config["translation"]["n_ubatch"]) > int(config["translation"]["n_batch"]):
        raise YaastError("translation.n_ubatch cannot exceed translation.n_batch.")
    if int(config["review"]["parallel_batches"]) < 1:
        raise YaastError("review.parallel_batches must be at least 1.")
    if int(config["review"]["batch_size"]) < 1:
        raise YaastError("review.batch_size must be at least 1.")
    if int(config["review"]["glossary_batch_size"]) < 1:
        raise YaastError("review.glossary_batch_size must be at least 1.")
    if int(config["review"]["glossary_retries"]) < 0:
        raise YaastError("review.glossary_retries cannot be negative.")
    if int(config["review"].get("review_retries", 2)) < 0:
        raise YaastError("review.review_retries cannot be negative.")
    if int(config["review"].get("glossary_max_tokens", 768)) < 128:
        raise YaastError("review.glossary_max_tokens must be at least 128.")
    if int(config["review"].get("review_max_tokens", 1536)) < 256:
        raise YaastError("review.review_max_tokens must be at least 256.")
    if int(config["review"].get("glossary_min_variant_chars", 4)) < 1:
        raise YaastError("review.glossary_min_variant_chars must be at least 1.")

    if int(config["subtitles"]["max_lines"]) < 1:
        raise YaastError("subtitles.max_lines must be at least 1.")
    if int(config["subtitles"]["max_chars_per_line"]) < 1:
        raise YaastError("subtitles.max_chars_per_line must be at least 1.")
    if float(config["subtitles"]["max_chars_per_second"]) <= 0:
        raise YaastError("subtitles.max_chars_per_second must be greater than zero.")

    stage_order = str(config["general"].get("stage_order", "by_file"))
    if stage_order not in {"by_file", "by_stage"}:
        raise YaastError("general.stage_order must be 'by_file' or 'by_stage'.")


def configure_logging(config: Mapping[str, Any], verbose: int = 0) -> None:
    level_name = str(config["general"].get("log_level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    if verbose >= 2:
        level = logging.DEBUG
    elif verbose == 1 and level > logging.INFO:
        level = logging.INFO

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_file = str(config["general"].get("log_file", "")).strip()
    if log_file:
        path = expand_path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


def bool_optional(
    parser: argparse.ArgumentParser,
    name: str,
    *,
    dest: str,
    help_text: str,
) -> None:
    parser.add_argument(
        f"--{name}",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest=dest,
        help=help_text,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yaast",
        description=(
            "Generate translated subtitles locally with Whisper and Qwen, "
            "optionally muxing them into MKV files."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="*", help="Video files or directories to process.")
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to a TOML configuration file.",
    )
    parser.add_argument(
        "--init-config",
        type=str,
        metavar="PATH",
        help="Write a commented configuration template and exit.",
    )
    parser.add_argument(
        "--overwrite-config",
        action="store_true",
        help="Allow --init-config to replace an existing file.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download/verify both configured models and exit unless inputs are supplied.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-check and re-download model files.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "transcribe", "process", "translate", "review", "mux"],
        default="all",
        help="Run only one processing stage or the complete pipeline.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=0)

    general = parser.add_argument_group("general")
    general.add_argument("--output-dir")
    general.add_argument("--work-dir")
    bool_optional(general, "recursive", dest="recursive", help_text="Search directories recursively.")
    bool_optional(general, "overwrite", dest="overwrite", help_text="Replace existing outputs.")
    bool_optional(general, "resume", dest="resume", help_text="Resume completed stages.")
    bool_optional(
        general,
        "continue-on-error",
        dest="continue_on_error",
        help_text="Continue processing later files after a failure.",
    )
    general.add_argument("--stage-order", choices=["by_file", "by_stage"])
    general.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    models = parser.add_argument_group("models")
    models.add_argument("--model-dir")
    bool_optional(
        models,
        "auto-download",
        dest="auto_download",
        help_text="Download missing models automatically.",
    )
    models.add_argument("--whisper-repo")
    models.add_argument("--qwen-repo")
    models.add_argument("--qwen-filename")

    transcribe_group = parser.add_argument_group("transcription")
    transcribe_group.add_argument("--source-language")
    transcribe_group.add_argument("--audio-track")
    transcribe_group.add_argument("--compute-type")
    transcribe_group.add_argument("--beam-size", type=int)

    process_group = parser.add_argument_group("processing")
    bool_optional(
        process_group,
        "processing",
        dest="processing",
        help_text="Run sentence-aware transcript processing before translation.",
    )
    bool_optional(
        process_group,
        "diarization",
        dest="diarization",
        help_text="Run speaker diarization during transcript processing.",
    )
    process_group.add_argument("--diarization-model")
    process_group.add_argument("--diarization-device")
    process_group.add_argument("--min-speakers", type=int)
    process_group.add_argument("--max-speakers", type=int)

    translate_group = parser.add_argument_group("translation")
    translate_group.add_argument("--target-language")
    translate_group.add_argument("--target-language-code")
    translate_group.add_argument("--translation-batch-size", type=int)
    translate_group.add_argument("--context-before", type=int)
    translate_group.add_argument("--context-after", type=int)
    translate_group.add_argument("--parallel-batches", type=int)
    translate_group.add_argument("--server-path")
    translate_group.add_argument("--context-size", type=int)
    translate_group.add_argument("--n-batch", type=int)
    translate_group.add_argument("--n-ubatch", type=int)
    bool_optional(
        translate_group,
        "flash-attention",
        dest="flash_attention",
        help_text="Enable llama.cpp Flash Attention.",
    )
    translate_group.add_argument("--glossary-file")

    review_group = parser.add_argument_group("translation review")
    bool_optional(
        review_group,
        "review",
        dest="review",
        help_text="Run conservative post-translation consistency review.",
    )
    review_group.add_argument("--review-parallel-batches", type=int)

    subtitle_group = parser.add_argument_group("subtitle formatting")
    subtitle_group.add_argument("--max-chars-per-line", type=int)
    subtitle_group.add_argument("--max-cps", type=float)

    mux_group = parser.add_argument_group("muxing")
    bool_optional(mux_group, "mux", dest="mux", help_text="Create an MKV with the translated SRT.")
    mux_group.add_argument("--mkvmerge-path")
    mux_group.add_argument("--track-name")
    mux_group.add_argument("--subtitle-language")
    bool_optional(
        mux_group,
        "default-track",
        dest="default_track",
        help_text="Mark the new subtitle track as default.",
    )
    bool_optional(
        mux_group,
        "forced-track",
        dest="forced_track",
        help_text="Mark the new subtitle track as forced.",
    )

    cleanup_group = parser.add_argument_group("cleanup")
    bool_optional(cleanup_group, "keep-json", dest="keep_json", help_text="Keep transcript JSON.")
    bool_optional(cleanup_group, "keep-srt", dest="keep_srt", help_text="Keep translated SRT after muxing.")
    bool_optional(cleanup_group, "keep-work-dir", dest="keep_work_dir", help_text="Keep temporary job directories.")

    return parser


def print_summary(results: Sequence[JobResult]) -> None:
    if not results:
        return

    succeeded = sum(1 for result in results if result.success)
    failed = len(results) - succeeded
    total_time = sum(result.elapsed_seconds for result in results)

    print()
    print("=" * 78)
    print(f"{APP_NAME} batch summary")
    print("=" * 78)
    for result in results:
        status = "OK" if result.success else "FAILED"
        elapsed = f"{result.elapsed_seconds:.1f}s"
        print(f"[{status:6}] {result.source.name} | {result.stage} | {elapsed}")
        if result.message and result.message not in {"Complete"}:
            print(f"         {result.message}")
        for output in result.outputs:
            print(f"         -> {output}")
    print("-" * 78)
    print(
        f"Files: {len(results)} | Successful: {succeeded} | "
        f"Failed: {failed} | Combined processing time: {total_time:.1f}s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.init_config:
            config_path = expand_path(args.init_config)
            write_config_template(config_path, overwrite=args.overwrite_config)
            print(f"Wrote YAAST configuration template: {config_path}")
            return 0

        config = copy.deepcopy(DEFAULT_CONFIG)
        if args.config:
            config_path = expand_path(args.config)
            config = deep_merge(config, read_toml(config_path))

        config = apply_cli_overrides(config, args)
        validate_config(config)
        configure_logging(config, args.verbose)

        logging.info("%s %s", APP_NAME, APP_VERSION)
        logging.debug("Python: %s", sys.version.replace("\n", " "))
        logging.debug("Platform: %s", platform.platform())

        models = ModelManager(config)

        if args.download_models:
            whisper_path, qwen_path = models.ensure_all(force=args.force_download)
            print(f"Whisper model: {whisper_path}")
            print(f"Qwen model:    {qwen_path}")
            if not args.inputs:
                return 0

        if not args.inputs:
            parser.error("Provide at least one input file/directory, or use --init-config.")

        extensions = normalize_extensions(config["general"]["video_extensions"])
        sources = discover_media(
            inputs=args.inputs,
            recursive=bool(config["general"]["recursive"]),
            extensions=extensions,
            skip_samples=bool(config["general"]["skip_samples"]),
            sample_patterns=list(config["general"]["sample_name_patterns"]),
            natural_sort=bool(config["general"]["natural_sort"]),
        )
        if not sources:
            raise YaastError("No supported video files were found.")

        logging.info("Found %d video file(s).", len(sources))
        stages = determine_stages(args, config)
        logging.info("Stages: %s", ", ".join(stages))

        if "mux" in stages and bool(config["mux"].get("enabled", True)):
            resolve_executable(str(config["mux"]["mkvmerge_path"]), "mkvmerge")

        # Do not download a model for a stage that will not use it.
        if "transcribe" in stages:
            models.ensure_whisper(force=args.force_download)
        if "translate" in stages or "review" in stages:
            models.ensure_qwen(force=args.force_download)

        results: list[JobResult]
        if str(config["general"]["stage_order"]) == "by_stage" and len(sources) > 1:
            results = process_by_stage(sources, config, models, stages)
        else:
            results = []
            continue_on_error = bool(config["general"]["continue_on_error"])
            for source in sources:
                result = process_one(source, config, models, stages)
                results.append(result)
                if not result.success and not continue_on_error:
                    break

        print_summary(results)
        return 0 if all(result.success for result in results) else 1

    except KeyboardInterrupt:
        logging.error("Interrupted by user.")
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        logging.error("%s", exc)
        logging.debug("Fatal traceback:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
