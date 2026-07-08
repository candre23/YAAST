#!/usr/bin/env python3
"""
YAAST transcription stage.

This module:
- inspects media with ffprobe
- selects an audio track automatically or by user setting
- extracts normalized mono 16 kHz WAV audio with ffmpeg
- transcribes locally with faster-whisper and word timestamps
- resegments words into subtitle-aware source-language captions
- writes the durable YAAST JSON intermediary
- optionally writes a source-language SRT

It is intended to sit beside yaast.py and expose transcribe_media().
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


TRANSCRIBE_SCHEMA_VERSION = 2
TRANSCRIBE_BUILD = "0.4.5-rescue-rejected-hallucinations-2026-07-07"

SENTENCE_END = set(".!?。！？؟।…")
SOFT_PUNCTUATION = set(",;:，、；：")
OPENING_PUNCTUATION = set("([{«“‘《「『【（［｛")
CLOSING_PUNCTUATION = set(")]},.!?;:»”’。、，！？；：》」』】）］｝…")
NO_SPACE_LANGUAGES = {"zh", "ja", "th", "lo", "km", "my"}


class TranscriptionError(RuntimeError):
    """Raised when the transcription stage cannot complete safely."""


@dataclass
class AudioStream:
    relative_index: int
    absolute_index: int
    codec_name: str
    channels: int
    channel_layout: str
    language: str
    title: str
    default: bool
    commentary: bool


@dataclass
class WordItem:
    start: float
    end: float
    text: str
    probability: float | None = None
    source_segment_id: int | None = None




@dataclass
class RejectedSubtitle:
    original_id: int
    start: float
    end: float
    source_text: str
    reasons: list[str]
    metrics: dict[str, Any]


@dataclass
class RepairedSubtitle:
    original_id: int
    start: float
    end: float
    original_text: str
    repaired_text: str
    repair: str

@dataclass
class SubtitleSegment:
    id: int
    start: float
    end: float
    source_text: str
    word_start: int
    word_end: int
    translated_text: str | None = None


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def _path(value: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def _resolve_executable(value: str, display_name: str) -> str:
    expanded = os.path.expandvars(os.path.expanduser(value))
    candidate = Path(expanded)
    if candidate.is_absolute() or candidate.parent != Path("."):
        if candidate.is_file():
            return str(candidate.resolve())
        raise TranscriptionError(
            f"{display_name} was not found at the configured path: {candidate}"
        )

    resolved = shutil.which(expanded)
    if not resolved:
        raise TranscriptionError(
            f"{display_name} was not found. Install it or provide its complete path."
        )
    return resolved


def _run(command: Sequence[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    logging.debug("Running: %s", subprocess.list2cmdline(list(command)))
    try:
        return subprocess.run(
            list(command),
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
        )
    except FileNotFoundError as exc:
        raise TranscriptionError(f"Executable not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        details = ""
        if exc.stdout:
            details += f"\nstdout:\n{exc.stdout.strip()}"
        if exc.stderr:
            details += f"\nstderr:\n{exc.stderr.strip()}"
        raise TranscriptionError(
            f"Command failed with exit code {exc.returncode}: "
            f"{subprocess.list2cmdline(list(command))}{details}"
        ) from exc


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Media inspection and audio extraction
# ---------------------------------------------------------------------------


def probe_media(media_path: Path, ffprobe_path: str) -> dict[str, Any]:
    result = _run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture=True,
    )
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise TranscriptionError(f"ffprobe returned invalid JSON for {media_path}") from exc

    if not isinstance(payload, dict):
        raise TranscriptionError(f"ffprobe returned an unexpected result for {media_path}")
    return payload


def list_audio_streams(probe: Mapping[str, Any]) -> list[AudioStream]:
    streams: list[AudioStream] = []
    relative_index = 0
    for raw in probe.get("streams", []):
        if not isinstance(raw, Mapping) or raw.get("codec_type") != "audio":
            continue

        tags = raw.get("tags") if isinstance(raw.get("tags"), Mapping) else {}
        disposition = (
            raw.get("disposition")
            if isinstance(raw.get("disposition"), Mapping)
            else {}
        )
        title = str(tags.get("title", "")).strip()
        language = str(tags.get("language", "und")).strip() or "und"
        commentary = bool(disposition.get("comment", 0)) or bool(
            re.search(r"commentary|director.?s comment", title, flags=re.IGNORECASE)
        )

        streams.append(
            AudioStream(
                relative_index=relative_index,
                absolute_index=int(raw.get("index", relative_index)),
                codec_name=str(raw.get("codec_name", "unknown")),
                channels=int(raw.get("channels", 0) or 0),
                channel_layout=str(raw.get("channel_layout", "")),
                language=language,
                title=title,
                default=bool(disposition.get("default", 0)),
                commentary=commentary,
            )
        )
        relative_index += 1

    if not streams:
        raise TranscriptionError("No audio streams were found in the input media.")
    return streams


def select_audio_stream(streams: Sequence[AudioStream], setting: Any) -> AudioStream:
    text = str(setting).strip()
    if not text or text.casefold() == "auto":
        non_commentary = [stream for stream in streams if not stream.commentary]
        candidates = non_commentary or list(streams)
        defaults = [stream for stream in candidates if stream.default]
        return defaults[0] if defaults else candidates[0]

    # Numeric values refer to the audio-stream number, not the absolute container index.
    if re.fullmatch(r"\d+", text):
        wanted = int(text)
        for stream in streams:
            if stream.relative_index == wanted:
                return stream
        available = ", ".join(str(stream.relative_index) for stream in streams)
        raise TranscriptionError(
            f"Audio track {wanted} does not exist. Available audio tracks: {available}"
        )

    # Also permit selecting the first track matching a language code or title fragment.
    folded = text.casefold()
    matches = [
        stream
        for stream in streams
        if stream.language.casefold() == folded or folded in stream.title.casefold()
    ]
    if matches:
        non_commentary = [stream for stream in matches if not stream.commentary]
        return (non_commentary or matches)[0]

    descriptions = "; ".join(
        f"{s.relative_index}: {s.language} {s.title or s.codec_name}" for s in streams
    )
    raise TranscriptionError(
        f"No audio track matched {text!r}. Available tracks: {descriptions}"
    )


def extract_audio(
    media_path: Path,
    output_path: Path,
    stream: AudioStream,
    ffmpeg_path: str,
    sample_rate: int,
    channels: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(media_path),
        "-map",
        f"0:a:{stream.relative_index}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    _run(command)
    if not output_path.exists() or output_path.stat().st_size < 44:
        raise TranscriptionError(f"FFmpeg did not create a usable WAV file: {output_path}")


# ---------------------------------------------------------------------------
# Whisper transcription
# ---------------------------------------------------------------------------


def _import_whisper_model():
    try:
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as exc:
        raise TranscriptionError(
            "The 'faster-whisper' package is not installed. Install it with: "
            "pip install faster-whisper"
        ) from exc
    return WhisperModel


def _filtered_kwargs(callable_obj: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    """Pass only arguments supported by the installed faster-whisper version."""
    try:
        signature = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return dict(values)
    accepted = set(signature.parameters)
    return {key: value for key, value in values.items() if key in accepted}




def _read_mono_16k_wav_as_float32(audio_path: Path) -> tuple["Any", int]:
    """Load the extracted mono PCM WAV as a float32 array for gap rescue."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise TranscriptionError(
            "Gap rescue requires numpy, which should normally be installed with faster-whisper."
        ) from exc

    try:
        with wave.open(str(audio_path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frame_count = handle.getnframes()
            raw = handle.readframes(frame_count)
    except Exception as exc:
        raise TranscriptionError(f"Could not read extracted WAV for gap rescue: {exc}") from exc

    if channels != 1 or sample_width != 2:
        raise TranscriptionError(
            f"Gap rescue expected mono 16-bit PCM WAV, got channels={channels}, sample_width={sample_width}."
        )

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, int(sample_rate)


def _segment_from_faster_whisper(
    segment: Any,
    *,
    segment_id: int,
    time_offset: float = 0.0,
    gap_start: float | None = None,
    gap_end: float | None = None,
) -> dict[str, Any] | None:
    """Convert a faster-whisper segment into SmartSub/YAAST JSON format."""
    raw_start = _safe_float(segment.start) + time_offset
    raw_end = _safe_float(segment.end) + time_offset

    if gap_start is not None and gap_end is not None:
        midpoint = (raw_start + raw_end) / 2.0
        # Padding is included to give Whisper context, but only material truly centered in
        # the original gap should be merged back into the transcript.
        if midpoint < gap_start or midpoint > gap_end:
            return None

    segment_words = []
    for raw_word in segment.words or []:
        text = str(raw_word.word or "")
        if not text.strip():
            continue
        word_start = _safe_float(raw_word.start) + time_offset
        word_end = _safe_float(raw_word.end) + time_offset
        if gap_start is not None and gap_end is not None:
            midpoint = (word_start + word_end) / 2.0
            if midpoint < gap_start or midpoint > gap_end:
                continue
        segment_words.append(
            {
                "start": round(word_start, 3),
                "end": round(word_end, 3),
                "text": text,
                "probability": (
                    round(_safe_float(raw_word.probability), 5)
                    if getattr(raw_word, "probability", None) is not None
                    else None
                ),
                "source_segment_id": segment_id,
            }
        )

    start = min((word["start"] for word in segment_words), default=raw_start)
    end = max((word["end"] for word in segment_words), default=raw_end)
    if gap_start is not None:
        start = max(start, gap_start)
    if gap_end is not None:
        end = min(end, gap_end)

    text = _clean_text(str(segment.text or ""))
    if segment_words:
        # Reconstructing from words avoids keeping text that was only present in padding.
        text = _clean_text("".join(str(word["text"]) for word in segment_words))
    if not text:
        return None
    if end <= start:
        end = start + 0.2

    return {
        "id": segment_id,
        "start": round(start, 3),
        "end": round(end, 3),
        "text": text,
        "avg_logprob": round(_safe_float(segment.avg_logprob), 5),
        "no_speech_prob": round(_safe_float(segment.no_speech_prob), 5),
        "compression_ratio": round(_safe_float(segment.compression_ratio), 5),
        "temperature": round(_safe_float(segment.temperature), 3),
        "words": segment_words,
    }


def _normalize_segment_ids_and_words(
    whisper_segments: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[WordItem]]:
    """Sort segments, assign contiguous IDs, and rebuild the flat word list."""
    normalized_segments: list[dict[str, Any]] = []
    words: list[WordItem] = []

    for new_id, segment in enumerate(
        sorted(whisper_segments, key=lambda item: (_safe_float(item.get("start")), _safe_float(item.get("end")))),
        start=1,
    ):
        new_segment = dict(segment)
        new_segment["id"] = new_id
        new_words = []
        for raw_word in segment.get("words", []) or []:
            if not isinstance(raw_word, Mapping):
                continue
            text = str(raw_word.get("text", ""))
            if not text.strip():
                continue
            word = WordItem(
                start=round(_safe_float(raw_word.get("start")), 3),
                end=round(_safe_float(raw_word.get("end")), 3),
                text=text,
                probability=(
                    round(_safe_float(raw_word.get("probability")), 5)
                    if raw_word.get("probability") is not None
                    else None
                ),
                source_segment_id=new_id,
            )
            words.append(word)
            new_words.append(asdict(word))
        new_segment["words"] = new_words
        normalized_segments.append(new_segment)

    return normalized_segments, words



def _retranscribe_mode(transcription: Mapping[str, Any]) -> str:
    """Return normalized retranscription mode: none, gaps_only, or full."""
    raw = str(transcription.get("retranscribe", "")).strip().strip('\"\'').casefold().replace("-", "_")
    if not raw:
        # Backward-compatible behavior for older TOML files.
        return "gaps_only" if bool(transcription.get("rescue_gaps", True)) else "none"
    aliases = {
        "none": "none",
        "off": "none",
        "false": "none",
        "disabled": "none",
        "disable": "none",
        "no": "none",
        "gap": "gaps_only",
        "gaps": "gaps_only",
        "gap_only": "gaps_only",
        "gaps_only": "gaps_only",
        "true": "gaps_only",
        "on": "gaps_only",
        "full": "full",
        "shifted": "full",
        "full_shifted": "full",
    }
    if raw not in aliases:
        raise TranscriptionError(
            "Invalid transcription.retranscribe value. Use one of: none, gaps_only, full."
        )
    return aliases[raw]


def _find_dialogue_gaps(
    whisper_segments: Sequence[Mapping[str, Any]],
    *,
    min_gap: float,
    max_gap: float,
) -> list[tuple[float, float]]:
    if len(whisper_segments) < 2:
        return []
    sorted_segments = sorted(
        whisper_segments,
        key=lambda item: (_safe_float(item.get("start")), _safe_float(item.get("end"))),
    )
    gaps: list[tuple[float, float]] = []
    for previous, current in zip(sorted_segments, sorted_segments[1:]):
        gap_start = _safe_float(previous.get("end"))
        gap_end = _safe_float(current.get("start"))
        gap_duration = gap_end - gap_start
        if min_gap <= gap_duration <= max_gap:
            gaps.append((gap_start, gap_end))
    return gaps


def _gap_rescue_windows(
    *,
    gap_start: float,
    gap_end: float,
    audio_duration: float,
    context_seconds: float,
    window_seconds: float,
    overlap_seconds: float,
) -> list[tuple[float, float]]:
    """Return short local windows for a primary-pass gap.

    Earlier builds used one wide context window per gap. That helped Whisper notice
    missed dialogue, but it could also let nearby OP/ED music or neighboring
    dialogue contaminate the rescue pass. These shorter overlapping windows keep
    the decode local while still clipping all accepted words back to the original
    gap.
    """
    gap_start = max(0.0, float(gap_start))
    gap_end = min(float(audio_duration), float(gap_end))
    if gap_end <= gap_start:
        return []

    context_seconds = max(0.0, float(context_seconds))
    window_seconds = max(2.0, float(window_seconds))
    overlap_seconds = max(0.0, min(float(overlap_seconds), window_seconds / 2.0))

    gap_duration = gap_end - gap_start
    windows: list[tuple[float, float]] = []

    def add_window(start: float, end: float) -> None:
        start = max(0.0, min(float(start), float(audio_duration)))
        end = max(0.0, min(float(end), float(audio_duration)))
        if end - start < 0.5:
            return
        rounded = (round(start, 3), round(end, 3))
        if rounded not in windows:
            windows.append(rounded)

    # For normal-sized gaps, a single local window is enough. Keep it local even
    # if an older config still says rescue_context_seconds = 10.0.
    if gap_duration <= window_seconds:
        add_window(gap_start - context_seconds, gap_end + context_seconds)
        return windows

    # Long gaps often contain several short lines. Split the gap into overlapping
    # local windows instead of feeding Whisper one long music/silence-adjacent span.
    stride = max(1.0, window_seconds - overlap_seconds)
    cursor = gap_start
    while cursor < gap_end:
        window_start = cursor
        window_end = min(gap_end, cursor + window_seconds)
        add_window(window_start - context_seconds, window_end + context_seconds)
        if window_end >= gap_end:
            break
        cursor += stride

    # Also include a whole-gap fallback only when the total window is still modest.
    # This helps with lines that straddle an artificial split without returning to
    # the old very-wide behavior for 15-30 second problem gaps.
    whole_start = max(0.0, gap_start - context_seconds)
    whole_end = min(audio_duration, gap_end + context_seconds)
    if whole_end - whole_start <= window_seconds * 1.35:
        add_window(whole_start, whole_end)

    return sorted(windows)



def _parse_float_list(value: Any, default: Sequence[float]) -> list[float]:
    if value is None:
        return [float(item) for item in default]
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
        if not items:
            return [float(item) for item in default]
        out: list[float] = []
        for item in items:
            try:
                out.append(float(item))
            except ValueError:
                continue
        return out or [float(item) for item in default]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        out: list[float] = []
        for item in value:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                continue
        return out or [float(item) for item in default]
    return [float(item) for item in default]


def _gap_rescue_fallback_windows(
    *,
    gap_start: float,
    gap_end: float,
    audio_duration: float,
    context_seconds: float,
    max_window_seconds: float,
) -> list[tuple[float, float]]:
    """Return a conservative whole-gap fallback window.

    Local gap windows avoid contamination, but some Whisper misses only recover
    when the model sees the whole dialogue island around a window transition.
    This fallback is still clipped back to the original primary-pass gap before
    insertion, so surrounding lyrics/dialogue are used as context but not emitted.
    """
    context_seconds = max(0.0, float(context_seconds))
    max_window_seconds = max(4.0, float(max_window_seconds))
    start = max(0.0, float(gap_start) - context_seconds)
    end = min(float(audio_duration), float(gap_end) + context_seconds)
    if end <= start or end - start > max_window_seconds:
        return []
    return [(round(start, 3), round(end, 3))]



def _prepare_retranscribe_kwargs(
    transcription: Mapping[str, Any],
    base_transcribe_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    kwargs = dict(base_transcribe_kwargs)
    kwargs.update(
        {
            "vad_filter": bool(transcription.get("rescue_vad_filter", False)),
            "condition_on_previous_text": False,
            "temperature": float(_parse_float_list(transcription.get("rescue_temperature", 0.0), [0.0])[0]),
            "log_progress": False,
        }
    )
    if "beam_size" in kwargs:
        kwargs["beam_size"] = int(transcription.get("rescue_beam_size", kwargs["beam_size"]))
    if "best_of" in kwargs:
        kwargs["best_of"] = int(transcription.get("rescue_best_of", kwargs["best_of"]))
    return kwargs


def _passes_rescue_quality(
    segment: Mapping[str, Any],
    *,
    min_chars: int,
    max_no_speech: float,
    min_avg_logprob: float,
) -> bool:
    text = _clean_text(str(segment.get("text", "")))
    if len(text) < min_chars:
        return False
    if _safe_float(segment.get("no_speech_prob"), 0.0) > max_no_speech:
        return False
    if _safe_float(segment.get("avg_logprob"), 0.0) < min_avg_logprob:
        return False

    # Common short end-card / no-speech hallucinations. These are not a substitute
    # for probability checks, but prevent gap rescue from inserting known generic junk.
    normalized = re.sub(r"\s+", "", text)
    generic_hallucinations = {
        "ご視聴ありがとうございました",
        "ありがとうございました",
        "お疲れ様でした",
    }
    if normalized in generic_hallucinations and _safe_float(segment.get("no_speech_prob"), 0.0) >= 0.50:
        return False
    return True



def _normalize_rescue_duplicate_text(text: str) -> str:
    """Normalize text for overlap/duplicate detection without language-specific dictionaries."""
    text = _clean_text(text)
    # Keep Unicode letters/numbers, including Japanese, but remove whitespace and punctuation.
    return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE).lower()


def _word_probability_mean(segment: Mapping[str, Any]) -> float:
    probs: list[float] = []
    for word in segment.get("words", []) or []:
        if isinstance(word, Mapping) and word.get("probability") is not None:
            try:
                probs.append(float(word.get("probability")))
            except Exception:
                pass
    if not probs:
        return 0.0
    return sum(probs) / len(probs)


def _rescue_candidate_score(segment: Mapping[str, Any]) -> float:
    """Score competing rescue candidates that cover the same audio. Higher is better."""
    text = _normalize_rescue_duplicate_text(str(segment.get("text", "")))
    avg_logprob = _safe_float(segment.get("avg_logprob"), -5.0)
    no_speech = _safe_float(segment.get("no_speech_prob"), 1.0)
    word_prob = _word_probability_mean(segment)
    # Prefer stronger model confidence first, then fuller text. This avoids keeping
    # a broad fallback correction *in addition to* a local decode when both cover
    # the same words.
    return (avg_logprob * 1.5) + ((1.0 - no_speech) * 1.0) + (word_prob * 0.5) + min(len(text), 80) * 0.004


def _time_overlap_ratio(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    left_start = _safe_float(left.get("start"))
    left_end = _safe_float(left.get("end"))
    right_start = _safe_float(right.get("start"))
    right_end = _safe_float(right.get("end"))
    left_dur = max(0.001, left_end - left_start)
    right_dur = max(0.001, right_end - right_start)
    overlap = max(0.0, min(left_end, right_end) - max(left_start, right_start))
    return overlap / max(0.001, min(left_dur, right_dur))


def _rescue_text_similarity(left: str, right: str) -> float:
    import difflib

    a = _normalize_rescue_duplicate_text(left)
    b = _normalize_rescue_duplicate_text(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if short in long:
        return len(short) / max(1, len(long))
    return difflib.SequenceMatcher(None, a, b).ratio()


def _is_overlapping_rescue_duplicate(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Return True when two rescued candidates appear to represent the same audio line."""
    overlap = _time_overlap_ratio(left, right)
    if overlap < 0.70:
        return False

    left_text = str(left.get("text", ""))
    right_text = str(right.get("text", ""))
    left_key = _normalize_rescue_duplicate_text(left_text)
    right_key = _normalize_rescue_duplicate_text(right_text)
    if not left_key or not right_key:
        return False

    similarity = _rescue_text_similarity(left_text, right_text)
    if similarity >= 0.72:
        return True

    # Prefix correction case: one rescue pass hears a fragment (e.g. なかなか)
    # and another hears the whole line starting at the same time. Keep the better
    # candidate instead of inserting both.
    starts_together = abs(_safe_float(left.get("start")) - _safe_float(right.get("start"))) <= 0.20
    short, long = (left_key, right_key) if len(left_key) <= len(right_key) else (right_key, left_key)
    if starts_together and len(short) >= 3 and long.startswith(short):
        return True

    # Near-identical timing with one text contained in the other is also a duplicate,
    # even if the shorter candidate is only part of the longer line.
    if overlap >= 0.92 and len(short) >= 3 and short in long:
        return True

    return False


def _dedupe_overlapping_rescue_segments(segments: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the best candidate when local and fallback rescue windows decode the same line."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    for raw_segment in sorted(segments, key=lambda item: (_safe_float(item.get("start")), _safe_float(item.get("end")))):
        segment = dict(raw_segment)
        duplicate_index: int | None = None
        for idx, existing in enumerate(kept):
            if _is_overlapping_rescue_duplicate(existing, segment):
                duplicate_index = idx
                break
        if duplicate_index is None:
            kept.append(segment)
            continue

        existing = kept[duplicate_index]
        if _rescue_candidate_score(segment) > _rescue_candidate_score(existing):
            logging.info(
                "Gap rescue replacing overlapping duplicate: %r -> %r",
                str(existing.get("text", "")),
                str(segment.get("text", "")),
            )
            kept[duplicate_index] = segment
        else:
            logging.info(
                "Gap rescue dropping overlapping duplicate: %r",
                str(segment.get("text", "")),
            )
        dropped += 1

    if dropped:
        logging.info("Gap rescue removed %d overlapping duplicate candidate(s).", dropped)
    return sorted(kept, key=lambda item: (_safe_float(item.get("start")), _safe_float(item.get("end"))))

def _clip_segment_to_gap(
    segment: Mapping[str, Any],
    *,
    gap_start: float,
    gap_end: float,
    segment_id: int,
) -> dict[str, Any] | None:
    """Keep only the words from an already-converted segment centered inside a gap."""
    clipped_words: list[dict[str, Any]] = []
    for raw_word in segment.get("words", []) or []:
        if not isinstance(raw_word, Mapping):
            continue
        word_start = _safe_float(raw_word.get("start"))
        word_end = _safe_float(raw_word.get("end"))
        midpoint = (word_start + word_end) / 2.0
        if midpoint < gap_start or midpoint > gap_end:
            continue
        word = dict(raw_word)
        word["source_segment_id"] = segment_id
        clipped_words.append(word)

    if clipped_words:
        start_time = min(_safe_float(word.get("start")) for word in clipped_words)
        end_time = max(_safe_float(word.get("end")) for word in clipped_words)
        text = _clean_text("".join(str(word.get("text", "")) for word in clipped_words))
    else:
        start_time = max(gap_start, _safe_float(segment.get("start")))
        end_time = min(gap_end, _safe_float(segment.get("end")))
        midpoint = (_safe_float(segment.get("start")) + _safe_float(segment.get("end"))) / 2.0
        if midpoint < gap_start or midpoint > gap_end:
            return None
        text = _clean_text(str(segment.get("text", "")))

    if not text or end_time <= start_time:
        return None

    return {
        "id": segment_id,
        "start": round(start_time, 3),
        "end": round(end_time, 3),
        "text": text,
        "avg_logprob": round(_safe_float(segment.get("avg_logprob")), 5),
        "no_speech_prob": round(_safe_float(segment.get("no_speech_prob")), 5),
        "compression_ratio": round(_safe_float(segment.get("compression_ratio")), 5),
        "temperature": round(_safe_float(segment.get("temperature")), 3),
        "words": clipped_words,
    }


def _merge_new_segments_for_gaps(
    *,
    base_segments: Sequence[Mapping[str, Any]],
    candidate_segments: Sequence[Mapping[str, Any]],
    gaps: Sequence[tuple[float, float]],
    min_chars: int,
    max_no_speech: float,
    min_avg_logprob: float,
    segment_id_base: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Clip alternate-pass candidates to primary-pass gaps and return rescued + skipped info."""
    rescued: list[dict[str, Any]] = []
    rescued_gap_info: list[dict[str, Any]] = []
    skipped_gap_info: list[dict[str, Any]] = []

    next_id = segment_id_base
    for gap_start, gap_end in gaps:
        gap_rescues: list[dict[str, Any]] = []
        for candidate in candidate_segments:
            cand_start = _safe_float(candidate.get("start"))
            cand_end = _safe_float(candidate.get("end"))
            if cand_end <= gap_start or cand_start >= gap_end:
                continue
            next_id += 1
            clipped = _clip_segment_to_gap(
                candidate,
                gap_start=gap_start,
                gap_end=gap_end,
                segment_id=next_id,
            )
            if not clipped:
                continue
            if not _passes_rescue_quality(
                clipped,
                min_chars=min_chars,
                max_no_speech=max_no_speech,
                min_avg_logprob=min_avg_logprob,
            ):
                continue
            # Avoid exact duplicate text already recovered for this gap.
            normalized_text = re.sub(r"\s+", "", str(clipped.get("text", "")))
            if any(re.sub(r"\s+", "", str(item.get("text", ""))) == normalized_text for item in gap_rescues):
                continue
            gap_rescues.append(clipped)

        if gap_rescues:
            before_dedupe_count = len(gap_rescues)
            gap_rescues = _dedupe_overlapping_rescue_segments(gap_rescues)
            deduped_count = before_dedupe_count - len(gap_rescues)
            rescued.extend(gap_rescues)
            rescued_gap_info.append(
                {
                    "gap_start": round(gap_start, 3),
                    "gap_end": round(gap_end, 3),
                    "rescued_segment_count": len(gap_rescues),
                    "deduplicated_candidate_count": deduped_count,
                    "rescued_text": " ".join(str(item.get("text", "")) for item in gap_rescues),
                }
            )
        else:
            skipped_gap_info.append(
                {
                    "gap_start": round(gap_start, 3),
                    "gap_end": round(gap_end, 3),
                    "reason": "no plausible speech recovered",
                }
            )

    return rescued, rescued_gap_info, skipped_gap_info


def _transcribe_audio_slice(
    *,
    model: Any,
    audio: Any,
    sample_rate: int,
    clip_start: float,
    clip_end: float,
    kwargs: Mapping[str, Any],
    segment_id_base: int,
) -> list[dict[str, Any]]:
    if clip_end <= clip_start:
        return []
    start_sample = max(0, int(round(clip_start * sample_rate)))
    end_sample = min(len(audio), int(round(clip_end * sample_rate)))
    clip = audio[start_sample:end_sample]
    if len(clip) < sample_rate // 2:
        return []

    generator, _ = model.transcribe(clip, **_filtered_kwargs(model.transcribe, kwargs))
    output: list[dict[str, Any]] = []
    for raw_segment in generator:
        converted = _segment_from_faster_whisper(
            raw_segment,
            segment_id=segment_id_base + len(output) + 1,
            time_offset=clip_start,
        )
        if converted:
            output.append(converted)
    return output


def _retranscribe_missing_dialogue(
    *,
    model: Any,
    audio_path: Path,
    whisper_segments: list[dict[str, Any]],
    transcription: Mapping[str, Any],
    base_transcribe_kwargs: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally re-run Whisper to recover dialogue missed because of window timing."""
    mode = _retranscribe_mode(transcription)
    rescue_info: dict[str, Any] = {
        "enabled": mode != "none",
        "mode": mode,
        "candidate_gap_count": 0,
        "rescued_segment_count": 0,
        "rescued_word_count": 0,
        "rescued_gaps": [],
        "skipped_gaps": [],
        "full_shift_seconds": None,
        "full_candidate_count": 0,
    }
    if mode == "none" or len(whisper_segments) < 2:
        return whisper_segments, rescue_info

    min_gap = float(transcription.get("rescue_gap_min_seconds", 6.0))
    max_gap = float(transcription.get("rescue_gap_max_seconds", transcription.get("rescue_max_gap_seconds", 30.0)))
    # Keep rescue decoding local. v0.4.0/v0.4.1 allowed very wide context windows
    # such as 10 seconds on both sides of a gap. That could recover missing speech,
    # but it also let OP/ED music or neighboring dialogue contaminate the rescued
    # region. Preserve the old knob, but cap it unless the user explicitly opts out.
    configured_context = float(transcription.get("rescue_context_seconds", transcription.get("rescue_padding_seconds", 1.0)))
    max_context = float(transcription.get("rescue_max_context_seconds", 2.0))
    if bool(transcription.get("rescue_allow_wide_context", False)):
        context = max(0.0, configured_context)
    else:
        context = max(0.0, min(configured_context, max_context))
    rescue_window_seconds = float(
        transcription.get(
            "rescue_window_seconds",
            min(float(transcription.get("retranscribe_window_seconds", 12.0)), 12.0),
        )
    )
    rescue_overlap_seconds = float(transcription.get("rescue_window_overlap_seconds", 3.0))
    rescue_temperatures = _parse_float_list(transcription.get("rescue_temperature", 0.0), [0.0])
    rescue_whole_gap_fallback = bool(transcription.get("rescue_whole_gap_fallback", True))
    rescue_fallback_context = float(transcription.get("rescue_fallback_context_seconds", configured_context))
    rescue_fallback_max_window = float(transcription.get("rescue_fallback_max_window_seconds", 45.0))
    min_chars = int(transcription.get("rescue_min_chars", 2))
    max_no_speech = float(transcription.get("rescue_max_no_speech_prob", 0.70))
    min_avg_logprob = float(transcription.get("rescue_min_avg_logprob", -1.25))

    if min_gap <= 0 or max_gap <= 0 or max_gap < min_gap:
        logging.info("Retranscription disabled because gap thresholds are invalid.")
        rescue_info["enabled"] = False
        return whisper_segments, rescue_info

    gaps = _find_dialogue_gaps(whisper_segments, min_gap=min_gap, max_gap=max_gap)
    rescue_info["candidate_gap_count"] = len(gaps)
    if not gaps:
        return whisper_segments, rescue_info

    logging.info(
        "Retranscription mode %s: checking %d transcript gap(s) from %.1fs to %.1fs long.",
        mode,
        len(gaps),
        min_gap,
        max_gap,
    )

    audio, sample_rate = _read_mono_16k_wav_as_float32(audio_path)
    audio_duration = len(audio) / float(sample_rate)
    retry_kwargs = _prepare_retranscribe_kwargs(transcription, base_transcribe_kwargs)
    rescued_segments: list[dict[str, Any]] = []

    if mode == "gaps_only":
        for index, (gap_start, gap_end) in enumerate(gaps, start=1):
            windows = _gap_rescue_windows(
                gap_start=gap_start,
                gap_end=gap_end,
                audio_duration=audio_duration,
                context_seconds=context,
                window_seconds=rescue_window_seconds,
                overlap_seconds=rescue_overlap_seconds,
            )
            logging.info(
                "Gap retranscribe %d/%d: checking %.2fs–%.2fs with %d local window(s); context %.2fs, window %.2fs, overlap %.2fs.",
                index,
                len(gaps),
                gap_start,
                gap_end,
                len(windows),
                context,
                rescue_window_seconds,
                rescue_overlap_seconds,
            )
            try:
                all_candidates: list[dict[str, Any]] = []
                fallback_windows: list[tuple[float, float]] = []
                if rescue_whole_gap_fallback:
                    fallback_windows = _gap_rescue_fallback_windows(
                        gap_start=gap_start,
                        gap_end=gap_end,
                        audio_duration=audio_duration,
                        context_seconds=rescue_fallback_context,
                        max_window_seconds=rescue_fallback_max_window,
                    )

                decode_windows: list[tuple[str, float, float]] = [
                    ("local", clip_start, clip_end) for (clip_start, clip_end) in windows
                ]
                for fallback_start, fallback_end in fallback_windows:
                    if (fallback_start, fallback_end) not in windows:
                        decode_windows.append(("whole-gap-fallback", fallback_start, fallback_end))

                for window_index, (window_kind, clip_start, clip_end) in enumerate(decode_windows, start=1):
                    for temp_index, temperature in enumerate(rescue_temperatures, start=1):
                        local_kwargs = dict(retry_kwargs)
                        local_kwargs["temperature"] = float(temperature)
                        logging.info(
                            "Gap retranscribe %d/%d %s window %d/%d temp %s (%d/%d): %.2fs–%.2fs.",
                            index,
                            len(gaps),
                            window_kind,
                            window_index,
                            len(decode_windows),
                            temperature,
                            temp_index,
                            len(rescue_temperatures),
                            clip_start,
                            clip_end,
                        )
                        all_candidates.extend(
                            _transcribe_audio_slice(
                                model=model,
                                audio=audio,
                                sample_rate=sample_rate,
                                clip_start=clip_start,
                                clip_end=clip_end,
                                kwargs=local_kwargs,
                                segment_id_base=1000000 + len(rescued_segments) + len(all_candidates) * 10,
                            )
                        )

                gap_rescues, _, skipped = _merge_new_segments_for_gaps(
                    base_segments=whisper_segments,
                    candidate_segments=all_candidates,
                    gaps=[(gap_start, gap_end)],
                    min_chars=min_chars,
                    max_no_speech=max_no_speech,
                    min_avg_logprob=min_avg_logprob,
                    segment_id_base=1000000 + len(rescued_segments),
                )
                if gap_rescues:
                    rescued_segments.extend(gap_rescues)
                    rescue_info["rescued_gaps"].append(
                        {
                            "gap_start": round(gap_start, 3),
                            "gap_end": round(gap_end, 3),
                            "windows": [
                                {"clip_start": round(start, 3), "clip_end": round(end, 3), "kind": "local"}
                                for start, end in windows
                            ],
                            "fallback_windows": [
                                {"clip_start": round(start, 3), "clip_end": round(end, 3), "kind": "whole-gap-fallback"}
                                for start, end in fallback_windows
                            ],
                            "temperatures": rescue_temperatures,
                            "rescued_segment_count": len(gap_rescues),
                            "rescued_text": " ".join(str(item.get("text", "")) for item in gap_rescues),
                        }
                    )
                    logging.info(
                        "Gap retranscribe recovered %d segment(s): %s",
                        len(gap_rescues),
                        " / ".join(str(item.get("text", "")) for item in gap_rescues[:3]),
                    )
                else:
                    rescue_info["skipped_gaps"].extend(skipped)
            except Exception as exc:
                logging.warning(
                    "Gap retranscription failed for %.2fs–%.2fs and will be skipped: %s",
                    gap_start,
                    gap_end,
                    exc,
                )
                rescue_info["skipped_gaps"].append(
                    {
                        "gap_start": round(gap_start, 3),
                        "gap_end": round(gap_end, 3),
                        "reason": str(exc),
                    }
                )

    elif mode == "full":
        shift_seconds = float(transcription.get("retranscribe_shift_seconds", 15.0))
        if shift_seconds <= 0.0 or shift_seconds >= audio_duration:
            raise TranscriptionError("transcription.retranscribe_shift_seconds must be greater than 0 and less than the audio duration.")
        rescue_info["full_shift_seconds"] = round(shift_seconds, 3)
        logging.info(
            "Full shifted retranscription enabled: second pass starts at %.2fs and will be used only to fill primary-pass gaps.",
            shift_seconds,
        )
        try:
            shifted_candidates = _transcribe_audio_slice(
                model=model,
                audio=audio,
                sample_rate=sample_rate,
                clip_start=shift_seconds,
                clip_end=audio_duration,
                kwargs=retry_kwargs,
                segment_id_base=2000000,
            )
            rescue_info["full_candidate_count"] = len(shifted_candidates)
            gap_rescues, rescued_gap_info, skipped_gap_info = _merge_new_segments_for_gaps(
                base_segments=whisper_segments,
                candidate_segments=shifted_candidates,
                gaps=gaps,
                min_chars=min_chars,
                max_no_speech=max_no_speech,
                min_avg_logprob=min_avg_logprob,
                segment_id_base=2000000,
            )
            rescued_segments.extend(gap_rescues)
            rescue_info["rescued_gaps"].extend(rescued_gap_info)
            rescue_info["skipped_gaps"].extend(skipped_gap_info)
            logging.info(
                "Full shifted retranscription produced %d candidate segment(s) and recovered %d gap segment(s).",
                len(shifted_candidates),
                len(gap_rescues),
            )
        except Exception as exc:
            logging.warning("Full shifted retranscription failed and will be skipped: %s", exc)
            rescue_info["skipped_gaps"].append({"reason": str(exc)})

    if not rescued_segments:
        return whisper_segments, rescue_info

    combined = list(whisper_segments) + rescued_segments
    rescue_info["rescued_segment_count"] = len(rescued_segments)
    rescue_info["rescued_word_count"] = sum(len(item.get("words", []) or []) for item in rescued_segments)
    logging.info(
        "Retranscription recovered %d segment(s) containing %d word token(s).",
        rescue_info["rescued_segment_count"],
        rescue_info["rescued_word_count"],
    )
    return combined, rescue_info


def _merge_time_spans(
    spans: Sequence[tuple[float, float]],
    *,
    max_gap: float = 0.75,
    min_duration: float = 0.25,
) -> list[tuple[float, float]]:
    """Merge overlapping or nearly adjacent time spans."""
    cleaned = sorted(
        (round(float(start), 3), round(float(end), 3))
        for start, end in spans
        if float(end) - float(start) >= min_duration
    )
    if not cleaned:
        return []

    merged: list[tuple[float, float]] = []
    cur_start, cur_end = cleaned[0]
    for start, end in cleaned[1:]:
        if start <= cur_end + max_gap:
            cur_end = max(cur_end, end)
        else:
            merged.append((round(cur_start, 3), round(cur_end, 3)))
            cur_start, cur_end = start, end
    merged.append((round(cur_start, 3), round(cur_end, 3)))
    return merged


def _segment_overlap_seconds(segment: Mapping[str, Any], span_start: float, span_end: float) -> float:
    start = _safe_float(segment.get("start"))
    end = _safe_float(segment.get("end"))
    return max(0.0, min(end, span_end) - max(start, span_start))


def _segment_midpoint(segment: Mapping[str, Any]) -> float:
    return (_safe_float(segment.get("start")) + _safe_float(segment.get("end"))) / 2.0


def _segment_is_inside_any_span(segment: Mapping[str, Any], spans: Sequence[tuple[float, float]]) -> bool:
    start = _safe_float(segment.get("start"))
    end = _safe_float(segment.get("end"))
    duration = max(0.001, end - start)
    midpoint = _segment_midpoint(segment)
    for span_start, span_end in spans:
        overlap = _segment_overlap_seconds(segment, span_start, span_end)
        if span_start <= midpoint <= span_end:
            return True
        if overlap >= min(duration * 0.50, 1.0):
            return True
    return False


def _normalize_rescue_spans(
    spans: Sequence[tuple[float, float]],
    *,
    audio_duration: float,
    min_gap: float,
    max_gap: float,
) -> list[tuple[float, float]]:
    """Return hallucination spans that are suitable for rescue retranscription."""
    merged = _merge_time_spans(spans)
    normalized: list[tuple[float, float]] = []
    for start, end in merged:
        start = max(0.0, min(float(start), audio_duration))
        end = max(0.0, min(float(end), audio_duration))
        duration = end - start
        if duration <= 0:
            continue
        # Use the same broad eligibility as gap rescue, but allow shorter spans.
        # A single rejected hallucination cue can be shorter than rescue_gap_min_seconds.
        if duration > max_gap:
            # Split very long garbage spans into manageable rescue windows.
            cursor = start
            while cursor < end:
                chunk_end = min(end, cursor + max_gap)
                if chunk_end - cursor >= 0.5:
                    normalized.append((round(cursor, 3), round(chunk_end, 3)))
                if chunk_end >= end:
                    break
                cursor = chunk_end
            continue
        if duration >= 0.5:
            normalized.append((round(start, 3), round(end, 3)))
    return normalized


def _retranscribe_rejected_hallucination_spans(
    *,
    model: Any,
    audio_path: Path,
    whisper_segments: list[dict[str, Any]],
    rejected_subtitles: Sequence[RejectedSubtitle],
    transcription: Mapping[str, Any],
    base_transcribe_kwargs: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Treat filtered hallucination/repetition spans as missing dialogue and rescue them.

    Gap-only rescue originally looked only at empty spaces between Whisper segments.
    Old or noisy audio can fail differently: Whisper fills a real dialogue span with
    repeated garbage, the subtitle hallucination filter removes it, and the final SRT
    has a silent hole. This pass uses the rejected subtitle timing as a rescue target,
    removes the overlapping bad raw segments, and inserts plausible rescue output.
    """
    enabled = bool(transcription.get("rescue_rejected_hallucinations", True))
    mode = _retranscribe_mode(transcription)
    info: dict[str, Any] = {
        "enabled": enabled and mode != "none",
        "candidate_bad_span_count": 0,
        "rescued_segment_count": 0,
        "rescued_word_count": 0,
        "removed_bad_segment_count": 0,
        "rescued_bad_spans": [],
        "skipped_bad_spans": [],
    }
    if not info["enabled"] or not rejected_subtitles:
        return whisper_segments, info

    min_gap = float(transcription.get("rescue_gap_min_seconds", 6.0))
    max_gap = float(transcription.get("rescue_gap_max_seconds", transcription.get("rescue_max_gap_seconds", 30.0)))
    if max_gap <= 0:
        return whisper_segments, info

    audio, sample_rate = _read_mono_16k_wav_as_float32(audio_path)
    audio_duration = len(audio) / float(sample_rate)

    raw_spans = [(float(item.start), float(item.end)) for item in rejected_subtitles]
    spans = _normalize_rescue_spans(raw_spans, audio_duration=audio_duration, min_gap=min_gap, max_gap=max_gap)
    info["candidate_bad_span_count"] = len(spans)
    if not spans:
        return whisper_segments, info

    configured_context = float(transcription.get("rescue_context_seconds", transcription.get("rescue_padding_seconds", 1.0)))
    max_context = float(transcription.get("rescue_max_context_seconds", 2.0))
    if bool(transcription.get("rescue_allow_wide_context", False)):
        context = max(0.0, configured_context)
    else:
        context = max(0.0, min(configured_context, max_context))
    rescue_window_seconds = float(
        transcription.get(
            "rescue_window_seconds",
            min(float(transcription.get("retranscribe_window_seconds", 12.0)), 12.0),
        )
    )
    rescue_overlap_seconds = float(transcription.get("rescue_window_overlap_seconds", 3.0))
    rescue_temperatures = _parse_float_list(transcription.get("rescue_temperature", 0.0), [0.0])
    rescue_whole_gap_fallback = bool(transcription.get("rescue_whole_gap_fallback", True))
    rescue_fallback_context = float(transcription.get("rescue_fallback_context_seconds", configured_context))
    rescue_fallback_max_window = float(transcription.get("rescue_fallback_max_window_seconds", 45.0))
    min_chars = int(transcription.get("rescue_min_chars", 2))
    max_no_speech = float(transcription.get("rescue_max_no_speech_prob", 0.70))
    min_avg_logprob = float(transcription.get("rescue_min_avg_logprob", -1.25))
    retry_kwargs = _prepare_retranscribe_kwargs(transcription, base_transcribe_kwargs)

    logging.info(
        "Retranscribing %d hallucination/repetition span(s) rejected by subtitle filtering.",
        len(spans),
    )

    rescued_segments: list[dict[str, Any]] = []
    for index, (span_start, span_end) in enumerate(spans, start=1):
        windows = _gap_rescue_windows(
            gap_start=span_start,
            gap_end=span_end,
            audio_duration=audio_duration,
            context_seconds=context,
            window_seconds=rescue_window_seconds,
            overlap_seconds=rescue_overlap_seconds,
        )
        fallback_windows: list[tuple[float, float]] = []
        if rescue_whole_gap_fallback:
            fallback_windows = _gap_rescue_fallback_windows(
                gap_start=span_start,
                gap_end=span_end,
                audio_duration=audio_duration,
                context_seconds=rescue_fallback_context,
                max_window_seconds=rescue_fallback_max_window,
            )

        decode_windows: list[tuple[str, float, float]] = [
            ("local", clip_start, clip_end) for (clip_start, clip_end) in windows
        ]
        for fallback_start, fallback_end in fallback_windows:
            if (fallback_start, fallback_end) not in windows:
                decode_windows.append(("whole-span-fallback", fallback_start, fallback_end))

        try:
            all_candidates: list[dict[str, Any]] = []
            logging.info(
                "Hallucination-span retranscribe %d/%d: checking %.2fs–%.2fs with %d window(s).",
                index,
                len(spans),
                span_start,
                span_end,
                len(decode_windows),
            )
            for window_index, (window_kind, clip_start, clip_end) in enumerate(decode_windows, start=1):
                for temp_index, temperature in enumerate(rescue_temperatures, start=1):
                    local_kwargs = dict(retry_kwargs)
                    local_kwargs["temperature"] = float(temperature)
                    logging.info(
                        "Hallucination-span retranscribe %d/%d %s window %d/%d temp %s (%d/%d): %.2fs–%.2fs.",
                        index,
                        len(spans),
                        window_kind,
                        window_index,
                        len(decode_windows),
                        temperature,
                        temp_index,
                        len(rescue_temperatures),
                        clip_start,
                        clip_end,
                    )
                    all_candidates.extend(
                        _transcribe_audio_slice(
                            model=model,
                            audio=audio,
                            sample_rate=sample_rate,
                            clip_start=clip_start,
                            clip_end=clip_end,
                            kwargs=local_kwargs,
                            segment_id_base=3000000 + len(rescued_segments) + len(all_candidates) * 10,
                        )
                    )

            span_rescues, _, skipped = _merge_new_segments_for_gaps(
                base_segments=whisper_segments,
                candidate_segments=all_candidates,
                gaps=[(span_start, span_end)],
                min_chars=min_chars,
                max_no_speech=max_no_speech,
                min_avg_logprob=min_avg_logprob,
                segment_id_base=3000000 + len(rescued_segments),
            )
            if span_rescues:
                rescued_segments.extend(span_rescues)
                info["rescued_bad_spans"].append(
                    {
                        "span_start": round(span_start, 3),
                        "span_end": round(span_end, 3),
                        "windows": [
                            {"clip_start": round(start, 3), "clip_end": round(end, 3), "kind": "local"}
                            for start, end in windows
                        ],
                        "fallback_windows": [
                            {"clip_start": round(start, 3), "clip_end": round(end, 3), "kind": "whole-span-fallback"}
                            for start, end in fallback_windows
                        ],
                        "temperatures": rescue_temperatures,
                        "rescued_segment_count": len(span_rescues),
                        "rescued_text": " ".join(str(item.get("text", "")) for item in span_rescues),
                    }
                )
                logging.info(
                    "Hallucination-span retranscribe recovered %d segment(s): %s",
                    len(span_rescues),
                    " / ".join(str(item.get("text", "")) for item in span_rescues[:3]),
                )
            else:
                info["skipped_bad_spans"].extend(
                    {
                        "span_start": round(span_start, 3),
                        "span_end": round(span_end, 3),
                        "reason": item.get("reason", "no plausible speech recovered"),
                    }
                    for item in skipped
                )
        except Exception as exc:
            logging.warning(
                "Hallucination-span retranscription failed for %.2fs–%.2fs and will be skipped: %s",
                span_start,
                span_end,
                exc,
            )
            info["skipped_bad_spans"].append(
                {"span_start": round(span_start, 3), "span_end": round(span_end, 3), "reason": str(exc)}
            )

    if not rescued_segments:
        return whisper_segments, info

    kept_segments = [
        dict(segment)
        for segment in whisper_segments
        if not _segment_is_inside_any_span(segment, spans)
    ]
    removed_count = len(whisper_segments) - len(kept_segments)
    combined = kept_segments + rescued_segments
    info["removed_bad_segment_count"] = removed_count
    info["rescued_segment_count"] = len(rescued_segments)
    info["rescued_word_count"] = sum(len(item.get("words", []) or []) for item in rescued_segments)
    logging.info(
        "Hallucination-span retranscription removed %d bad raw segment(s) and recovered %d replacement segment(s).",
        removed_count,
        len(rescued_segments),
    )
    return combined, info

def transcribe_audio(
    audio_path: Path,
    model_path: Path,
    transcription: Mapping[str, Any],
    subtitle_settings: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[WordItem], dict[str, Any]]:
    WhisperModel = _import_whisper_model()

    model_kwargs = {
        "device": str(transcription.get("device", "cuda")),
        "device_index": int(transcription.get("device_index", 0)),
        "compute_type": str(transcription.get("compute_type", "float16")),
        "local_files_only": True,
    }
    cpu_threads = int(transcription.get("cpu_threads", 0) or 0)
    if cpu_threads > 0:
        model_kwargs["cpu_threads"] = cpu_threads

    logging.info("Loading Whisper model from %s", model_path)
    try:
        model = WhisperModel(str(model_path), **model_kwargs)
    except Exception as exc:
        raise TranscriptionError(f"Could not load the Whisper model: {exc}") from exc

    language_setting = str(transcription.get("source_language", "auto")).strip()
    language = None if not language_setting or language_setting.casefold() == "auto" else language_setting

    vad_parameters = {
        "min_silence_duration_ms": int(
            transcription.get("vad_min_silence_ms", 500)
        )
    }
    initial_prompt = str(transcription.get("initial_prompt", "")).strip() or None

    requested = {
        "language": language,
        "task": "transcribe",
        "beam_size": int(transcription.get("beam_size", 5)),
        "best_of": int(transcription.get("best_of", 5)),
        "temperature": float(transcription.get("temperature", 0.0)),
        "vad_filter": bool(transcription.get("vad_filter", True)),
        "vad_parameters": vad_parameters,
        "word_timestamps": bool(transcription.get("word_timestamps", True)),
        "condition_on_previous_text": bool(
            transcription.get("condition_on_previous_text", True)
        ),
        "initial_prompt": initial_prompt,
        "log_progress": True,
    }
    transcribe_kwargs = _filtered_kwargs(model.transcribe, requested)

    logging.info("Transcribing extracted audio")
    try:
        segment_generator, info = model.transcribe(str(audio_path), **transcribe_kwargs)
        whisper_segments = []
        for segment in segment_generator:
            converted = _segment_from_faster_whisper(
                segment,
                segment_id=int(segment.id),
                time_offset=0.0,
            )
            if converted:
                whisper_segments.append(converted)

        whisper_segments, rescue_info = _retranscribe_missing_dialogue(
            model=model,
            audio_path=audio_path,
            whisper_segments=whisper_segments,
            transcription=transcription,
            base_transcribe_kwargs=transcribe_kwargs,
        )
        whisper_segments, words = _normalize_segment_ids_and_words(whisper_segments)

        # Second rescue phase: if the subtitle-level hallucination filter would
        # delete repeated garbage, treat those spans like missing dialogue and try
        # to retranscribe them before the transcript JSON is finalized.
        hallucination_rescue_info: dict[str, Any] = {
            "enabled": False,
            "candidate_bad_span_count": 0,
            "rescued_segment_count": 0,
            "rescued_word_count": 0,
            "removed_bad_segment_count": 0,
            "rescued_bad_spans": [],
            "skipped_bad_spans": [],
        }
        if subtitle_settings is not None and bool(transcription.get("rescue_rejected_hallucinations", True)):
            preview_segments = segment_words(words, str(getattr(info, "language", "") or ""), subtitle_settings)
            _accepted_preview, rejected_preview, _repaired_preview = filter_hallucinated_subtitles(
                preview_segments,
                words,
                subtitle_settings,
            )
            if rejected_preview:
                whisper_segments, hallucination_rescue_info = _retranscribe_rejected_hallucination_spans(
                    model=model,
                    audio_path=audio_path,
                    whisper_segments=whisper_segments,
                    rejected_subtitles=rejected_preview,
                    transcription=transcription,
                    base_transcribe_kwargs=transcribe_kwargs,
                )
                whisper_segments, words = _normalize_segment_ids_and_words(whisper_segments)
        rescue_info["rejected_hallucination_rescue"] = hallucination_rescue_info
    except Exception as exc:
        raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc
    finally:
        # Release the CUDA model before the translation phase loads Qwen.
        try:
            del model
        except UnboundLocalError:
            pass

    if not whisper_segments:
        raise TranscriptionError("Whisper returned no speech segments.")

    # Some model/version combinations may omit word timings despite the request.
    if not words:
        logging.warning(
            "Whisper returned no word timestamps; using its segment text as fallback units."
        )
        for segment in whisper_segments:
            words.append(
                WordItem(
                    start=segment["start"],
                    end=segment["end"],
                    text=segment["text"],
                    probability=None,
                    source_segment_id=segment["id"],
                )
            )

    info_payload = {
        "language": str(getattr(info, "language", language or "unknown")),
        "language_probability": round(
            _safe_float(getattr(info, "language_probability", 0.0)), 5
        ),
        "duration": round(_safe_float(getattr(info, "duration", 0.0)), 3),
        "duration_after_vad": round(
            _safe_float(getattr(info, "duration_after_vad", 0.0)), 3
        ),
        "gap_rescue": rescue_info,
        "retranscription": rescue_info,
    }
    return whisper_segments, words, info_payload


# ---------------------------------------------------------------------------
# Subtitle-aware resegmentation
# ---------------------------------------------------------------------------


def _language_uses_spaces(language: str) -> bool:
    return language.casefold().split("-")[0] not in NO_SPACE_LANGUAGES


def join_word_texts(words: Sequence[WordItem], language: str) -> str:
    if not words:
        return ""

    use_spaces = _language_uses_spaces(language)
    result = ""
    for word in words:
        token = word.text.strip()
        if not token:
            continue

        if not result:
            result = token
            continue

        if not use_spaces:
            result += token
        elif token[0] in CLOSING_PUNCTUATION:
            result += token
        elif result[-1] in OPENING_PUNCTUATION:
            result += token
        elif word.text[:1].isspace():
            result += " " + token
        else:
            result += " " + token

    result = re.sub(r"\s+", " ", result).strip()
    result = re.sub(r"\s+([,.;:!?，。！？；：])", r"\1", result)
    return result


def _visible_length(text: str) -> int:
    return len(re.sub(r"\s+", " ", text).strip())


def _is_sentence_end(text: str) -> bool:
    stripped = text.rstrip('"\'”’»）】」』')
    return bool(stripped) and stripped[-1] in SENTENCE_END


def _is_soft_break(text: str) -> bool:
    stripped = text.rstrip('"\'”’»）】」』')
    return bool(stripped) and stripped[-1] in SOFT_PUNCTUATION


def _duration(words: Sequence[WordItem]) -> float:
    return max(0.0, words[-1].end - words[0].start) if words else 0.0


def _split_oversized_group(
    words: Sequence[WordItem],
    language: str,
    max_chars_total: int,
    max_duration: float,
) -> list[list[WordItem]]:
    """Split a group at the strongest sensible boundary near its midpoint."""
    pending = [list(words)]
    output: list[list[WordItem]] = []

    while pending:
        group = pending.pop(0)
        text = join_word_texts(group, language)
        if len(group) <= 1 or (
            _visible_length(text) <= max_chars_total
            and _duration(group) <= max_duration
        ):
            output.append(group)
            continue

        target = len(group) / 2
        candidates: list[tuple[float, int]] = []
        for index in range(1, len(group)):
            previous = group[index - 1]
            current = group[index]
            gap = current.start - previous.end
            score = abs(index - target)
            if gap >= 0.25:
                score -= 3.0
            if _is_sentence_end(previous.text):
                score -= 4.0
            elif _is_soft_break(previous.text):
                score -= 2.0
            candidates.append((score, index))

        split_index = min(candidates, key=lambda item: item[0])[1]
        left = group[:split_index]
        right = group[split_index:]
        if not left or not right:
            output.append(group)
            continue
        pending.insert(0, right)
        pending.insert(0, left)

    return output


def segment_words(
    words: Sequence[WordItem],
    language: str,
    subtitle_settings: Mapping[str, Any],
) -> list[SubtitleSegment]:
    if not words:
        return []

    max_chars_total = int(subtitle_settings.get("max_chars_total", 84))
    max_duration = float(subtitle_settings.get("max_duration", 7.0))
    min_duration = float(subtitle_settings.get("min_duration", 1.0))
    sentence_pause = float(subtitle_settings.get("sentence_pause", 0.65))
    hard_pause = float(subtitle_settings.get("hard_pause", 1.2))
    min_gap = float(subtitle_settings.get("min_gap", 0.08))

    groups: list[list[WordItem]] = []
    current: list[WordItem] = []

    for index, word in enumerate(words):
        current.append(word)
        next_word = words[index + 1] if index + 1 < len(words) else None
        current_text = join_word_texts(current, language)
        current_duration = _duration(current)

        if next_word is None:
            groups.append(current)
            current = []
            break

        gap = max(0.0, next_word.start - word.end)
        sentence_end = _is_sentence_end(word.text)
        soft_break = _is_soft_break(word.text)
        too_long = current_duration >= max_duration
        near_char_limit = _visible_length(current_text) >= max_chars_total
        projected = join_word_texts([*current, next_word], language)
        projected_too_long = _visible_length(projected) > max_chars_total

        should_break = False
        if gap >= hard_pause:
            should_break = True
        elif sentence_end and current_duration >= min_duration and gap >= sentence_pause:
            should_break = True
        elif sentence_end and current_duration >= min_duration and projected_too_long:
            should_break = True
        elif soft_break and current_duration >= min_duration and projected_too_long:
            should_break = True
        elif near_char_limit or projected_too_long or too_long:
            should_break = True

        if should_break:
            groups.append(current)
            current = []

    # Enforce hard limits using punctuation and pause-aware splitting.
    split_groups: list[list[WordItem]] = []
    for group in groups:
        split_groups.extend(
            _split_oversized_group(
                group,
                language=language,
                max_chars_total=max_chars_total,
                max_duration=max_duration,
            )
        )

    # Merge tiny fragments when doing so remains within the hard limits.
    merged: list[list[WordItem]] = []
    for group in split_groups:
        if not merged:
            merged.append(group)
            continue

        text = join_word_texts(group, language)
        previous = merged[-1]
        combined = previous + group
        combined_text = join_word_texts(combined, language)
        gap = max(0.0, group[0].start - previous[-1].end)
        tiny = _duration(group) < min_duration or _visible_length(text) <= 4
        can_merge = (
            _visible_length(combined_text) <= max_chars_total
            and _duration(combined) <= max_duration
            and gap < hard_pause
        )
        if tiny and can_merge:
            merged[-1] = combined
        else:
            merged.append(group)

    result: list[SubtitleSegment] = []
    word_cursor = 0
    previous_end = 0.0
    for segment_id, group in enumerate(merged, start=1):
        start = max(group[0].start, previous_end + min_gap if result else group[0].start)
        end = max(group[-1].end, start + 0.10)
        text = join_word_texts(group, language)
        result.append(
            SubtitleSegment(
                id=segment_id,
                start=round(start, 3),
                end=round(end, 3),
                source_text=text,
                word_start=word_cursor,
                word_end=word_cursor + len(group) - 1,
            )
        )
        word_cursor += len(group)
        previous_end = end

    return result



# ---------------------------------------------------------------------------
# Hallucination detection and filtering
# ---------------------------------------------------------------------------


def _analysis_text(text: str) -> str:
    """Return a punctuation/spacing-free form suitable for repetition analysis."""
    return "".join(
        char
        for char in text.casefold()
        if not char.isspace() and char not in CLOSING_PUNCTUATION and char not in OPENING_PUNCTUATION
    )


def _smallest_repeating_unit(text: str, max_unit: int = 12) -> tuple[str, float]:
    """Find the short prefix that explains the largest share of *text*."""
    if not text:
        return "", 0.0
    best_unit = text
    best_ratio = 0.0
    upper = min(max_unit, max(1, len(text) // 2))
    for size in range(1, upper + 1):
        unit = text[:size]
        repeated = (unit * ((len(text) + size - 1) // size))[: len(text)]
        matches = sum(a == b for a, b in zip(text, repeated))
        ratio = matches / len(text)
        if ratio > best_ratio or (math.isclose(ratio, best_ratio) and size < len(best_unit)):
            best_unit = unit
            best_ratio = ratio
    return best_unit, best_ratio


def _longest_same_character_run(text: str) -> int:
    longest = current = 0
    previous = None
    for char in text:
        if char == previous:
            current += 1
        else:
            previous = char
            current = 1
        longest = max(longest, current)
    return longest


def _segment_probabilities(
    segment: SubtitleSegment,
    words: Sequence[WordItem],
) -> tuple[float | None, float | None]:
    selected = words[segment.word_start : segment.word_end + 1]
    probabilities = [
        float(word.probability)
        for word in selected
        if word.probability is not None and math.isfinite(float(word.probability))
    ]
    if not probabilities:
        return None, None
    return sum(probabilities) / len(probabilities), min(probabilities)


def _hallucination_metrics(
    segment: SubtitleSegment,
    words: Sequence[WordItem],
) -> dict[str, Any]:
    text = _analysis_text(segment.source_text)
    length = len(text)
    duration = max(0.10, segment.end - segment.start)
    unit, repeated_ratio = _smallest_repeating_unit(text)
    average_probability, minimum_probability = _segment_probabilities(segment, words)
    return {
        "analysis_length": length,
        "duration": round(duration, 3),
        "characters_per_second": round(length / duration, 3),
        "unique_character_ratio": round(len(set(text)) / length, 4) if length else 0.0,
        "repeating_unit": unit,
        "repeating_unit_length": len(unit),
        "repeating_pattern_ratio": round(repeated_ratio, 4),
        "longest_same_character_run": _longest_same_character_run(text),
        "average_word_probability": (
            round(average_probability, 5) if average_probability is not None else None
        ),
        "minimum_word_probability": (
            round(minimum_probability, 5) if minimum_probability is not None else None
        ),
    }


def _hallucination_reasons(
    segment: SubtitleSegment,
    metrics: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> list[str]:
    """Return reasons that a source subtitle is almost certainly synthetic repetition."""
    length = int(metrics["analysis_length"])
    cps = float(metrics["characters_per_second"])
    unique_ratio = float(metrics["unique_character_ratio"])
    repeated_ratio = float(metrics["repeating_pattern_ratio"])
    unit_length = int(metrics["repeating_unit_length"])
    longest_run = int(metrics["longest_same_character_run"])
    average_probability = metrics.get("average_word_probability")

    min_repetition_length = int(settings.get("hallucination_min_repetition_length", 12))
    max_unique_ratio = float(settings.get("hallucination_max_unique_ratio", 0.25))
    min_repeated_ratio = float(settings.get("hallucination_min_repeated_ratio", 0.75))
    max_source_cps = float(settings.get("hallucination_max_source_cps", 35.0))
    extreme_source_cps = float(settings.get("hallucination_extreme_source_cps", 60.0))
    max_unit_length = int(settings.get("hallucination_max_unit_length", 4))
    min_same_character_run = int(settings.get("hallucination_min_same_char_run", 10))
    low_probability = float(settings.get("hallucination_low_probability", 0.35))

    reasons: list[str] = []

    # Strong repeated-pattern signature, such as いいいいいい... .
    if (
        length >= min_repetition_length
        and unique_ratio <= max_unique_ratio
        and repeated_ratio >= min_repeated_ratio
        and unit_length <= max_unit_length
    ):
        reasons.append("low-diversity repeated pattern")

    if length >= min_repetition_length and longest_run >= min_same_character_run:
        reasons.append("long repeated-character run")

    # Implausible source reading rate. Require repetition or weak confidence for the
    # ordinary threshold, but reject extraordinarily impossible rates on their own.
    if length >= min_repetition_length and cps >= extreme_source_cps:
        reasons.append("extreme source characters-per-second")
    elif (
        length >= min_repetition_length
        and cps >= max_source_cps
        and (repeated_ratio >= min_repeated_ratio or unique_ratio <= max_unique_ratio)
    ):
        reasons.append("implausible source characters-per-second")

    if (
        length >= min_repetition_length
        and average_probability is not None
        and float(average_probability) < low_probability
        and repeated_ratio >= min_repeated_ratio
    ):
        reasons.append("low-confidence repeated text")

    return reasons


def _trim_repeated_edge_runs(text: str, minimum_run: int = 10) -> tuple[str, list[str]]:
    """Remove pathological same-character runs from the start or end of a cue."""
    repaired = text.strip()
    changes: list[str] = []
    prefix = re.match(rf"^(.)\1{{{minimum_run - 1},}}", repaired, flags=re.DOTALL)
    if prefix:
        repaired = repaired[prefix.end() :].lstrip(" ,.;:、。！？!?…-")
        changes.append("removed repeated prefix")
    suffix = re.search(rf"(.)\1{{{minimum_run - 1},}}$", repaired, flags=re.DOTALL)
    if suffix:
        repaired = repaired[: suffix.start()].rstrip(" ,.;:、。！？!?…-")
        changes.append("removed repeated suffix")
    return repaired.strip(), changes


def filter_hallucinated_subtitles(
    segments: Sequence[SubtitleSegment],
    words: Sequence[WordItem],
    subtitle_settings: Mapping[str, Any],
) -> tuple[list[SubtitleSegment], list[RejectedSubtitle], list[RepairedSubtitle]]:
    """Remove pathological Whisper repetition while retaining an audit trail."""
    if not bool(subtitle_settings.get("filter_hallucinations", True)):
        return list(segments), [], []

    rejected: list[RejectedSubtitle] = []
    repaired_segments: list[RepairedSubtitle] = []
    accepted: list[SubtitleSegment] = []
    exact_history: list[str] = []
    dominant_history: list[str] = []
    consecutive_threshold = int(
        subtitle_settings.get("hallucination_consecutive_repeat_count", 3)
    )

    for segment in segments:
        metrics = _hallucination_metrics(segment, words)
        reasons = _hallucination_reasons(segment, metrics, subtitle_settings)
        normalized = _analysis_text(segment.source_text)
        dominant = str(metrics.get("repeating_unit", ""))

        # Catch the same suspicious cue repeated across multiple adjacent subtitles.
        exact_history.append(normalized)
        dominant_history.append(dominant)
        exact_history = exact_history[-consecutive_threshold:]
        dominant_history = dominant_history[-consecutive_threshold:]

        if (
            len(normalized) >= 8
            and len(exact_history) == consecutive_threshold
            and len(set(exact_history)) == 1
        ):
            reasons.append("same text repeated across consecutive subtitles")

        if (
            int(metrics.get("analysis_length", 0)) >= 12
            and float(metrics.get("repeating_pattern_ratio", 0.0)) >= 0.75
            and len(dominant_history) == consecutive_threshold
            and dominant
            and len(set(dominant_history)) == 1
        ):
            reasons.append("same repeated pattern across consecutive subtitles")

        reasons = list(dict.fromkeys(reasons))
        if reasons:
            repaired_text, repairs = _trim_repeated_edge_runs(
                segment.source_text,
                int(subtitle_settings.get("hallucination_min_same_char_run", 10)),
            )
            if repairs and len(_analysis_text(repaired_text)) >= 4:
                repaired_candidate = SubtitleSegment(
                    id=segment.id,
                    start=segment.start,
                    end=segment.end,
                    source_text=repaired_text,
                    word_start=segment.word_start,
                    word_end=segment.word_end,
                    translated_text=segment.translated_text,
                )
                repaired_metrics = _hallucination_metrics(repaired_candidate, words)
                repaired_reasons = _hallucination_reasons(
                    repaired_candidate, repaired_metrics, subtitle_settings
                )
                residual_run = _longest_same_character_run(_analysis_text(repaired_text))
                if not repaired_reasons and residual_run < 5:
                    repaired_segments.append(
                        RepairedSubtitle(
                            original_id=segment.id,
                            start=segment.start,
                            end=segment.end,
                            original_text=segment.source_text,
                            repaired_text=repaired_text,
                            repair="; ".join(repairs),
                        )
                    )
                    accepted.append(repaired_candidate)
                    logging.warning(
                        "Repaired probable Whisper hallucination at %.3f-%.3f: %r -> %r",
                        segment.start,
                        segment.end,
                        segment.source_text[:80],
                        repaired_text[:80],
                    )
                    continue

            rejected.append(
                RejectedSubtitle(
                    original_id=segment.id,
                    start=segment.start,
                    end=segment.end,
                    source_text=segment.source_text,
                    reasons=reasons,
                    metrics=dict(metrics),
                )
            )
            logging.warning(
                "Filtered probable Whisper hallucination at %.3f-%.3f: %r (%s)",
                segment.start,
                segment.end,
                segment.source_text[:80],
                "; ".join(reasons),
            )
            continue

        accepted.append(segment)

    # Keep subtitle IDs contiguous for translation and SRT output.
    renumbered = [
        SubtitleSegment(
            id=index,
            start=segment.start,
            end=segment.end,
            source_text=segment.source_text,
            word_start=segment.word_start,
            word_end=segment.word_end,
            translated_text=segment.translated_text,
        )
        for index, segment in enumerate(accepted, start=1)
    ]
    return renumbered, rejected, repaired_segments


# ---------------------------------------------------------------------------
# SRT output
# ---------------------------------------------------------------------------


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_source_srt(
    path: Path,
    segments: Sequence[SubtitleSegment],
    encoding: str,
) -> None:
    blocks = []
    for segment in segments:
        blocks.append(
            f"{segment.id}\n"
            f"{_srt_timestamp(segment.start)} --> {_srt_timestamp(segment.end)}\n"
            f"{segment.source_text}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding=encoding, newline="\n")


# ---------------------------------------------------------------------------
# Public YAAST interface
# ---------------------------------------------------------------------------


def transcribe_media(
    media_path: Path,
    json_path: Path,
    work_dir: Path,
    model_path: Path,
    settings: dict[str, Any],
) -> Path:
    """Transcribe one media file and write YAAST's intermediate JSON."""
    logging.info("transcribe.py build: %s", TRANSCRIBE_BUILD)
    media_path = _path(media_path)
    json_path = _path(json_path)
    work_dir = _path(work_dir)
    model_path = _path(model_path)

    if not media_path.is_file():
        raise TranscriptionError(f"Input media does not exist: {media_path}")
    if not model_path.is_dir():
        raise TranscriptionError(f"Whisper model directory does not exist: {model_path}")

    transcription = settings.get("transcription", {})
    subtitle_settings = settings.get("subtitles", {})
    general = settings.get("general", {})
    if not isinstance(transcription, Mapping) or not isinstance(subtitle_settings, Mapping):
        raise TranscriptionError("Invalid transcription settings received from yaast.py")

    ffmpeg_path = _resolve_executable(
        str(transcription.get("ffmpeg_path", "ffmpeg")), "ffmpeg"
    )
    ffprobe_path = _resolve_executable(
        str(transcription.get("ffprobe_path", "ffprobe")), "ffprobe"
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    audio_path = work_dir / "extracted_audio.wav"

    probe = probe_media(media_path, ffprobe_path)
    audio_streams = list_audio_streams(probe)
    selected = select_audio_stream(
        audio_streams, transcription.get("audio_track", "auto")
    )
    logging.info(
        "Selected audio track %d: language=%s codec=%s channels=%d title=%s%s",
        selected.relative_index,
        selected.language,
        selected.codec_name,
        selected.channels,
        selected.title or "(untitled)",
        " [commentary]" if selected.commentary else "",
    )

    sample_rate = int(transcription.get("audio_sample_rate", 16000))
    channels = int(transcription.get("audio_channels", 1))
    try:
        extract_audio(
            media_path,
            audio_path,
            selected,
            ffmpeg_path,
            sample_rate,
            channels,
        )
        whisper_segments, words, transcription_info = transcribe_audio(
            audio_path,
            model_path,
            transcription,
            subtitle_settings,
        )
    finally:
        # The WAV is reproducible and can be very large, so do not retain it.
        try:
            audio_path.unlink(missing_ok=True)
        except OSError as exc:
            logging.warning("Could not delete temporary WAV %s: %s", audio_path, exc)

    detected_language = transcription_info["language"]
    subtitle_segments = segment_words(words, detected_language, subtitle_settings)
    subtitle_segments, rejected_subtitles, repaired_subtitles = filter_hallucinated_subtitles(
        subtitle_segments, words, subtitle_settings
    )
    if not subtitle_segments:
        raise TranscriptionError("No subtitle segments could be created from the transcript.")

    format_info = probe.get("format", {}) if isinstance(probe.get("format"), Mapping) else {}
    source_srt_path = settings.get("source_srt_path")
    source_srt_written = False
    if bool(general.get("write_source_srt", False)) and source_srt_path:
        source_srt = _path(str(source_srt_path))
        write_source_srt(
            source_srt,
            subtitle_segments,
            str(subtitle_settings.get("encoding", "utf-8-sig")),
        )
        source_srt_written = True
        logging.info("Wrote source-language SRT: %s", source_srt)

    payload: dict[str, Any] = {
        "schema": "smartsub-transcript",
        "schema_version": TRANSCRIBE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(media_path),
            "filename": media_path.name,
            "size_bytes": media_path.stat().st_size,
            "duration": _safe_float(format_info.get("duration")),
            "format_name": str(format_info.get("format_name", "")),
        },
        "audio": {
            "selected_track": asdict(selected),
            "available_tracks": [asdict(stream) for stream in audio_streams],
            "extraction": {
                "sample_rate": sample_rate,
                "channels": channels,
                "codec": "pcm_s16le",
            },
        },
        "transcription": {
            "engine": "faster-whisper",
            "build": TRANSCRIBE_BUILD,
            "model_path": str(model_path),
            "requested_language": str(
                transcription.get("source_language", "auto")
            ),
            **transcription_info,
            "settings": dict(transcription),
            "raw_segments": whisper_segments,
        },
        "subtitles": {
            "settings": dict(subtitle_settings),
            "source_srt_written": source_srt_written,
            "segments": [asdict(segment) for segment in subtitle_segments],
            "hallucination_filter": {
                "enabled": bool(subtitle_settings.get("filter_hallucinations", True)),
                "rejected_count": len(rejected_subtitles),
                "rejected_segments": [asdict(segment) for segment in rejected_subtitles],
                "repaired_count": len(repaired_subtitles),
                "repaired_segments": [asdict(segment) for segment in repaired_subtitles],
            },
        },
        "words": [asdict(word) for word in words],
    }

    _write_json_atomic(json_path, payload)
    logging.info(
        "Wrote transcript JSON with %d words, %d subtitle segments, %d filtered hallucination(s), and %d repaired cue(s): %s",
        len(words),
        len(subtitle_segments),
        len(rejected_subtitles),
        len(repaired_subtitles),
        json_path,
    )
    return json_path


if __name__ == "__main__":
    raise SystemExit(
        "transcribe.py is a YAAST module. Run yaast.py rather than this file directly."
    )
