#!/usr/bin/env python3
"""SmartSub transcript processing stage.

Reads a SmartSub transcript JSON, aligns words with speaker diarization, and
resegments the source transcript around speaker turns and complete sentences.

Default diarization model:
    pyannote/speaker-diarization-community-1

The module exposes ``process_transcript`` for later integration with smartsub.py
and also works as a standalone command-line utility.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

# Stable rollback after speaker-change splitting proved too aggressive on old anime audio.
PROCESS_BUILD = "0.2.14-stable-boundary-rollback-build-fix-2026-07-07"
DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
LOGGER = logging.getLogger("yaast.process")


class ProcessingError(RuntimeError):
    """Raised when transcript processing cannot be completed."""


@dataclass
class Word:
    index: int
    start: float
    end: float
    text: str
    probability: float | None
    source_segment_id: int | None
    speaker: str | None = None


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass
class SentenceUnit:
    start: float
    end: float
    text: str
    word_start: int
    word_end: int
    speaker: str | None
    complete_sentence: bool


@dataclass
class ProcessedSegment:
    id: int
    start: float
    end: float
    source_text: str
    word_start: int
    word_end: int
    speaker: str | None = None
    sentence_complete: bool = True


@dataclass
class ProcessingSettings:
    diarization_enabled: bool = True
    diarization_model: str = DEFAULT_DIARIZATION_MODEL
    diarization_device: str = "auto"
    min_speakers: int | None = None
    max_speakers: int | None = None
    sentence_pause: float = 0.65
    hard_pause: float = 1.20
    max_chars_total: int = 84
    max_duration: float = 7.0
    min_duration: float = 0.80
    min_gap: float = 0.08
    merge_gap: float = 0.35
    preserve_complete_sentences: bool = True
    diarization_model_dir: str = ""
    orphan_confidence_threshold: float = 0.20
    orphan_gap_threshold: float = 3.0
    raw_boundary_split_gap: float = 0.50
    raw_boundary_min_chars: int = 4
    reaction_phrase_split: bool = True
    reaction_phrase_min_prefix_chars: int = 6
    reaction_phrase_min_gap: float = 0.08


_SENTENCE_END_RE = re.compile(r"(?:[。！？!?…]|(?<!\.)\.(?!\.))(?:[」』）)\]】》〉〕〗〙〛'\"]*)$")
_SOFT_BREAK_RE = re.compile(r"[、，,：:；;](?:[」』）)\]】》〉〕〗〙〛'\"]*)$")
_CLOSING_PUNCT = set("。！？!?…、，,：:；;」』）)]】》〉〕〗〙〛'\"")
_OPENING_PUNCT = set("「『（([【《〈〔〖〘〚'\"")

# Short replies/reaction words that Whisper often glues onto the previous
# speaker's sentence when punctuation is absent. These are intentionally
# conservative: they are common standalone responses in dialogue and usually
# become bad English when attached to the previous line.
_REACTION_PHRASES = (
    "そ、そうか",
    "そ、そう",
    "そうか",
    "そうなの",
    "そうだな",
    "そうね",
    "そう",
    "え?",
    "え？",
    "えっ",
    "えぇ",
    "ええ",
    "えー",
    "えぇー",
    "ん?",
    "ん？",
    "ああ",
    "あー",
    "うん",
    "いや",
    "はい",
    "よし",
    "次",
    "は?",
    "は？",
    "なに",
    "何",
    "なんだ",
    "おい",
    "こら",
    "待て",
    "ずるい",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_text(text: Any) -> str:
    value = str(text or "").replace("\u3000", " ")
    value = re.sub(r"[ \t\r\f\v]+", " ", value)
    return value.strip()


def _join_word_texts(words: Sequence[Word]) -> str:
    """Join Whisper tokens without damaging Japanese or Latin spacing."""
    if not words:
        return ""
    text = "".join(word.text for word in words)
    text = re.sub(r"[ \t]+", " ", text).strip()
    text = re.sub(r"\s+([。！？!?…、，,：:；;」』）)\]】》〉〕〗〙〛])", r"\1", text)
    text = re.sub(r"([「『（(\[【《〈〔〖〘〚])\s+", r"\1", text)
    return text


def _visible_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search(text.strip()))


def _ends_soft_break(text: str) -> bool:
    return bool(_SOFT_BREAK_RE.search(text.strip()))


def _match_key(text: str) -> str:
    """Normalize text for short phrase matching without changing stored text."""
    value = _clean_text(text)
    value = re.sub(r"\s+", "", value)
    value = value.replace("！", "!").replace("？", "?")
    return value


def _looks_like_reaction_start(text: str) -> bool:
    key = _match_key(text)
    return any(key.startswith(_match_key(phrase)) for phrase in _REACTION_PHRASES)


def _tail_starts_reaction(words: Sequence[Word], start: int, max_words: int = 8) -> bool:
    preview = _join_word_texts(words[start : min(len(words), start + max_words)])
    return _looks_like_reaction_start(preview)


def _range_gap(left: Sequence[Word], right: Sequence[Word]) -> float:
    if not left or not right:
        return 0.0
    return max(0.0, right[0].start - left[-1].end)


def _should_split_reaction_suffix(
    left_words: Sequence[Word],
    right_words: Sequence[Word],
    settings: ProcessingSettings,
) -> bool:
    if not settings.reaction_phrase_split or not left_words or not right_words:
        return False
    left_text = _join_word_texts(left_words)
    if _visible_length(left_text) < settings.reaction_phrase_min_prefix_chars:
        return False
    if not _tail_starts_reaction(list(right_words), 0):
        return False

    left_speaker = _speaker_for_range(left_words)
    right_speaker = _speaker_for_range(right_words[: min(len(right_words), 8)])
    if left_speaker and right_speaker and left_speaker != right_speaker:
        return True

    gap = _range_gap(left_words, right_words)
    source_boundary = left_words[-1].source_segment_id != right_words[0].source_segment_id
    if gap >= settings.reaction_phrase_min_gap:
        return True
    if source_boundary and gap >= max(0.0, settings.min_gap):
        return True

    # If there is no useful diarization, still allow a very conservative split
    # when a long punctuation-free line has an obvious standalone reaction
    # appended to its end. This catches ASR lines such as
    # "...もちろん夜のお世話もそ、そうか" while avoiding short phrases at
    # the beginning of an ordinary sentence.
    if not left_speaker and not right_speaker and _visible_length(left_text) >= 14:
        return True
    return False


def _split_reaction_suffix_units(
    units: Sequence[SentenceUnit],
    words: Sequence[Word],
    settings: ProcessingSettings,
) -> list[SentenceUnit]:
    if not settings.reaction_phrase_split:
        return list(units)

    by_index = {word.index: word for word in words}
    output: list[SentenceUnit] = []
    for unit in units:
        selected = [by_index[index] for index in range(unit.word_start, unit.word_end + 1) if index in by_index]
        if len(selected) <= 1:
            output.append(unit)
            continue

        split_at: int | None = None
        for offset in range(1, len(selected)):
            left_words = selected[:offset]
            right_words = selected[offset:]
            if _should_split_reaction_suffix(left_words, right_words, settings):
                split_at = offset
                break

        if split_at is None:
            output.append(unit)
            continue

        left_words = selected[:split_at]
        right_words = selected[split_at:]
        left_text = _join_word_texts(left_words)
        right_text = _join_word_texts(right_words)
        if left_text:
            output.append(
                SentenceUnit(
                    start=left_words[0].start,
                    end=left_words[-1].end,
                    text=left_text,
                    word_start=left_words[0].index,
                    word_end=left_words[-1].index,
                    speaker=_speaker_for_range(left_words),
                    complete_sentence=_ends_sentence(left_text),
                )
            )
        if right_text:
            output.append(
                SentenceUnit(
                    start=right_words[0].start,
                    end=right_words[-1].end,
                    text=right_text,
                    word_start=right_words[0].index,
                    word_end=right_words[-1].index,
                    speaker=_speaker_for_range(right_words),
                    complete_sentence=_ends_sentence(right_text),
                )
            )
    return output


def _word_overlap(word: Word, turn: SpeakerTurn) -> float:
    return max(0.0, min(word.end, turn.end) - max(word.start, turn.start))


def _speaker_at_time(time_value: float, turns: Sequence[SpeakerTurn]) -> str | None:
    best: SpeakerTurn | None = None
    best_distance = math.inf
    for turn in turns:
        if turn.start <= time_value <= turn.end:
            return turn.speaker
        distance = min(abs(time_value - turn.start), abs(time_value - turn.end))
        if distance < best_distance:
            best = turn
            best_distance = distance
    return best.speaker if best is not None and best_distance <= 0.35 else None


def assign_speakers_to_words(words: Sequence[Word], turns: Sequence[SpeakerTurn]) -> list[Word]:
    if not turns:
        return [copy.copy(word) for word in words]

    assigned: list[Word] = []
    turn_cursor = 0
    for original in words:
        word = copy.copy(original)
        while turn_cursor < len(turns) and turns[turn_cursor].end < word.start:
            turn_cursor += 1

        candidates: list[tuple[float, SpeakerTurn]] = []
        index = max(0, turn_cursor - 1)
        while index < len(turns) and turns[index].start <= word.end:
            overlap = _word_overlap(word, turns[index])
            if overlap > 0:
                candidates.append((overlap, turns[index]))
            index += 1

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            word.speaker = candidates[0][1].speaker
        else:
            word.speaker = _speaker_at_time((word.start + word.end) / 2.0, turns)
        assigned.append(word)
    return assigned


def _extract_audio_to_wav(source: Path, wav_path: Path, ffmpeg_path: str, audio_stream: int | None) -> None:
    command = [ffmpeg_path, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source)]
    if audio_stream is not None:
        command += ["-map", f"0:{audio_stream}"]
    else:
        command += ["-map", "0:a:0"]
    command += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ProcessingError(f"Could not run ffmpeg at {ffmpeg_path!r}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "unknown ffmpeg error").strip()
        raise ProcessingError(f"Audio extraction failed: {detail}")


def _load_pcm_wav_as_waveform(audio_path: Path, torch_module: Any) -> dict[str, Any]:
    """Load SmartSub's extracted PCM WAV without TorchCodec.

    ``_extract_audio_to_wav`` always creates mono, 16 kHz, signed 16-bit PCM.
    Reading it here and passing a waveform dictionary to pyannote avoids its
    optional TorchCodec/FFmpeg decoder path entirely.
    """
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            compression = wav_file.getcomptype()
            frame_count = wav_file.getnframes()
            raw_audio = wav_file.readframes(frame_count)
    except (OSError, wave.Error) as exc:
        raise ProcessingError(f"Could not read extracted WAV {audio_path}: {exc}") from exc

    if compression != "NONE":
        raise ProcessingError(
            f"Expected uncompressed PCM WAV for diarization, but found {compression!r}."
        )
    if sample_width != 2:
        raise ProcessingError(
            f"Expected 16-bit PCM WAV for diarization, but found {sample_width * 8}-bit audio."
        )
    if channels < 1:
        raise ProcessingError("Extracted WAV contains no audio channels.")
    if not raw_audio:
        raise ProcessingError("Extracted WAV contains no audio samples.")

    try:
        import numpy as np
    except ImportError as exc:
        raise ProcessingError(
            "Loading diarization audio requires NumPy, which is normally installed with "
            "pyannote.audio. Install it with 'pip install numpy'."
        ) from exc

    samples = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32)
    if samples.size % channels != 0:
        raise ProcessingError("Extracted WAV has an invalid interleaved sample count.")
    samples /= 32768.0
    if channels == 1:
        samples = samples.reshape(1, -1)
    else:
        samples = samples.reshape(-1, channels).T

    waveform = torch_module.from_numpy(samples.copy()).contiguous()
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def _annotation_to_turns(annotation: Any) -> list[SpeakerTurn]:
    turns: list[SpeakerTurn] = []
    if annotation is None:
        return turns
    try:
        iterator = annotation.itertracks(yield_label=True)
    except AttributeError as exc:
        raise ProcessingError("The diarization result did not contain an iterable annotation.") from exc
    for segment, _track, speaker in iterator:
        start = float(segment.start)
        end = float(segment.end)
        if end > start:
            turns.append(SpeakerTurn(start=start, end=end, speaker=str(speaker)))
    turns.sort(key=lambda item: (item.start, item.end, item.speaker))
    return turns



def _default_model_root() -> Path:
    """Return SmartSub's local model directory.

    process.py normally lives in the SmartSub application root beside the
    ``models`` directory. Resolving from ``__file__`` keeps the cache local to
    the application rather than in the user's global Hugging Face cache.
    """
    return Path(__file__).resolve().parent / "models"


def _safe_model_folder_name(model: str) -> str:
    path = Path(model)
    if path.exists():
        return path.name
    name = model.rstrip("/\\").split("/")[-1].split("\\")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")
    return name or "speaker-diarization-model"


def _resolve_local_diarization_model(model: str, model_dir: str | None, token: str | None) -> Path:
    """Resolve a repository id to a persistent local snapshot.

    Existing local paths are used directly. Repository ids are downloaded once
    into SmartSub's own models folder. Later runs load the local directory and
    do not contact the Hub unless the directory is missing or incomplete.
    """
    candidate = Path(model).expanduser()
    if candidate.exists():
        return candidate.resolve()

    root = Path(model_dir).expanduser() if model_dir else _default_model_root()
    destination = (root / _safe_model_folder_name(model)).resolve()
    config_file = destination / "config.yaml"
    if config_file.is_file():
        LOGGER.info("Using local diarization model: %s", destination)
        return destination

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ProcessingError(
            "Downloading the diarization model requires huggingface-hub. "
            "Install it with 'pip install huggingface-hub'."
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading diarization model %s to %s", model, destination)
    try:
        snapshot_download(
            repo_id=model,
            local_dir=str(destination),
            token=token,
        )
    except Exception as exc:
        raise ProcessingError(
            f"Could not download diarization model {model!r} to {destination}."
        ) from exc
    if not config_file.is_file():
        raise ProcessingError(
            f"Diarization model download completed but {config_file} is missing."
        )
    return destination


def _repair_probable_orphan_timings(words: Sequence[Word], settings: ProcessingSettings) -> list[Word]:
    """Repair a low-confidence token stranded far from the rest of its segment.

    Whisper occasionally timestamps the first token of a later utterance near
    the previous utterance. When the token shares a source segment with the next
    word, but not the previous word, move it immediately before the next word
    and inherit that word's speaker. Text is never discarded.
    """
    repaired = [copy.copy(word) for word in words]
    for index in range(1, len(repaired) - 1):
        word = repaired[index]
        previous = repaired[index - 1]
        following = repaired[index + 1]
        if word.probability is None or word.probability >= settings.orphan_confidence_threshold:
            continue
        if word.source_segment_id != following.source_segment_id:
            continue
        if previous.source_segment_id == word.source_segment_id:
            continue
        next_gap = max(0.0, following.start - word.end)
        if next_gap < settings.orphan_gap_threshold:
            continue
        duration = max(0.08, min(0.25, word.end - word.start if word.end > word.start else 0.16))
        old_start, old_end = word.start, word.end
        word.end = following.start
        word.start = max(0.0, following.start - duration)
        word.speaker = following.speaker or word.speaker
        LOGGER.warning(
            "Repaired probable orphan token timing %r: %.3f-%.3f -> %.3f-%.3f; "
            "text preserved and attached to source segment %s",
            word.text.strip(),
            old_start,
            old_end,
            word.start,
            word.end,
            word.source_segment_id,
        )
    return repaired



def _suppress_known_optional_decoder_warnings() -> None:
    """Hide pyannote/TorchCodec decoder warnings that SmartSub intentionally avoids.

    pyannote.audio imports an optional audio-decoding helper that warns loudly
    when TorchCodec cannot load its FFmpeg-backed DLLs. SmartSub does not use
    that decoder path: it extracts mono PCM with ffmpeg, reads the WAV with the
    Python standard library, and passes a preloaded waveform dictionary to
    pyannote. Therefore the warning is expected, harmless, and confusing for
    users.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"[\s\S]*torchcodec is not installed correctly[\s\S]*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"[\s\S]*built-in audio decoding will fail[\s\S]*",
        category=UserWarning,
    )


def _suppress_known_optional_runtime_warnings() -> None:
    """Hide known harmless third-party warnings during diarization.

    Some PyTorch/pyannote builds emit a warning about ``std(): degrees of
    freedom is <= 0`` from an internal pooling layer. pyannote also prints a
    ReproducibilityWarning on CUDA when it disables TensorFloat-32 (TF32). Both
    are expected and especially confusing in a user-facing CLI/GUI. Real
    exceptions are still raised normally.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"std\(\): degrees of freedom is <= 0[\s\S]*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"TensorFloat-32 \(TF32\) has been disabled[\s\S]*",
        category=Warning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"[\s\S]*TensorFloat-32 \(TF32\)[\s\S]*",
        category=Warning,
    )


def _run_with_diarization_heartbeat(callable_obj, *, interval_seconds: float = 8.0):
    """Run a blocking diarization call while emitting visible progress output.

    pyannote does not provide a stable percentage callback for the full
    diarization pipeline. This heartbeat is intentionally simple: it confirms
    that the stage is alive and shows elapsed time without pretending to know
    completion percentage.
    """
    done = threading.Event()
    spinner = "|/-\\"

    def heartbeat() -> None:
        start = time.monotonic()
        tick = 0
        LOGGER.info("Diarization in progress %s", spinner[tick % len(spinner)])
        tick += 1
        while not done.wait(interval_seconds):
            elapsed = int(time.monotonic() - start)
            LOGGER.info("Diarization in progress %s elapsed %ss", spinner[tick % len(spinner)], elapsed)
            tick += 1

    thread = threading.Thread(target=heartbeat, name="diarization-heartbeat", daemon=True)
    thread.start()
    try:
        return callable_obj()
    finally:
        done.set()
        thread.join(timeout=1.0)


def run_diarization(
    audio_path: Path,
    *,
    model: str,
    token: str | None,
    device: str,
    min_speakers: int | None,
    max_speakers: int | None,
    model_dir: str | None = None,
) -> list[SpeakerTurn]:
    _suppress_known_optional_decoder_warnings()
    try:
        import torch
        with warnings.catch_warnings():
            _suppress_known_optional_decoder_warnings()
            from pyannote.audio import Pipeline
    except ImportError as exc:
        raise ProcessingError(
            "Diarization requires pyannote.audio and torch. Install them with "
            "'pip install pyannote.audio'."
        ) from exc

    local_model = _resolve_local_diarization_model(model, model_dir, token)

    kwargs: dict[str, Any] = {}
    if token:
        kwargs["token"] = token
    try:
        with warnings.catch_warnings():
            _suppress_known_optional_decoder_warnings()
            pipeline = Pipeline.from_pretrained(str(local_model), **kwargs)
    except TypeError:
        # Compatibility with older pyannote.audio releases.
        kwargs = {"use_auth_token": token} if token else {}
        with warnings.catch_warnings():
            _suppress_known_optional_decoder_warnings()
            pipeline = Pipeline.from_pretrained(str(local_model), **kwargs)
    except Exception as exc:
        raise ProcessingError(
            f"Could not load diarization model from {local_model!s}. Confirm that the model files are available "
            "and that any required Hugging Face access conditions were accepted."
        ) from exc

    selected_device = device
    if selected_device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    if selected_device.startswith("cuda"):
        pipeline.to(torch.device(selected_device))

    call_kwargs: dict[str, int] = {}
    if min_speakers is not None:
        call_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        call_kwargs["max_speakers"] = max_speakers

    LOGGER.info("Loading extracted WAV into memory for diarization")
    audio_input = _load_pcm_wav_as_waveform(audio_path, torch)
    LOGGER.info(
        "Running speaker diarization with %s on %s (%d Hz, %.1f seconds)",
        str(local_model),
        selected_device,
        audio_input["sample_rate"],
        audio_input["waveform"].shape[-1] / audio_input["sample_rate"],
    )
    try:
        def _call_pipeline():
            with warnings.catch_warnings():
                _suppress_known_optional_runtime_warnings()
                return pipeline(audio_input, **call_kwargs)

        output = _run_with_diarization_heartbeat(_call_pipeline)
    except Exception as exc:
        raise ProcessingError(f"Speaker diarization failed: {exc}") from exc
    LOGGER.info("Diarization completed")

    # Community-1 exposes an exclusive timeline intended for transcript alignment.
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", None)
    if annotation is None and hasattr(output, "itertracks"):
        annotation = output
    turns = _annotation_to_turns(annotation)
    if not turns:
        raise ProcessingError("Diarization returned no speaker turns.")
    return turns


def _speaker_for_range(words: Sequence[Word]) -> str | None:
    totals: dict[str, float] = {}
    for word in words:
        if not word.speaker:
            continue
        totals[word.speaker] = totals.get(word.speaker, 0.0) + max(0.01, word.end - word.start)
    return max(totals, key=totals.get) if totals else None


def _speaker_totals(words: Sequence[Word]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for word in words:
        if not word.speaker:
            continue
        totals[word.speaker] = totals.get(word.speaker, 0.0) + max(0.01, word.end - word.start)
    return totals


def _source_segment_speakers(words: Sequence[Word]) -> dict[int, str]:
    by_source: dict[int, list[Word]] = {}
    for word in words:
        if word.source_segment_id is None:
            continue
        by_source.setdefault(word.source_segment_id, []).append(word)

    result: dict[int, str] = {}
    for source_id, source_words in by_source.items():
        speaker = _speaker_for_range(source_words)
        if speaker:
            result[source_id] = speaker
    return result


def _source_boundary_speaker_change(
    current: Word, next_word: Word, source_speakers: Mapping[int, str]
) -> bool:
    """Return True when adjacent Whisper source segments have different dominant speakers.

    This intentionally uses the dominant speaker for each raw Whisper segment,
    not only the labels on the two boundary words. Diarization often has a
    one-token lag at a speaker handoff; using only adjacent word labels can
    miss exactly the split subtitles need most.
    """
    if current.source_segment_id is None or next_word.source_segment_id is None:
        return False
    if current.source_segment_id == next_word.source_segment_id:
        return False
    left = source_speakers.get(current.source_segment_id)
    right = source_speakers.get(next_word.source_segment_id)
    return bool(left and right and left != right)


def build_sentence_units(words: Sequence[Word], settings: ProcessingSettings) -> list[SentenceUnit]:
    """Build grammatical sentence units without losing accepted Whisper words.

    Strong punctuation is authoritative. Pauses are only allowed to split an
    unfinished sentence when they cross a Whisper source-segment boundary. This
    prevents pauses inside one recognized sentence from producing fragments
    such as ``Ils`` / ``vont...`` or ``qui`` / ``mène...``.
    """
    if not words:
        return []

    usable = _repair_probable_orphan_timings(words, settings)
    if not usable:
        return []

    units: list[SentenceUnit] = []
    start_index = 0
    source_speakers = _source_segment_speakers(usable)

    def emit(end_index: int, complete: bool) -> None:
        nonlocal start_index
        selected = usable[start_index : end_index + 1]
        text = _join_word_texts(selected)
        if text:
            units.append(
                SentenceUnit(
                    start=selected[0].start,
                    end=selected[-1].end,
                    text=text,
                    word_start=selected[0].index,
                    word_end=selected[-1].index,
                    speaker=_speaker_for_range(selected),
                    complete_sentence=complete,
                )
            )
        start_index = end_index + 1

    for index, word in enumerate(usable):
        text_so_far = _join_word_texts(usable[start_index : index + 1])
        next_word = usable[index + 1] if index + 1 < len(usable) else None
        if next_word is None:
            emit(index, _ends_sentence(text_so_far))
            break

        gap = max(0.0, next_word.start - word.end)
        sentence_end = _ends_sentence(text_so_far)
        source_boundary = word.source_segment_id != next_word.source_segment_id
        speaker_change = bool(
            word.speaker and next_word.speaker and word.speaker != next_word.speaker
        )

        # A completed sentence always ends here. Speaker changes are trusted at
        # sentence boundaries, but not allowed to chop a grammatically unfinished
        # sentence into one-word fragments.
        if sentence_end:
            emit(index, True)
            continue

        # Speaker changes across raw Whisper segment boundaries are hard subtitle
        # boundaries, even when punctuation is missing and the pause is short.
        # Use dominant source-segment speakers rather than just the two boundary
        # word labels so a one-token diarization lag does not merge two speakers.
        if source_boundary and _source_boundary_speaker_change(word, next_word, source_speakers):
            emit(index, False)
            continue

        # Preserve short raw Whisper dialogue beats before the later packing
        # stage has a chance to merge them.  Diarization can assign adjacent
        # speakers incorrectly or lag by a token, and some anime dialogue uses
        # short punctuation-free utterances that are complete in context, e.g.
        #   傭兵 素直に喜べ / ワッパは...
        #   言ってないよ / とってよし 次
        #   もったいない / ん?
        # Treating those as one sentence makes the translation model explain or
        # paraphrase across two different speakers.
        if source_boundary:
            next_source_id = next_word.source_segment_id
            next_source_words: list[Word] = []
            for candidate in usable[index + 1 :]:
                if candidate.source_segment_id != next_source_id:
                    break
                next_source_words.append(candidate)
            next_source_text = _join_word_texts(next_source_words[:8])
            if (
                _looks_like_short_dialogue_unit(text_so_far)
                or _looks_like_short_dialogue_unit(next_source_text)
                or _looks_like_reaction_start(next_source_text)
            ):
                emit(index, False)
                continue

        # For punctuation-free speech, a meaningful pause at a raw Whisper
        # boundary is usually an utterance boundary, even for the same speaker.
        # This prevents semantically unrelated same-speaker lines from being
        # glued into one source sentence and mistranslated downstream. Longer
        # grammatical units can still survive when Whisper split them with no
        # real pause.
        if source_boundary and gap >= settings.raw_boundary_split_gap and _visible_length(text_so_far) >= settings.raw_boundary_min_chars:
            emit(index, False)
            continue

        # For punctuation-free speech, a very substantial pause may end an
        # utterance even if the raw-boundary guard above was too conservative.
        if source_boundary and gap >= settings.hard_pause:
            emit(index, False)
            continue

        # A speaker change inside an unfinished sentence is accepted when it
        # coincides with a source boundary and a measurable pause. The dominant
        # source-segment rule above handles the most common handoff case; this
        # remains as a fallback for boundary words that are labelled cleanly.
        if source_boundary and speaker_change and gap >= max(0.12, settings.merge_gap):
            emit(index, False)
            continue

        if source_boundary and gap >= settings.sentence_pause and _ends_soft_break(text_so_far):
            emit(index, False)

    return _split_reaction_suffix_units(units, usable, settings)


def _split_oversized_unit(unit: SentenceUnit, words: Sequence[Word], settings: ProcessingSettings) -> list[SentenceUnit]:
    if _visible_length(unit.text) <= settings.max_chars_total and unit.end - unit.start <= settings.max_duration:
        return [unit]

    selected = [word for word in words if unit.word_start <= word.index <= unit.word_end]
    if len(selected) <= 1:
        return [unit]

    chunks: list[SentenceUnit] = []
    cursor = 0
    while cursor < len(selected):
        best_end = cursor
        for index in range(cursor, len(selected)):
            candidate_words = selected[cursor : index + 1]
            text = _join_word_texts(candidate_words)
            duration = candidate_words[-1].end - candidate_words[0].start
            if index > cursor and (
                _visible_length(text) > settings.max_chars_total or duration > settings.max_duration
            ):
                break
            best_end = index
            if _ends_soft_break(text):
                # Prefer a natural clause boundary near the size limit.
                if _visible_length(text) >= int(settings.max_chars_total * 0.55):
                    break

        if best_end == cursor and cursor + 1 < len(selected):
            best_end = cursor + 1
        chunk_words = selected[cursor : best_end + 1]
        chunk_text = _join_word_texts(chunk_words)
        chunks.append(
            SentenceUnit(
                start=chunk_words[0].start,
                end=chunk_words[-1].end,
                text=chunk_text,
                word_start=chunk_words[0].index,
                word_end=chunk_words[-1].index,
                speaker=_speaker_for_range(chunk_words),
                complete_sentence=_ends_sentence(chunk_text) and best_end == len(selected) - 1,
            )
        )
        cursor = best_end + 1
    return chunks



def _words_for_unit(unit: SentenceUnit, words: Sequence[Word]) -> list[Word]:
    return [word for word in words if unit.word_start <= word.index <= unit.word_end]


def _unit_crosses_raw_boundary(left: SentenceUnit, right: SentenceUnit, words: Sequence[Word]) -> tuple[bool, float]:
    left_words = _words_for_unit(left, words)
    right_words = _words_for_unit(right, words)
    if not left_words or not right_words:
        return False, max(0.0, right.start - left.end)
    source_boundary = left_words[-1].source_segment_id != right_words[0].source_segment_id
    gap = max(0.0, right_words[0].start - left_words[-1].end)
    return source_boundary, gap


def _looks_like_short_dialogue_unit(text: str) -> bool:
    key = _match_key(text)
    if not key:
        return False
    if len(key) <= 12 and _looks_like_reaction_start(key):
        return True
    # Short exclamations/commands are usually standalone dialogue beats, even
    # when punctuation is stripped before packing.  This protects lines like
    # 二人とも 早く! from being glued to the previous speaker's sentence.
    if len(key) <= 12 and re.search(r"[!！]", text):
        return True
    if len(key) <= 8 and key.endswith("早く"):
        return True
    # Common Japanese sentence-final particles/imperatives often appear as
    # standalone dialogue beats without punctuation. If Whisper made them their
    # own raw segment, merging them into the next line usually damages meaning.
    if len(key) <= 12 and re.search(r"(?:よ|ぞ|な|ね|か|だ|ろう|ろ|べ|し|次)$", key):
        return True
    # Short raw Japanese fragments ending in adjectival/negative forms are often
    # complete conversational beats even without punctuation ("too hot",
    # "what a waste", "no way", etc.). Preserve the raw boundary and let the
    # translation model use surrounding context rather than gluing speakers
    # together into one paraphrased sentence.
    if len(key) <= 12 and re.search(r"(?:ない|たい|しい|い)$", key):
        return True
    return False


def _should_preserve_raw_pack_boundary(
    left: SentenceUnit,
    right: SentenceUnit,
    words: Sequence[Word],
    settings: ProcessingSettings,
) -> bool:
    source_boundary, gap = _unit_crosses_raw_boundary(left, right, words)
    if not source_boundary:
        return False

    left_short = _looks_like_short_dialogue_unit(left.text)
    right_short = _looks_like_short_dialogue_unit(right.text)
    right_reaction = _looks_like_reaction_start(right.text)

    # Preserve raw Whisper boundaries around short dialogue beats/reactions.
    # This prevents pack_sentence_units from re-gluing sequences such as:
    #   そ、そうか / えぇー / 通行料は一人分でかまわん
    # or:
    #   言ってないよ / とってよし 次
    if left_short or right_short or right_reaction:
        return True

    # If build_sentence_units already decided to split at a raw boundary after a
    # measurable pause, do not immediately undo that decision during packing.
    if gap >= settings.raw_boundary_split_gap:
        return True

    return False

def _can_merge(left: SentenceUnit, right: SentenceUnit, words: Sequence[Word], settings: ProcessingSettings) -> bool:
    if left.speaker and right.speaker and left.speaker != right.speaker:
        return False
    if right.start - left.end > settings.merge_gap:
        return False
    merged_text = f"{left.text} {right.text}".strip()
    if _visible_length(merged_text) > settings.max_chars_total:
        return False
    if right.end - left.start > settings.max_duration:
        return False
    if _should_preserve_raw_pack_boundary(left, right, words, settings):
        return False
    # Keep complete grammatical sentences as independent translation units.
    # This prevents the first word of the next sentence from being appended to
    # the previous cue and gives Qwen clean sentence-level context.
    if left.complete_sentence or right.complete_sentence:
        return False
    return True


def pack_sentence_units(
    units: Sequence[SentenceUnit], words: Sequence[Word], settings: ProcessingSettings
) -> list[ProcessedSegment]:
    expanded: list[SentenceUnit] = []
    for unit in units:
        expanded.extend(_split_oversized_unit(unit, words, settings))

    packed: list[SentenceUnit] = []
    for unit in expanded:
        if packed and _can_merge(packed[-1], unit, words, settings):
            previous = packed[-1]
            merged_words = [word for word in words if previous.word_start <= word.index <= unit.word_end]
            packed[-1] = SentenceUnit(
                start=previous.start,
                end=unit.end,
                text=_join_word_texts(merged_words),
                word_start=previous.word_start,
                word_end=unit.word_end,
                speaker=previous.speaker or unit.speaker,
                complete_sentence=unit.complete_sentence,
            )
        else:
            packed.append(unit)

    # Avoid tiny trailing fragments by pulling an incomplete fragment into the
    # following cue whenever the timing and speaker assignment permit it.
    index = 0
    while index + 1 < len(packed):
        current = packed[index]
        following = packed[index + 1]
        current_words = current.text.split()
        tiny_fragment = (not current.complete_sentence) and (
            len(current_words) <= 2 or _visible_length(current.text) <= 8
        )
        same_speaker = not current.speaker or not following.speaker or current.speaker == following.speaker
        preserve_raw_boundary = _should_preserve_raw_pack_boundary(current, following, words, settings)
        if tiny_fragment and same_speaker and not preserve_raw_boundary and following.start - current.end <= settings.merge_gap:
            merged_words = [word for word in words if current.word_start <= word.index <= following.word_end]
            merged_text = _join_word_texts(merged_words)
            if _visible_length(merged_text) <= settings.max_chars_total and following.end - current.start <= settings.max_duration:
                packed[index + 1] = SentenceUnit(
                    start=current.start,
                    end=following.end,
                    text=merged_text,
                    word_start=current.word_start,
                    word_end=following.word_end,
                    speaker=following.speaker or current.speaker,
                    complete_sentence=following.complete_sentence,
                )
                del packed[index]
                continue
        index += 1

    segments: list[ProcessedSegment] = []
    for number, unit in enumerate(packed, start=1):
        end = unit.end
        if number < len(packed):
            next_start = packed[number].start
            end = min(end, max(unit.start + 0.05, next_start - settings.min_gap))
        segments.append(
            ProcessedSegment(
                id=number,
                start=round(unit.start, 3),
                end=round(max(end, unit.start + 0.05), 3),
                source_text=unit.text,
                word_start=unit.word_start,
                word_end=unit.word_end,
                speaker=unit.speaker,
                sentence_complete=unit.complete_sentence,
            )
        )
    return segments


def _load_words(payload: Mapping[str, Any]) -> list[Word]:
    raw_words = payload.get("words")
    if not isinstance(raw_words, list) or not raw_words:
        raise ProcessingError("Transcript JSON does not contain a non-empty 'words' list.")

    # transcribe.py deliberately retains every raw word for auditing, including
    # words belonging to hallucinated cues that were later filtered. Restrict
    # processing to word ranges referenced by the accepted subtitle segments.
    active_indices: set[int] = set()
    subtitles = payload.get("subtitles")
    raw_segments = subtitles.get("segments") if isinstance(subtitles, Mapping) else None
    if isinstance(raw_segments, list):
        for segment in raw_segments:
            if not isinstance(segment, Mapping):
                continue
            first = segment.get("word_start")
            last = segment.get("word_end")
            if isinstance(first, int) and isinstance(last, int) and last >= first:
                active_indices.update(range(first, last + 1))

    words: list[Word] = []
    for index, raw in enumerate(raw_words):
        if active_indices and index not in active_indices:
            continue
        if not isinstance(raw, Mapping):
            continue
        text = str(raw.get("text") or "")
        try:
            start = float(raw["start"])
            end = float(raw["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end < start or not text:
            continue
        probability = raw.get("probability")
        words.append(
            Word(
                index=index,
                start=start,
                end=end,
                text=text,
                probability=float(probability) if isinstance(probability, (int, float)) else None,
                source_segment_id=int(raw["source_segment_id"])
                if isinstance(raw.get("source_segment_id"), int)
                else None,
            )
        )
    if not words:
        raise ProcessingError("No usable timestamped words were found in the transcript JSON.")
    return words


def _source_path(payload: Mapping[str, Any], transcript_path: Path) -> Path:
    source = payload.get("source")
    raw_path = source.get("path") if isinstance(source, Mapping) else None
    if raw_path:
        candidate = Path(str(raw_path))
        if candidate.exists():
            return candidate
    # Fall back to a same-stem media file near the transcript.
    stem = transcript_path.name.replace(".smartsub.json", "")
    for suffix in (".mkv", ".mp4", ".avi", ".mov", ".webm", ".m4v"):
        candidate = transcript_path.parent / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise ProcessingError(
        "Could not locate the source media file. Its path in the transcript JSON does not exist."
    )


def _settings_from_payload(payload: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> ProcessingSettings:
    settings = ProcessingSettings()
    subtitle_settings = payload.get("subtitles", {}).get("settings", {}) if isinstance(payload.get("subtitles"), Mapping) else {}
    if isinstance(subtitle_settings, Mapping):
        for key in ("sentence_pause", "hard_pause", "max_chars_total", "max_duration", "min_duration", "min_gap"):
            if key in subtitle_settings:
                setattr(settings, key, type(getattr(settings, key))(subtitle_settings[key]))
    if overrides:
        for key, value in overrides.items():
            if value is not None and hasattr(settings, key):
                setattr(settings, key, value)
    return settings


def process_transcript(
    transcript_path: str | Path,
    output_path: str | Path | None = None,
    *,
    settings: Mapping[str, Any] | None = None,
    skip_diarization: bool = False,
    hf_token: str | None = None,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    input_path = Path(transcript_path).resolve()
    if not input_path.is_file():
        raise ProcessingError(f"Transcript JSON does not exist: {input_path}")
    destination = Path(output_path).resolve() if output_path else input_path.with_name(
        input_path.name.replace(".smartsub.json", ".processed.smartsub.json")
    )

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProcessingError(f"Could not read transcript JSON {input_path}: {exc}") from exc
    if not isinstance(payload, MutableMapping):
        raise ProcessingError("Transcript JSON root must be an object.")

    process_settings = _settings_from_payload(payload, settings)
    if skip_diarization:
        process_settings.diarization_enabled = False

    words = _load_words(payload)
    turns: list[SpeakerTurn] = []
    if process_settings.diarization_enabled:
        source = _source_path(payload, input_path)
        audio_info = payload.get("audio")
        selected_track = audio_info.get("selected_track") if isinstance(audio_info, Mapping) else None
        absolute_index = selected_track.get("absolute_index") if isinstance(selected_track, Mapping) else None
        audio_stream = int(absolute_index) if isinstance(absolute_index, int) else None
        with tempfile.TemporaryDirectory(prefix="smartsub-process-") as temp_dir:
            wav_path = Path(temp_dir) / "diarization.wav"
            LOGGER.info("Extracting mono 16 kHz audio for diarization")
            _extract_audio_to_wav(source, wav_path, ffmpeg_path, audio_stream)
            turns = run_diarization(
                wav_path,
                model=process_settings.diarization_model,
                token=hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"),
                device=process_settings.diarization_device,
                min_speakers=process_settings.min_speakers,
                max_speakers=process_settings.max_speakers,
                model_dir=process_settings.diarization_model_dir or None,
            )
        words = assign_speakers_to_words(words, turns)

    units = build_sentence_units(words, process_settings)
    segments = pack_sentence_units(units, words, process_settings)
    if not segments:
        raise ProcessingError("Sentence processing produced no subtitle segments.")

    # Integrity check: every non-orphan accepted word must appear in exactly one
    # output range. This catches accidental word loss before translation starts.
    covered: set[int] = set()
    for segment in segments:
        covered.update(range(segment.word_start, segment.word_end + 1))
    expected = {word.index for word in words}
    missing = sorted(expected - covered)
    if missing:
        raise ProcessingError(
            "Sentence processing would lose accepted transcript words at indices "
            f"{missing[:20]}{'...' if len(missing) > 20 else ''}."
        )

    output_payload = copy.deepcopy(payload)
    output_payload["created_utc"] = _utc_now()
    processing_record = {
        "engine": "smartsub-process",
        "build": PROCESS_BUILD,
        "source_transcript": str(input_path),
        "diarization": {
            "enabled": process_settings.diarization_enabled,
            "model": process_settings.diarization_model if process_settings.diarization_enabled else None,
            "device": process_settings.diarization_device if process_settings.diarization_enabled else None,
            "speaker_count": len({turn.speaker for turn in turns}),
            "turn_count": len(turns),
            "exclusive_timeline_used": bool(turns),
            "turns": [asdict(turn) for turn in turns],
        },
        "sentence_resegmentation": {
            "enabled": True,
            "input_segment_count": len(payload.get("subtitles", {}).get("segments", []))
            if isinstance(payload.get("subtitles"), Mapping)
            else None,
            "sentence_unit_count": len(units),
            "output_segment_count": len(segments),
            "settings": asdict(process_settings),
        },
    }
    output_payload["processing"] = processing_record
    subtitles = output_payload.setdefault("subtitles", {})
    if not isinstance(subtitles, MutableMapping):
        subtitles = {}
        output_payload["subtitles"] = subtitles
    subtitles["preprocess_segments"] = copy.deepcopy(subtitles.get("segments", []))
    subtitles["segments"] = [asdict(segment) for segment in segments]
    subtitles["processed"] = True

    # Preserve speaker labels with each word for auditing and future formatting.
    output_payload["words"] = [
        {
            **dict(payload["words"][word.index]),
            "speaker": word.speaker,
        }
        for word in words
    ]

    # Existing translations are no longer aligned with the new segmentation.
    output_payload.pop("translation", None)
    for segment in subtitles["segments"]:
        segment.pop("translated_text", None)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info(
        "Wrote processed transcript with %d sentence-aware segments and %d speaker(s): %s",
        len(segments),
        len({turn.speaker for turn in turns}),
        destination,
    )
    return destination


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apply sentence-aware resegmentation and optional speaker diarization to SmartSub JSON."
    )
    parser.add_argument("transcript", help="Input .smartsub.json transcript")
    parser.add_argument("--output", help="Output JSON path; defaults to *.processed.smartsub.json")
    parser.add_argument(
        "--skip-diarization",
        action="store_true",
        help="Skip speaker diarization but still perform sentence-aware resegmentation",
    )
    parser.add_argument("--diarization-model", default=DEFAULT_DIARIZATION_MODEL)
    parser.add_argument(
        "--diarization-model-dir",
        help="Directory under which the diarization model is stored; defaults to ./models beside process.py",
    )
    parser.add_argument("--device", default="auto", help="Diarization device: auto, cpu, cuda, or cuda:N")
    parser.add_argument("--hf-token", help="Hugging Face token; HF_TOKEN environment variable is preferred")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to ffmpeg executable")
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--sentence-pause", type=float, default=None)
    parser.add_argument("--hard-pause", type=float, default=None)
    parser.add_argument("--merge-gap", type=float, default=None)
    parser.add_argument("--raw-boundary-split-gap", type=float, default=None, help="Split same-speaker raw Whisper segments when the pause is at least this long")
    parser.add_argument("--raw-boundary-min-chars", type=int, default=None, help="Minimum visible characters before allowing a same-speaker raw-boundary split")
    parser.add_argument("--reaction-phrase-split", action=argparse.BooleanOptionalAction, default=None, help="Split likely standalone reaction phrases glued to the previous utterance")
    parser.add_argument("--reaction-phrase-min-prefix-chars", type=int, default=None, help="Minimum visible characters before allowing reaction-phrase splitting")
    parser.add_argument("--reaction-phrase-min-gap", type=float, default=None, help="Minimum pause before allowing reaction-phrase splitting without a speaker change")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    LOGGER.info("process.py build: %s", PROCESS_BUILD)
    overrides = {
        "diarization_model": args.diarization_model,
        "diarization_device": args.device,
        "diarization_model_dir": args.diarization_model_dir,
        "min_speakers": args.min_speakers,
        "max_speakers": args.max_speakers,
        "max_chars_total": args.max_chars,
        "max_duration": args.max_duration,
        "sentence_pause": args.sentence_pause,
        "hard_pause": args.hard_pause,
        "merge_gap": args.merge_gap,
        "raw_boundary_split_gap": args.raw_boundary_split_gap,
        "raw_boundary_min_chars": args.raw_boundary_min_chars,
        "reaction_phrase_split": args.reaction_phrase_split,
        "reaction_phrase_min_prefix_chars": args.reaction_phrase_min_prefix_chars,
        "reaction_phrase_min_gap": args.reaction_phrase_min_gap,
    }
    try:
        process_transcript(
            args.transcript,
            args.output,
            settings=overrides,
            skip_diarization=args.skip_diarization,
            hf_token=args.hf_token,
            ffmpeg_path=args.ffmpeg,
        )
    except ProcessingError as exc:
        LOGGER.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
