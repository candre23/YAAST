#!/usr/bin/env python3
"""
YAAST translation stage.

This module:
- reads the durable JSON created by transcribe.py
- loads a local Qwen3 GGUF model through llama-cpp-python or llama-server
- supports parallel translation batches through native llama-server continuous batching
- translates subtitle entries in context-aware batches
- validates that every requested subtitle ID is returned exactly once
- retries malformed or incomplete batches
- applies subtitle-aware line wrapping and optional post-translation splitting
- writes the translated SRT atomically
- optionally runs a native-language source cleanup pass before translation
- optionally runs a conservative second-pass quality improvement step
- updates the YAAST JSON with translation results and metadata

It is intended to sit beside yaast.py and expose translate_subtitles().
"""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


TRANSLATION_SCHEMA_VERSION = 1
TRANSLATE_BUILD = "0.15.0-source-echo-alignment-guard-2026-07-05"

SENTENCE_END_RE = re.compile(r"[.!?…。！？؟।][\"'”’»）】」』]*$")
OPENING_PUNCTUATION = set("([{«“‘《「『【（［｛")
CLOSING_PUNCTUATION = set(")]},.!?;:»”’。、，！？；：》」』】）］｝…")
NO_SPACE_LANGUAGES = {"zh", "ja", "th", "lo", "km", "my"}


class TranslationError(RuntimeError):
    """Raised when translation cannot complete safely."""


@dataclass
class SourceSegment:
    id: int
    start: float
    end: float
    source_text: str
    word_start: int | None = None
    word_end: int | None = None
    asr_hints: dict[str, Any] | None = None


@dataclass
class TranslationItem:
    id: int
    translation: str
    source_text: str = ""


@dataclass
class OutputCue:
    id: int
    source_id: int
    start: float
    end: float
    text: str


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def _path(value: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_text(text: Any) -> str:
    value = str(text or "")
    value = value.replace("\u00a0", " ").replace("\u200b", "")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _visible_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _atomic_write_text(path: Path, text: str, encoding: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding=encoding, newline="\n")
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TranslationError(f"Transcript JSON does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise TranslationError(
            f"Transcript JSON is invalid at line {exc.lineno}, column {exc.colno}: {path}"
        ) from exc
    except OSError as exc:
        raise TranslationError(f"Could not read transcript JSON {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise TranslationError("Transcript JSON must contain a top-level object.")
    return payload


def _detect_source_language(payload: Mapping[str, Any], settings: Mapping[str, Any]) -> str:
    explicit = str(settings.get("source_language_name", "")).strip()
    if explicit:
        return explicit

    transcription = payload.get("transcription", {})
    if isinstance(transcription, Mapping):
        for key in ("language", "detected_language", "requested_language"):
            value = str(transcription.get(key, "")).strip()
            if value and value.casefold() not in {"auto", "none", "unknown"}:
                return value
    return "the source language"


def _word_probability(raw_word: Any) -> float | None:
    if not isinstance(raw_word, Mapping):
        return None
    for key in ("probability", "prob", "confidence"):
        if key in raw_word:
            value = _safe_float(raw_word.get(key), float("nan"))
            if math.isfinite(value):
                return max(0.0, min(1.0, value))
    return None


def _flatten_asr_words(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    transcription = payload.get("transcription", {})
    if not isinstance(transcription, Mapping):
        return []
    raw_segments = transcription.get("raw_segments", [])
    if not isinstance(raw_segments, list):
        return []

    words: list[dict[str, Any]] = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, Mapping):
            continue
        raw_words = raw_segment.get("words", [])
        if not isinstance(raw_words, list):
            continue
        for raw_word in raw_words:
            if not isinstance(raw_word, Mapping):
                continue
            text = _clean_text(raw_word.get("text", ""))
            if not text:
                continue
            probability = _word_probability(raw_word)
            words.append(
                {
                    "text": text,
                    "probability": probability,
                    "start": _safe_float(raw_word.get("start"), 0.0),
                    "end": _safe_float(raw_word.get("end"), 0.0),
                    "source_segment_id": _safe_int(raw_word.get("source_segment_id"), -1),
                }
            )
    return words


def _segment_asr_hints(
    flattened_words: Sequence[Mapping[str, Any]],
    word_start: int | None,
    word_end: int | None,
    settings: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not bool(settings.get("asr_confidence_hints", True)):
        return None
    if word_start is None or word_end is None or word_start < 0 or word_end < word_start:
        return None
    if not flattened_words:
        return None

    start = max(0, word_start)
    end = min(len(flattened_words) - 1, word_end)
    if end < start:
        return None

    threshold = _safe_float(settings.get("asr_low_confidence_threshold", 0.62), 0.62)
    very_low_threshold = _safe_float(settings.get("asr_very_low_confidence_threshold", 0.35), 0.35)
    max_words = max(1, _safe_int(settings.get("asr_hint_max_words", 8), 8))

    selected = list(flattened_words[start : end + 1])
    probabilities = [
        float(word["probability"])
        for word in selected
        if word.get("probability") is not None and math.isfinite(float(word["probability"]))
    ]
    if not probabilities:
        return None

    low_words: list[dict[str, Any]] = []
    for index, word in enumerate(selected, start=start):
        probability = word.get("probability")
        if probability is None:
            continue
        prob = float(probability)
        if prob <= threshold:
            low_words.append(
                {
                    "word_index": index,
                    "text": _clean_text(word.get("text", "")),
                    "probability": round(prob, 3),
                }
            )
    if not low_words:
        return None

    low_words.sort(key=lambda item: item["probability"])
    min_probability = min(probabilities)
    avg_probability = sum(probabilities) / len(probabilities)
    return {
        "low_confidence_words": low_words[:max_words],
        "min_word_probability": round(min_probability, 3),
        "avg_word_probability": round(avg_probability, 3),
        "low_confidence_threshold": round(threshold, 3),
        "very_low_confidence": bool(min_probability <= very_low_threshold),
        "note": "These words came from low-confidence ASR; use context to judge possible homophones or misrecognitions.",
    }


def _segment_json_object(segment: SourceSegment, *, include_asr_hints: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {"id": segment.id, "text": segment.source_text}
    if include_asr_hints and segment.asr_hints:
        result["asr_hints"] = segment.asr_hints
    return result


def _quality_json_object(
    segment: SourceSegment,
    translations: Mapping[int, str],
    *,
    include_asr_hints: bool = True,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": segment.id,
        "source_text": segment.source_text,
        "current_translation": translations.get(segment.id, ""),
    }
    if include_asr_hints and segment.asr_hints:
        result["asr_hints"] = segment.asr_hints
    return result


def _load_source_segments(payload: Mapping[str, Any], settings: Mapping[str, Any] | None = None) -> list[SourceSegment]:
    subtitles = payload.get("subtitles")
    if not isinstance(subtitles, Mapping):
        raise TranslationError("Transcript JSON has no 'subtitles' object.")
    raw_segments = subtitles.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise TranslationError("Transcript JSON contains no subtitle segments.")

    settings = settings or {}
    flattened_words = _flatten_asr_words(payload)
    result: list[SourceSegment] = []
    seen: set[int] = set()
    previous_end = 0.0
    for position, raw in enumerate(raw_segments, start=1):
        if not isinstance(raw, Mapping):
            raise TranslationError(f"Subtitle segment {position} is not an object.")
        segment_id = _safe_int(raw.get("id"), position)
        if segment_id in seen:
            raise TranslationError(f"Duplicate source subtitle ID: {segment_id}")
        seen.add(segment_id)

        start = _safe_float(raw.get("start"))
        end = _safe_float(raw.get("end"))
        text = _clean_text(raw.get("source_text"))
        if not text:
            logging.warning("Source subtitle %d is empty and will be skipped.", segment_id)
            continue
        if start < 0 or end <= start:
            raise TranslationError(
                f"Subtitle {segment_id} has invalid timing: start={start}, end={end}"
            )
        if start < previous_end - 0.25:
            logging.warning(
                "Subtitle %d begins before the previous subtitle ends (%.3f < %.3f).",
                segment_id,
                start,
                previous_end,
            )
        word_start = _safe_int(raw.get("word_start"), -1)
        word_end = _safe_int(raw.get("word_end"), -1)
        result.append(
            SourceSegment(
                id=segment_id,
                start=start,
                end=end,
                source_text=text,
                word_start=word_start,
                word_end=word_end,
                asr_hints=_segment_asr_hints(flattened_words, word_start, word_end, settings),
            )
        )
        previous_end = max(previous_end, end)

    if not result:
        raise TranslationError("No usable source subtitle segments were found.")
    return result


# ---------------------------------------------------------------------------
# Glossary handling
# ---------------------------------------------------------------------------


def _load_glossary(path_value: Any) -> list[tuple[str, str, str]]:
    text = str(path_value or "").strip()
    if not text:
        return []

    path = _path(text)
    if not path.is_file():
        raise TranslationError(f"Glossary file does not exist: {path}")

    if path.suffix.casefold() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise TranslationError(f"Could not read glossary JSON {path}: {exc}") from exc

        result: list[tuple[str, str, str]] = []
        if isinstance(data, Mapping):
            for source, target in data.items():
                result.append((str(source), str(target), ""))
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, Mapping):
                    continue
                source = str(item.get("source", "")).strip()
                target = str(item.get("target", "")).strip()
                note = str(item.get("note", "")).strip()
                if source and target:
                    result.append((source, target, note))
        else:
            raise TranslationError(
                "Glossary JSON must be an object or a list of source/target objects."
            )
        return result

    result = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        delimiter = "\t" if "\t" in stripped else ("=" if "=" in stripped else None)
        if delimiter is None:
            raise TranslationError(
                f"Glossary line {line_number} must use a tab or '=' between source and target."
            )
        fields = [field.strip() for field in stripped.split(delimiter, 2)]
        if len(fields) < 2 or not fields[0] or not fields[1]:
            raise TranslationError(f"Invalid glossary entry on line {line_number}.")
        note = fields[2] if len(fields) > 2 else ""
        result.append((fields[0], fields[1], note))
    return result


def _format_glossary(entries: Sequence[tuple[str, str, str]]) -> str:
    if not entries:
        return ""
    lines = ["Glossary and mandatory terminology:"]
    for source, target, note in entries:
        line = f"- {source} => {target}"
        if note:
            line += f" ({note})"
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Qwen / llama-cpp-python integration
# ---------------------------------------------------------------------------


def _import_llama_class():
    try:
        from llama_cpp import Llama
    except ModuleNotFoundError as exc:
        raise TranslationError(
            "Translation requires llama-cpp-python with CUDA support. Install the "
            "appropriate CUDA wheel for your system before running this stage."
        ) from exc
    return Llama


def _filtered_kwargs(callable_object: Any, values: Mapping[str, Any]) -> dict[str, Any]:
    try:
        signature = inspect.signature(callable_object)
    except (TypeError, ValueError):
        return dict(values)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        return dict(values)
    return {key: value for key, value in values.items() if key in signature.parameters}


def _load_model(model_path: Path, settings: Mapping[str, Any]):
    """Load the model for sequential in-process inference."""
    Llama = _import_llama_class()

    threads = _safe_int(settings.get("threads"), 0)
    batch_threads = _safe_int(settings.get("batch_threads"), 0)
    context_size = max(2048, _safe_int(settings.get("context_size"), 8192))
    gpu_layers = _safe_int(settings.get("gpu_layers"), -1)
    seed = _safe_int(settings.get("seed"), -1)
    n_batch = max(32, _safe_int(settings.get("n_batch"), 1024))
    n_ubatch = max(32, _safe_int(settings.get("n_ubatch"), 512))
    n_ubatch = min(n_batch, n_ubatch)
    flash_attention = bool(settings.get("flash_attention", True))

    kwargs: dict[str, Any] = {
        "model_path": str(model_path),
        "n_ctx": context_size,
        "n_batch": n_batch,
        "n_ubatch": n_ubatch,
        "n_gpu_layers": gpu_layers,
        "seed": seed,
        "verbose": logging.getLogger().isEnabledFor(logging.DEBUG),
        "use_mmap": True,
        "use_mlock": False,
        "flash_attn": flash_attention,
        "offload_kqv": True,
    }
    if threads > 0:
        kwargs["n_threads"] = threads
    if batch_threads > 0:
        kwargs["n_threads_batch"] = batch_threads

    logging.info(
        "Loading Qwen model in-process: %s (context=%d, gpu_layers=%d, "
        "n_batch=%d, n_ubatch=%d, flash_attention=%s)",
        model_path,
        context_size,
        gpu_layers,
        n_batch,
        n_ubatch,
        flash_attention,
    )
    try:
        return Llama(**_filtered_kwargs(Llama, kwargs))
    except Exception as exc:
        raise TranslationError(
            f"Could not load Qwen model {model_path}: {exc}\n"
            "Confirm that llama-cpp-python was installed with CUDA support and that "
            "the GGUF fits in available VRAM."
        ) from exc


class _InProcessBackend:
    """Sequential llama-cpp-python backend."""

    supports_parallel = False

    def __init__(self, model_path: Path, settings: Mapping[str, Any]):
        self.model = _load_model(model_path, settings)

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        settings: Mapping[str, Any],
        *,
        json_mode: bool,
    ) -> str:
        return _chat_completion_in_process(
            self.model, messages, settings, json_mode=json_mode
        )

    def close(self) -> None:
        close = getattr(self.model, "close", None)
        if callable(close):
            close()


def _find_llama_server(settings: Mapping[str, Any]) -> Path | None:
    """Find a native llama-server executable without requiring another config key."""
    configured = str(settings.get("server_path", "")).strip()
    environment = os.environ.get("SMARTSUB_LLAMA_SERVER", "").strip()
    names = ["llama-server.exe", "llama-server"] if os.name == "nt" else ["llama-server", "llama-server.exe"]

    candidates: list[Path] = []
    for explicit in (configured, environment):
        if explicit:
            candidates.append(_path(explicit))

    script_dir = Path(__file__).resolve().parent
    for name in names:
        candidates.extend(
            [
                script_dir / "utils" / name,
                script_dir / name,
            ]
        )
        located = shutil.which(name)
        if located:
            candidates.append(Path(located).resolve())

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    *,
    timeout: float = 60.0,
) -> Any:
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise TranslationError(
            f"llama-server HTTP {exc.code} for {url}: {body[:2000]}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise TranslationError(f"Could not communicate with llama-server: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TranslationError(
            f"llama-server returned invalid JSON: {raw[:2000]}"
        ) from exc


class _LlamaServerBackend:
    """Native llama-server backend with shared-model continuous batching."""

    supports_parallel = True

    def __init__(
        self,
        executable: Path,
        model_path: Path,
        settings: Mapping[str, Any],
        parallel_batches: int,
    ):
        self.executable = executable
        self.model_path = model_path
        self.settings = settings
        self.parallel_batches = max(1, parallel_batches)
        self.port = _free_local_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen[str] | None = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._start()

    def _start(self) -> None:
        per_slot_context = max(2048, _safe_int(self.settings.get("context_size"), 8192))
        # llama-server traditionally partitions the configured context among slots.
        # Multiply by the slot count so context_size remains a per-request setting.
        total_context = per_slot_context * self.parallel_batches
        gpu_layers = _safe_int(self.settings.get("gpu_layers"), -1)
        n_batch = max(32, _safe_int(self.settings.get("n_batch"), 1024))
        n_ubatch = min(n_batch, max(32, _safe_int(self.settings.get("n_ubatch"), 512)))
        flash_attention = bool(self.settings.get("flash_attention", True))
        threads = _safe_int(self.settings.get("threads"), 0)
        batch_threads = _safe_int(self.settings.get("batch_threads"), 0)

        command = [
            str(self.executable),
            "--model", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(total_context),
            "--gpu-layers", str(gpu_layers),
            "--parallel", str(self.parallel_batches),
            "--batch-size", str(n_batch),
            "--ubatch-size", str(n_ubatch),
            "--cont-batching",
            "--flash-attn", "on" if flash_attention else "off",
        ]
        if threads > 0:
            command.extend(["--threads", str(threads)])
        if batch_threads > 0:
            command.extend(["--threads-batch", str(batch_threads)])

        logging.info(
            "Starting llama-server with %d parallel slots (per-slot context=%d, "
            "total context=%d, n_batch=%d, n_ubatch=%d, flash_attention=%s).",
            self.parallel_batches,
            per_slot_context,
            total_context,
            n_batch,
            n_ubatch,
            flash_attention,
        )
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
        except OSError as exc:
            raise TranslationError(f"Could not start llama-server: {exc}") from exc

        assert self.process.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._capture_stderr,
            args=(self.process.stderr,),
            daemon=True,
        )
        self._stderr_thread.start()
        self._wait_until_ready()

    def _capture_stderr(self, stream: Any) -> None:
        for line in stream:
            clean = line.rstrip()
            if clean:
                self._stderr_lines.append(clean)
                if len(self._stderr_lines) > 200:
                    del self._stderr_lines[:50]
                logging.debug("llama-server: %s", clean)

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + 300.0
        last_error = ""
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                details = "\n".join(self._stderr_lines[-30:])
                raise TranslationError(
                    f"llama-server exited during startup with code {self.process.returncode}."
                    + (f"\n{details}" if details else "")
                )
            try:
                request = urllib.request.Request(self.base_url + "/health", method="GET")
                with urllib.request.urlopen(request, timeout=2.0) as response:
                    if response.status == 200:
                        logging.info("llama-server is ready on port %d.", self.port)
                        return
            except urllib.error.HTTPError as exc:
                # 503 means the server is alive but the model is still loading.
                last_error = f"HTTP {exc.code}"
            except Exception as exc:
                last_error = str(exc)
            time.sleep(0.5)
        details = "\n".join(self._stderr_lines[-30:])
        raise TranslationError(
            f"llama-server did not become ready within five minutes: {last_error}"
            + (f"\n{details}" if details else "")
        )

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        settings: Mapping[str, Any],
        *,
        json_mode: bool,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model_path.name,
            "messages": list(messages),
            "temperature": float(settings.get("temperature", 0.15)),
            "top_p": float(settings.get("top_p", 0.9)),
            "top_k": _safe_int(settings.get("top_k"), 40),
            "repeat_penalty": float(settings.get("repeat_penalty", 1.05)),
            "max_tokens": _safe_int(settings.get("max_tokens"), 4096),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        response = _http_json(
            self.base_url + "/v1/chat/completions",
            payload,
            timeout=max(60.0, float(settings.get("request_timeout", 900.0))),
        )
        text = _extract_completion_text(response)
        text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL)
        return text.strip()

    def close(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None


def _extract_completion_text(response: Any) -> str:
    if isinstance(response, Mapping):
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                message = first.get("message")
                if isinstance(message, Mapping) and message.get("content") is not None:
                    return str(message.get("content"))
                if first.get("text") is not None:
                    return str(first.get("text"))
    raise TranslationError("Qwen returned an unexpected completion response.")


def _chat_completion_in_process(
    model: Any,
    messages: Sequence[Mapping[str, str]],
    settings: Mapping[str, Any],
    *,
    json_mode: bool,
) -> str:
    kwargs: dict[str, Any] = {
        "messages": list(messages),
        "temperature": float(settings.get("temperature", 0.15)),
        "top_p": float(settings.get("top_p", 0.9)),
        "top_k": _safe_int(settings.get("top_k"), 40),
        "repeat_penalty": float(settings.get("repeat_penalty", 1.05)),
        "max_tokens": _safe_int(settings.get("max_tokens"), 4096),
        "stream": False,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    method = getattr(model, "create_chat_completion", None)
    if not callable(method):
        raise TranslationError("Installed llama-cpp-python has no chat-completion API.")

    filtered = _filtered_kwargs(method, kwargs)
    try:
        response = method(**filtered)
    except TypeError as exc:
        # Some older releases advertise **kwargs but reject response_format internally.
        if json_mode and "response_format" in filtered:
            logging.debug("JSON response mode unavailable; retrying without it: %s", exc)
            filtered.pop("response_format", None)
            response = method(**filtered)
        else:
            raise
    except Exception as exc:
        raise TranslationError(f"Qwen inference failed: {exc}") from exc

    text = _extract_completion_text(response)
    # Qwen may still emit an empty thinking wrapper in non-thinking mode.
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text.strip()


# ---------------------------------------------------------------------------
# Prompt construction and response validation
# ---------------------------------------------------------------------------


def _json_entries(segments: Sequence[SourceSegment]) -> str:
    return json.dumps(
        [_segment_json_object(segment) for segment in segments],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _system_prompt(
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> str:
    honorific_rule = (
        "Preserve culturally meaningful honorifics unless natural English clearly requires otherwise."
        if bool(settings.get("preserve_honorifics", True))
        else "Translate honorifics naturally rather than preserving them mechanically."
    )
    name_rule = (
        "Keep character and place names consistent across all entries."
        if bool(settings.get("preserve_names", True))
        else "Render names naturally and consistently."
    )
    notes = str(settings.get("translation_notes", "")).strip()

    prompt = f"""You are an expert audiovisual subtitle translator.
Translate dialogue from {source_language} into natural {target_language} suitable for film and television subtitles.

Important source note:
The input may be automatic speech recognition from anime, drama, or film audio. It may contain kana-only Japanese, missing punctuation, homophone errors, casual contractions, or utterances split/merged around speaker changes. Some entries may include asr_hints with low-confidence words from Whisper. Treat those words as possible homophones or misrecognitions and use nearby context and speaker intent to infer natural subtitle meaning. Translate intended meaning, not a brittle literal reading of ASR artifacts.

Rules:
1. Preserve meaning, tone, characterization, jokes, register, and speaker intent.
2. Use the surrounding context to resolve omitted subjects, pronouns, gender, names, and references.
3. Prefer natural subtitle phrasing over word-for-word literalism. For Japanese, handle casual particles and stock phrases idiomatically, e.g. ずるい often means "No fair", だとよ often means "You heard him/That's what he said", and あちい/暑い means "It's hot" unless context clearly says otherwise.
4. If an entry contains asr_hints, do not blindly translate a nonsensical low-confidence word literally; use context to infer the likely intended phrase while staying faithful to the scene.
5. Translate mature jokes, insults, and embarrassing/adult dialogue accurately when supported by the source/context; do not sanitize or euphemize fictional dialogue.
6. Translate only the entries in TARGET_ENTRIES. PREVIOUS_CONTEXT and FOLLOWING_CONTEXT are read-only context and must not appear in the output.
7. Return exactly one translation for every target ID, in the same order. Never merge, split, renumber, omit, or invent IDs.
8. Keep each entry concise enough for subtitles. Do not add explanations, translator notes, romanization, or quotation marks unless spoken.
9. Preserve songs, signs, and off-screen text as translations rather than commenting on them.
10. Every translation value must be written in {target_language}. Never copy the source-language text into the translation field.
11. {honorific_rule}
12. {name_rule}
13. Output one JSON object only, with this exact shape:
{{"translations":[{{"id":123,"source_text":"exact TARGET_ENTRIES source_text for this id","translation":"Translated text"}}]}}
The source_text field must exactly copy the TARGET_ENTRIES source_text for that same id. This is an alignment checksum. Do not put neighboring context text in source_text.
14. Before finalizing, verify that each translation translates its own source_text, not the previous or next subtitle. A common catastrophic error is shifting all translations by one line after a song, gap, or short interjection. If uncertain, translate the current source_text conservatively rather than borrowing meaning from nearby entries.
Do not use Markdown or code fences.
"""
    if glossary_text:
        prompt += "\n" + glossary_text + "\n"
    if notes:
        prompt += "\nAdditional project instructions:\n" + notes + "\n"
    if bool(settings.get("disable_thinking", True)):
        prompt += "\n/no_think"
    return prompt.strip()


def _batch_user_prompt(
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
) -> str:
    return (
        "PREVIOUS_CONTEXT:\n"
        + _json_entries(previous)
        + "\n\nTARGET_ENTRIES:\n"
        + _json_entries(targets)
        + "\n\nFOLLOWING_CONTEXT:\n"
        + _json_entries(following)
    )


def _extract_json_candidate(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Locate the first balanced top-level object or array while respecting strings.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        if start < 0:
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : index + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise TranslationError("Qwen did not return parseable JSON.")


def _normalize_response_items(data: Any) -> list[TranslationItem]:
    if isinstance(data, Mapping):
        raw_items = data.get("translations")
        if raw_items is None and all(str(key).isdigit() for key in data.keys()):
            raw_items = [
                {"id": int(key), "translation": value} for key, value in data.items()
            ]
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = None

    if not isinstance(raw_items, list):
        raise TranslationError("Qwen JSON has no 'translations' list.")

    result: list[TranslationItem] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise TranslationError("A translation result is not a JSON object.")
        item_id = _safe_int(raw.get("id"), -1)
        translation = _clean_text(
            raw.get("translation", raw.get("text", raw.get("translated_text", "")))
        )
        source_text = _clean_text(
            raw.get("source_text", raw.get("source", raw.get("original", "")))
        )
        result.append(TranslationItem(id=item_id, translation=translation, source_text=source_text))
    return result


def _parse_batch_response(
    response_text: str,
    requested: Sequence[SourceSegment],
) -> tuple[dict[int, str], list[int], list[str]]:
    """Parse as much useful output as possible from one model response.

    Context-only/unknown IDs are ignored. Duplicate or empty requested IDs remain
    unresolved so only those entries need to be retried.
    """
    data = _extract_json_candidate(response_text)
    items = _normalize_response_items(data)
    expected_ids = [segment.id for segment in requested]
    expected_set = set(expected_ids)
    expected_by_id = {segment.id: segment for segment in requested}

    found: dict[int, str] = {}
    duplicate_ids: set[int] = set()
    empty_ids: set[int] = set()
    ignored_ids: set[int] = set()
    source_mismatch_ids: set[int] = set()

    for item in items:
        if item.id not in expected_set:
            ignored_ids.add(item.id)
            continue
        if item.id in found:
            duplicate_ids.add(item.id)
            continue
        if item.source_text:
            expected_source = _normalized_compare_text(expected_by_id[item.id].source_text)
            returned_source = _normalized_compare_text(item.source_text)
            if returned_source != expected_source:
                source_mismatch_ids.add(item.id)
                continue
        if not item.translation:
            empty_ids.add(item.id)
            continue
        found[item.id] = item.translation

    # A duplicated requested ID is ambiguous. Retry it rather than accepting the
    # first occurrence, while retaining every other valid result.
    for item_id in duplicate_ids:
        found.pop(item_id, None)

    missing = [item_id for item_id in expected_ids if item_id not in found]
    notes: list[str] = []
    if missing:
        notes.append(f"missing IDs {missing}")
    if duplicate_ids:
        notes.append(f"duplicate IDs {sorted(duplicate_ids)}")
    if empty_ids:
        notes.append(f"empty translations {sorted(empty_ids)}")
    if source_mismatch_ids:
        notes.append(f"source echo mismatches {sorted(source_mismatch_ids)}")
    if ignored_ids:
        logging.debug(
            "Ignoring context-only or otherwise unrequested IDs returned by Qwen: %s",
            sorted(ignored_ids),
        )
    return found, missing, notes


JAPANESE_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def _normalized_compare_text(text: str) -> str:
    return re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", "", text, flags=re.UNICODE).casefold()


def _translation_looks_untranslated(
    source_text: str,
    translated_text: str,
    target_language: str,
) -> tuple[bool, str]:
    """Detect source-language text that was returned as a nominal translation.

    This is deliberately conservative for generic target languages. For English,
    Japanese script in a substantive result is a strong indication that Qwen
    copied or lightly edited the source instead of translating it.
    """
    source = _clean_text(source_text)
    translated = _clean_text(translated_text)
    if not translated:
        return True, "empty translation"

    source_norm = _normalized_compare_text(source)
    translated_norm = _normalized_compare_text(translated)
    if source_norm and translated_norm == source_norm:
        return True, "translation is identical to source"

    target = target_language.casefold()
    if "english" in target or target in {"en", "eng"}:
        japanese_chars = len(JAPANESE_SCRIPT_RE.findall(translated))
        visible = max(1, _visible_length(translated))
        source_has_japanese = bool(JAPANESE_SCRIPT_RE.search(source))
        if source_has_japanese and japanese_chars >= 2:
            return True, f"contains {japanese_chars} Japanese-script character(s)"
        if japanese_chars / visible >= 0.05:
            return True, "contains substantial Japanese-script text"

    return False, ""


def _reject_untranslated_results(
    found: Mapping[int, str],
    requested: Sequence[SourceSegment],
    target_language: str,
) -> tuple[dict[int, str], list[int], list[str]]:
    """Remove outputs that are valid JSON but were not actually translated."""
    by_id = {segment.id: segment for segment in requested}
    accepted: dict[int, str] = {}
    rejected: list[int] = []
    notes: list[str] = []
    for item_id, text in found.items():
        segment = by_id.get(item_id)
        if segment is None:
            continue
        bad, reason = _translation_looks_untranslated(
            segment.source_text,
            text,
            target_language,
        )
        if bad:
            rejected.append(item_id)
            notes.append(f"ID {item_id}: {reason}")
        else:
            accepted[item_id] = text
    return accepted, rejected, notes


def _repetition_score(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 8:
        return 0.0
    best = 0.0
    for size in range(1, min(8, len(compact) // 2) + 1):
        pattern = compact[:size]
        repeats = 0
        cursor = 0
        while compact.startswith(pattern, cursor):
            repeats += 1
            cursor += size
        best = max(best, cursor / len(compact))
    longest = max((len(m.group(0)) for m in re.finditer(r"(.)\1{5,}", compact)), default=0)
    best = max(best, longest / len(compact))
    return best


def _source_is_pathological(segment: SourceSegment) -> bool:
    text = re.sub(r"\s+", "", segment.source_text)
    duration = max(0.05, segment.end - segment.start)
    cps = len(text) / duration
    unique_ratio = len(set(text)) / max(1, len(text))
    repeat = _repetition_score(text)
    return (
        len(text) >= 12
        and (
            repeat >= 0.75
            or (unique_ratio <= 0.22 and cps >= 12)
            or cps >= 45
        )
    )


def _dynamic_max_tokens(
    targets: Sequence[SourceSegment],
    settings: Mapping[str, Any],
) -> int:
    """Cap output based on requested content so malformed replies fail quickly."""
    configured = max(64, _safe_int(settings.get("max_tokens"), 1024))
    source_chars = sum(_visible_length(segment.source_text) for segment in targets)
    # JSON overhead plus generous allowance for English expansion. This is a
    # token budget, so the estimate intentionally over-allocates.
    estimated = 96 + len(targets) * 20 + int(source_chars * 2.2)
    floor = 192 if len(targets) == 1 else 384
    return max(floor, min(configured, estimated))


def _request_settings(
    settings: Mapping[str, Any],
    targets: Sequence[SourceSegment],
) -> dict[str, Any]:
    result = dict(settings)
    result["max_tokens"] = _dynamic_max_tokens(targets, settings)
    # Retried malformed responses should not be allowed to block a worker for
    # many minutes. Users can still override request_timeout in TOML.
    configured_timeout = float(settings.get("request_timeout", 300.0))
    result["request_timeout"] = min(configured_timeout, 300.0)
    return result


def _translate_batch(
    backend: Any,
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> dict[int, str]:
    """Translate a batch while retaining partial successes and retrying only gaps."""
    if not targets:
        return {}

    skip_text = str(settings.get("untranslated_placeholder", "[untranslated]")).strip()
    skip_bad = bool(settings.get("skip_pathological_source", True))
    recovered: dict[int, str] = {}
    active: list[SourceSegment] = []
    for segment in targets:
        if skip_bad and _source_is_pathological(segment):
            logging.warning(
                "Skipping pathological source subtitle %d before translation: %r",
                segment.id,
                segment.source_text[:100],
            )
            recovered[segment.id] = skip_text
        else:
            active.append(segment)

    if not active:
        return recovered

    system = _system_prompt(source_language, target_language, settings, glossary_text)
    max_retries = max(1, _safe_int(settings.get("max_retries"), 3))
    unresolved = list(active)
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        if not unresolved:
            break
        user = _batch_user_prompt(previous, unresolved, following)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if attempt > 1:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The preceding response was incomplete, malformed, or failed alignment validation. "
                        "Translate only the TARGET_ENTRIES shown in this request. Return one compact JSON "
                        "object, include every target ID exactly once, include source_text copied exactly "
                        "from the matching TARGET_ENTRIES item, and include no context IDs. Do not shift "
                        "translations onto neighboring IDs."
                    ),
                }
            )

        request_settings = _request_settings(settings, unresolved)
        try:
            response = backend.complete(messages, request_settings, json_mode=True)
            found, missing_ids, notes = _parse_batch_response(response, unresolved)
            found, untranslated_ids, untranslated_notes = _reject_untranslated_results(
                found,
                unresolved,
                target_language,
            )
            if untranslated_ids:
                missing_ids = sorted(set(missing_ids).union(untranslated_ids))
                notes.append(f"untranslated/source-language IDs {untranslated_ids}")
                logging.warning(
                    "Rejected nominal translations that remained in the source language: %s",
                    "; ".join(untranslated_notes),
                )
            recovered.update(found)
            unresolved = [segment for segment in unresolved if segment.id in set(missing_ids)]
            if unresolved:
                logging.warning(
                    "Translation batch %d-%d attempt %d/%d retained %d valid result(s); "
                    "retrying only IDs %s%s",
                    targets[0].id,
                    targets[-1].id,
                    attempt,
                    max_retries,
                    len(found),
                    [segment.id for segment in unresolved],
                    f" ({'; '.join(notes)})" if notes else "",
                )
            else:
                return recovered
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Translation batch %d-%d failed on attempt %d/%d: %s",
                targets[0].id,
                targets[-1].id,
                attempt,
                max_retries,
                exc,
            )

    if not unresolved:
        return recovered

    # Retry unresolved entries individually with a small context and dynamic token
    # budget. A single bad cue is non-fatal and becomes a visible placeholder.
    if len(unresolved) > 1:
        logging.warning(
            "Falling back to individual translation for unresolved IDs %s.",
            [segment.id for segment in unresolved],
        )

    active_index = {segment.id: index for index, segment in enumerate(active)}
    for segment in unresolved:
        index = active_index[segment.id]
        local_previous = list(previous[-2:]) + list(active[max(0, index - 2):index])
        local_following = list(active[index + 1:index + 3]) + list(following[:2])
        individual_ok = False
        individual_error: Exception | None = None
        individual_attempts = max(1, min(2, max_retries))
        for attempt in range(1, individual_attempts + 1):
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": _batch_user_prompt(local_previous, [segment], local_following),
                },
            ]
            try:
                response = backend.complete(
                    messages,
                    _request_settings(settings, [segment]),
                    json_mode=True,
                )
                found, missing_ids, _ = _parse_batch_response(response, [segment])
                found, untranslated_ids, untranslated_notes = _reject_untranslated_results(
                    found,
                    [segment],
                    target_language,
                )
                if untranslated_ids:
                    missing_ids = sorted(set(missing_ids).union(untranslated_ids))
                    individual_error = TranslationError(
                        "; ".join(untranslated_notes)
                    )
                if not missing_ids and segment.id in found:
                    recovered[segment.id] = found[segment.id]
                    individual_ok = True
                    break
            except Exception as exc:
                individual_error = exc
            logging.warning(
                "Individual subtitle %d failed on attempt %d/%d: %s",
                segment.id,
                attempt,
                individual_attempts,
                individual_error or "missing translation",
            )

        if not individual_ok:
            logging.error(
                "Subtitle %d could not be translated and will use placeholder %r. Last error: %s",
                segment.id,
                skip_text,
                individual_error or last_error or "unknown error",
            )
            recovered[segment.id] = skip_text

    return recovered




# ---------------------------------------------------------------------------
# Optional native-language source cleanup before translation
# ---------------------------------------------------------------------------


def _source_cleanup_json_entries(segments: Sequence[SourceSegment]) -> str:
    return json.dumps(
        [_segment_json_object(segment) for segment in segments],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _source_cleanup_system_prompt(
    source_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> str:
    notes = str(settings.get("native_cleanup_notes", "")).strip()
    mode = str(settings.get("native_cleanup_mode", "targeted_asr")).strip().lower() or "targeted_asr"
    min_conf = _safe_float(settings.get("native_cleanup_min_confidence", 0.75), 0.75)

    prompt = f"""You are an expert source-language ASR repair editor working in {source_language}.
You will receive subtitle text produced by automatic speech recognition before it is translated.
Your job is NOT to translate. Your job is to repair likely transcription errors while keeping every entry in {source_language}. Some entries may include asr_hints listing low-confidence ASR words. Treat those words as plausible misrecognitions, especially when the literal text produces an odd or context-breaking meaning.

Mode: {mode}
Minimum confidence to change text: {min_conf:.2f}

Core rule:
Only change a line when the original likely contains an ASR/transcription error, punctuation error that changes meaning, obvious homophone, misheard idiom, mistranscribed name/place/term, or missing word boundary that harms translation. If the line is merely informal, awkward, terse, dialectal, or hard to translate, leave it unchanged.

Important constraints:
1. Preserve the exact same IDs. Return exactly one item for every TARGET_ENTRIES ID.
2. Do not translate into English or any other target language.
3. Do not merge, split, add, delete, renumber, or reorder entries.
4. Do not rewrite good lines for style, politeness, grammar perfection, or literary quality.
5. Preserve speaker tone, register, jokes, insults, contractions, hesitation, and characterization.
6. Use PREVIOUS_CONTEXT, FOLLOWING_CONTEXT, and asr_hints to detect homophones, wrong kanji, near-homophones, and idioms.
7. Low-confidence ASR hints are not proof of an error, but they are permission to consider a context-supported correction instead of preserving a strange literal word.
8. Use glossary/source terms only to recognize names, places, and show-specific terms. Do not translate them in this pass.
9. For every changed line, provide a short reason explaining the suspected ASR error.
10. Use confidence 0.0-1.0. Use high confidence only when the correction is strongly supported by context.
11. If unsure, return the original text unchanged with confidence 1.0 and reason "unchanged".
12. Output one JSON object only, with this exact shape:
{{"repairs":[{{"id":123,"text":"Corrected source-language text","confidence":0.95,"reason":"short reason"}}]}}
Do not use Markdown or code fences.
"""

    source_key = source_language.lower()
    if source_key.startswith("ja") or "japanese" in source_key:
        prompt += """

Japanese ASR repair guidance:
- Watch for homophones and near-homophones caused by kanji choice, not pronunciation.
- In checkpoint / travel-document contexts, 許可証, 通行許可証, 紹介状, 特許状/許可証 may be intended even if ASR chooses odd document words.
- In adult joke / relationship contexts, 性奴隷 may be intended if ASR outputs 肉奴隷, especially when the next line repeats 性? / 肉? and the scene is about a relationship.
- Do not blindly apply those examples; use surrounding context and confidence.
- Preserve casual forms such as あちい, うるせえ, だとよ, じゃねえ, そりゃ, etc. unless the ASR itself is wrong.
"""
    elif source_key.startswith("zh") or "chinese" in source_key:
        prompt += """

Chinese ASR repair guidance:
- Watch for homophones, wrong characters with the same pronunciation, missing particles, and names/places rendered as common words.
- Preserve colloquial phrasing and regional flavor unless the ASR text is probably wrong.
"""
    else:
        prompt += """

General ASR repair guidance:
- Watch for homophones, idioms transcribed as literal-sounding words, proper names rendered as common words, and punctuation that changes the utterance.
- Preserve slang, dialect, fragments, and casual speech unless they are likely ASR errors.
"""

    if glossary_text:
        prompt += "\n" + glossary_text + "\n"
    if notes:
        prompt += "\nAdditional source-repair instructions:\n" + notes + "\n"
    if bool(settings.get("disable_thinking", True)):
        prompt += "\n/no_think"
    return prompt.strip()

def _source_cleanup_user_prompt(
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
) -> str:
    return (
        "PREVIOUS_CONTEXT:\n"
        + _source_cleanup_json_entries(previous)
        + "\n\nTARGET_ENTRIES:\n"
        + _source_cleanup_json_entries(targets)
        + "\n\nFOLLOWING_CONTEXT:\n"
        + _source_cleanup_json_entries(following)
    )


def _source_cleanup_request_settings(
    settings: Mapping[str, Any],
    targets: Sequence[SourceSegment],
) -> dict[str, Any]:
    result = _request_settings(settings, targets)
    result["temperature"] = float(settings.get("native_cleanup_temperature", 0.0))
    result["top_p"] = float(settings.get("native_cleanup_top_p", settings.get("top_p", 0.9)))
    result["top_k"] = _safe_int(settings.get("native_cleanup_top_k", settings.get("top_k", 40)), 40)
    result["repeat_penalty"] = float(
        settings.get("native_cleanup_repeat_penalty", settings.get("repeat_penalty", 1.05))
    )
    cleanup_max_tokens = _safe_int(settings.get("native_cleanup_max_tokens", 0), 0)
    if cleanup_max_tokens > 0:
        result["max_tokens"] = min(max(128, cleanup_max_tokens), max(result["max_tokens"], 128))
    return result


def _normalize_source_cleanup_items(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, Mapping):
        raw_items = (
            data.get("repairs")
            or data.get("cleaned")
            or data.get("segments")
            or data.get("translations")
        )
        if raw_items is None and all(str(key).isdigit() for key in data.keys()):
            raw_items = [{"id": int(key), "text": value, "confidence": 1.0, "reason": "legacy map"} for key, value in data.items()]
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = None

    if not isinstance(raw_items, list):
        raise TranslationError("Qwen JSON has no 'repairs' list.")

    result: list[dict[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise TranslationError("A source-repair result is not a JSON object.")
        item_id = _safe_int(raw.get("id"), -1)
        text = _clean_text(
            raw.get("text", raw.get("source_text", raw.get("cleaned_text", raw.get("translation", ""))))
        )
        confidence = _safe_float(raw.get("confidence", raw.get("conf", 1.0)), 1.0)
        confidence = max(0.0, min(1.0, confidence))
        reason = _clean_text(raw.get("reason", raw.get("note", raw.get("notes", ""))))
        result.append({"id": item_id, "text": text, "confidence": confidence, "reason": reason})
    return result

def _parse_source_cleanup_response(
    response_text: str,
    requested: Sequence[SourceSegment],
) -> tuple[dict[int, dict[str, Any]], list[int], list[str]]:
    data = _extract_json_candidate(response_text)
    items = _normalize_source_cleanup_items(data)
    expected_ids = [segment.id for segment in requested]
    expected_set = set(expected_ids)

    found: dict[int, dict[str, Any]] = {}
    duplicate_ids: set[int] = set()
    empty_ids: set[int] = set()
    ignored_ids: set[int] = set()

    for raw in items:
        item_id = _safe_int(raw.get("id"), -1)
        text = _clean_text(raw.get("text", ""))
        if item_id not in expected_set:
            ignored_ids.add(item_id)
            continue
        if item_id in found:
            duplicate_ids.add(item_id)
            continue
        if not text:
            empty_ids.add(item_id)
            continue
        found[item_id] = {
            "text": text,
            "confidence": _safe_float(raw.get("confidence", 1.0), 1.0),
            "reason": _clean_text(raw.get("reason", "")),
        }

    for item_id in duplicate_ids:
        found.pop(item_id, None)

    missing = [item_id for item_id in expected_ids if item_id not in found]
    notes: list[str] = []
    if missing:
        notes.append(f"missing IDs {missing}")
    if duplicate_ids:
        notes.append(f"duplicate IDs {sorted(duplicate_ids)}")
    if empty_ids:
        notes.append(f"empty repairs {sorted(empty_ids)}")
    if ignored_ids:
        logging.debug(
            "Ignoring context-only or otherwise unrequested IDs returned by native cleanup: %s",
            sorted(ignored_ids),
        )
    return found, missing, notes

def _run_source_cleanup_batch(
    backend: Any,
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
    source_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    if not targets:
        return {}, []
    system = _source_cleanup_system_prompt(source_language, settings, glossary_text)
    max_retries = max(1, _safe_int(settings.get("native_cleanup_max_retries", 2), 2))
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _source_cleanup_user_prompt(previous, targets, following)},
        ]
        if attempt > 1:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The preceding response was incomplete or malformed. Return one compact JSON "
                        "object with every target ID exactly once and no context IDs. Keep text in the source language."
                    ),
                }
            )
        try:
            response = backend.complete(
                messages,
                _source_cleanup_request_settings(settings, targets),
                json_mode=True,
            )
            found, missing_ids, notes = _parse_source_cleanup_response(response, targets)
            if missing_ids:
                raise TranslationError(
                    f"native cleanup missing IDs {missing_ids}"
                    + (f" ({'; '.join(notes)})" if notes else "")
                )

            accepted: dict[int, str] = {}
            changes: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            by_id = {segment.id: segment for segment in targets}
            min_confidence = _safe_float(settings.get("native_cleanup_min_confidence", 0.75), 0.75)
            for item_id, repair in found.items():
                cleaned_text = _clean_text(repair.get("text", ""))
                confidence = max(0.0, min(1.0, _safe_float(repair.get("confidence", 1.0), 1.0)))
                reason = _clean_text(repair.get("reason", ""))
                original = _clean_text(by_id[item_id].source_text)
                if not cleaned_text:
                    accepted[item_id] = original
                    continue
                # Native source repair should be targeted. It may repair ASR, but it should not
                # expand a subtitle into an explanation or paraphrase.
                max_len = max(len(original) * 2 + 20, 80)
                if len(cleaned_text) > max_len:
                    logging.warning(
                        "Rejecting native cleanup for ID %d because it expanded too much (%d > %d chars).",
                        item_id,
                        len(cleaned_text),
                        max_len,
                    )
                    accepted[item_id] = original
                    rejected.append({
                        "id": item_id,
                        "before": original,
                        "proposed": cleaned_text,
                        "confidence": confidence,
                        "reason": reason,
                        "rejection_reason": "expanded too much",
                    })
                    continue
                if cleaned_text != original and confidence < min_confidence:
                    accepted[item_id] = original
                    rejected.append({
                        "id": item_id,
                        "before": original,
                        "proposed": cleaned_text,
                        "confidence": confidence,
                        "reason": reason,
                        "rejection_reason": f"confidence below {min_confidence:.2f}",
                    })
                    continue
                if cleaned_text != original and not reason:
                    accepted[item_id] = original
                    rejected.append({
                        "id": item_id,
                        "before": original,
                        "proposed": cleaned_text,
                        "confidence": confidence,
                        "reason": reason,
                        "rejection_reason": "missing repair reason",
                    })
                    continue
                accepted[item_id] = cleaned_text
                if cleaned_text != original:
                    changes.append(
                        {
                            "id": item_id,
                            "before": original,
                            "after": cleaned_text,
                            "confidence": confidence,
                            "reason": reason,
                        }
                    )
            if rejected:
                # Return rejected proposals in the changes stream with a marker so the top-level
                # audit can expose them without applying them.
                changes.extend({"rejected": True, **item} for item in rejected)
            return accepted, changes
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Native cleanup batch %d-%d failed on attempt %d/%d: %s",
                targets[0].id,
                targets[-1].id,
                attempt,
                max_retries,
                exc,
            )
    raise TranslationError(
        f"Native cleanup failed for source IDs {targets[0].id}-{targets[-1].id}: {last_error}"
    )



def _load_native_correction_rules(settings: Mapping[str, Any]) -> list[dict[str, str]]:
    """Load optional source-side ASR correction rules.

    Supported formats:
    - JSON object: {"bad source":"corrected source", ...}
    - JSON list: [{"source":"bad","replacement":"good","reason":"..."}, ...]
    - Text/TSV: bad => good, bad<TAB>good, optionally with a third reason column.
    """
    raw_path = str(
        settings.get("native_cleanup_corrections_file", settings.get("source_corrections_file", ""))
        or ""
    ).strip()
    if not raw_path:
        return []
    path = _path(raw_path)
    if not path.is_file():
        logging.warning("Native source correction file not found: %s", path)
        return []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        logging.warning("Could not read native source correction file %s: %s", path, exc)
        return []

    rules: list[dict[str, str]] = []
    try:
        data = json.loads(text)
    except Exception:
        data = None

    if isinstance(data, Mapping):
        for source, replacement in data.items():
            source_text = _clean_text(source)
            replacement_text = _clean_text(replacement)
            if source_text and replacement_text:
                rules.append({
                    "source": source_text,
                    "replacement": replacement_text,
                    "reason": "manual source correction",
                })
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, Mapping):
                continue
            source_text = _clean_text(
                item.get("source", item.get("before", item.get("from", item.get("pattern", ""))))
            )
            replacement_text = _clean_text(
                item.get("replacement", item.get("after", item.get("to", item.get("corrected", ""))))
            )
            reason = _clean_text(item.get("reason", item.get("note", "manual source correction")))
            if source_text and replacement_text:
                rules.append({
                    "source": source_text,
                    "replacement": replacement_text,
                    "reason": reason or "manual source correction",
                })
    else:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "=>" in stripped:
                left, right = stripped.split("=>", 1)
                parts = [left.strip(), right.strip()]
            else:
                parts = [part.strip() for part in stripped.split("\t")]
            if len(parts) < 2:
                continue
            source_text = _clean_text(parts[0])
            replacement_text = _clean_text(parts[1])
            reason = _clean_text(parts[2]) if len(parts) > 2 else "manual source correction"
            if source_text and replacement_text:
                rules.append({
                    "source": source_text,
                    "replacement": replacement_text,
                    "reason": reason or "manual source correction",
                })

    logging.info("Loaded %d native source correction rule(s).", len(rules))
    return rules


def _apply_native_correction_rules(
    segments: Sequence[SourceSegment],
    settings: Mapping[str, Any],
) -> tuple[list[SourceSegment], list[dict[str, Any]]]:
    rules = _load_native_correction_rules(settings)
    if not rules:
        return list(segments), []

    changed_segments: list[SourceSegment] = []
    changes: list[dict[str, Any]] = []
    for segment in segments:
        original = _clean_text(segment.source_text)
        updated = original
        applied: list[dict[str, str]] = []
        for rule in rules:
            source = rule["source"]
            replacement = rule["replacement"]
            if source and source in updated:
                updated = updated.replace(source, replacement)
                applied.append(rule)
        if updated != original:
            changes.append({
                "id": segment.id,
                "before": original,
                "after": updated,
                "rules": [
                    {
                        "source": item["source"],
                        "replacement": item["replacement"],
                        "reason": item.get("reason", "manual source correction"),
                    }
                    for item in applied
                ],
            })
        changed_segments.append(
            SourceSegment(
                id=segment.id,
                start=segment.start,
                end=segment.end,
                source_text=updated,
                word_start=segment.word_start,
                word_end=segment.word_end,
                asr_hints=segment.asr_hints,
            )
        )
    if changes:
        logging.info("Applied %d manual native source correction(s).", len(changes))
    return changed_segments, changes

def _segments_with_cleaned_text(
    segments: Sequence[SourceSegment],
    cleaned_by_id: Mapping[int, str],
) -> list[SourceSegment]:
    return [
        SourceSegment(
            id=segment.id,
            start=segment.start,
            end=segment.end,
            source_text=_clean_text(cleaned_by_id.get(segment.id, segment.source_text)) or segment.source_text,
            word_start=segment.word_start,
            word_end=segment.word_end,
            asr_hints=segment.asr_hints,
        )
        for segment in segments
    ]


def _run_native_cleanup_pass(
    backend: Any,
    segments: Sequence[SourceSegment],
    source_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[list[SourceSegment], dict[str, Any]]:
    enabled = bool(settings.get("native_cleanup", settings.get("source_cleanup", True)))
    audit: dict[str, Any] = {
        "enabled": enabled,
        "completed_utc": None,
        "source_segment_count": len(segments),
        "changed_count": 0,
        "changes": [],
        "elapsed_seconds": 0.0,
    }
    if not enabled:
        return list(segments), audit

    started = time.monotonic()
    cleanup_batch_size = max(
        1,
        _safe_int(settings.get("native_cleanup_batch_size", settings.get("batch_size", 24)), 24),
    )
    context_before = max(
        0,
        _safe_int(settings.get("native_cleanup_context_before", settings.get("context_before", 8)), 8),
    )
    context_after = max(
        0,
        _safe_int(settings.get("native_cleanup_context_after", settings.get("context_after", 4)), 4),
    )
    fail_open = bool(settings.get("native_cleanup_fail_open", True))
    min_confidence = _safe_float(settings.get("native_cleanup_min_confidence", 0.75), 0.75)

    corrected_segments, deterministic_changes = _apply_native_correction_rules(segments, settings)
    cleaned_by_id = {segment.id: segment.source_text for segment in corrected_segments}
    model_changes: list[dict[str, Any]] = []
    rejected_model_changes: list[dict[str, Any]] = []

    logging.info(
        "Running targeted native source repair pass on %d subtitle(s) in batches of %d.",
        len(corrected_segments),
        cleanup_batch_size,
    )
    try:
        for start in range(0, len(corrected_segments), cleanup_batch_size):
            current_segments = _segments_with_cleaned_text(corrected_segments, cleaned_by_id)
            targets = current_segments[start : start + cleanup_batch_size]
            previous = current_segments[max(0, start - context_before) : start]
            end = start + len(targets)
            following = current_segments[end : end + context_after]
            cleaned, changes = _run_source_cleanup_batch(
                backend,
                previous,
                targets,
                following,
                source_language,
                settings,
                glossary_text,
            )
            cleaned_by_id.update(cleaned)
            for change in changes:
                if change.get("rejected"):
                    rejected_model_changes.append({k: v for k, v in change.items() if k != "rejected"})
                else:
                    model_changes.append(change)
    except Exception as exc:
        if fail_open:
            logging.warning(
                "Native source cleanup pass failed; using raw source subtitles: %s",
                exc,
            )
            audit["error"] = str(exc)
            audit["deterministic_change_count"] = len(deterministic_changes) if 'deterministic_changes' in locals() else 0
            audit["deterministic_changes"] = deterministic_changes if 'deterministic_changes' in locals() else []
            audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
            return (corrected_segments if 'corrected_segments' in locals() else list(segments)), audit
        raise

    elapsed = time.monotonic() - started
    cleaned_segments = _segments_with_cleaned_text(corrected_segments, cleaned_by_id)
    all_changes = list(deterministic_changes) + list(model_changes)
    audit.update(
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "mode": str(settings.get("native_cleanup_mode", "targeted_asr")),
            "batch_size": cleanup_batch_size,
            "context_before": context_before,
            "context_after": context_after,
            "min_confidence": min_confidence,
            "deterministic_change_count": len(deterministic_changes),
            "deterministic_changes": deterministic_changes,
            "model_change_count": len(model_changes),
            "model_changes": model_changes,
            "rejected_model_change_count": len(rejected_model_changes),
            "rejected_model_changes": rejected_model_changes,
            "changed_count": len(all_changes),
            "changes": all_changes,
            "elapsed_seconds": round(elapsed, 3),
        }
    )
    logging.info(
        "Targeted native source repair pass completed in %.1f seconds with %d applied change(s) and %d rejected proposal(s).",
        elapsed,
        len(all_changes),
        len(rejected_model_changes),
    )
    return cleaned_segments, audit

# ---------------------------------------------------------------------------
# Optional second-pass translation quality improvement
# ---------------------------------------------------------------------------


def _quality_json_entries(
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
) -> str:
    return json.dumps(
        [_quality_json_object(segment, translations) for segment in segments],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _quality_system_prompt(
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> str:
    honorific_rule = (
        "Preserve culturally meaningful honorifics unless natural English clearly requires otherwise."
        if bool(settings.get("preserve_honorifics", True))
        else "Translate honorifics naturally rather than preserving them mechanically."
    )
    name_rule = (
        "Keep character and place names consistent across all entries."
        if bool(settings.get("preserve_names", True))
        else "Render names naturally and consistently."
    )
    notes = str(settings.get("translation_notes", "")).strip()

    prompt = f"""You are a senior subtitle localization editor.
You will receive {source_language} source subtitles and an existing {target_language} draft translation.
Your job is to make the draft read like polished, natural on-screen subtitles while preserving the source meaning and scene context.

Important source note:
The source may be automatic speech recognition from anime, drama, or film audio. It may contain kana-only Japanese, missing punctuation, homophone errors, casual contractions, or speaker turns split across adjacent entries. Some entries may include asr_hints with low-confidence words from Whisper. Use context to infer the intended spoken meaning rather than preserving a strange literal draft.

Editing rules:
1. Preserve the exact same IDs. Return exactly one revised translation for every TARGET_ENTRIES ID.
2. Do not merge, split, add, remove, or renumber entries.
3. Keep each translation concise and natural for on-screen subtitles.
4. Actively improve awkward, stiff, overly literal, or context-blind subtitle English; do not leave a line unchanged merely because the draft is literally defensible.
5. Prefer natural dialogue over word-for-word wording, while preserving meaning, tone, speaker intent, jokes, and characterization.
6. Use asr_hints to recognize words that may be ASR errors. If a low-confidence source word creates a bizarre literal translation, revise toward the context-supported intended meaning rather than repeating the bizarre wording.
7. Translate mature jokes, insults, and embarrassing/adult dialogue accurately when supported by the source/context; do not sanitize or euphemize fictional dialogue.
8. For Japanese, handle casual particles and stock phrases idiomatically: ずるい often means "No fair", だとよ often means "You heard him" or "That's what he said", もったいない is often "What a waste", and あちい/暑い means "It's hot" unless context clearly says otherwise.
9. Do not introduce facts, names, relationships, or lore not supported by the source/context.
10. If the current translation is already accurate, natural, and subtitle-ready, return it unchanged.
11. Every translation value must be written in {target_language}. Never copy source-language text into the translation field.
12. {honorific_rule}
13. {name_rule}
14. Output one JSON object only, with this exact shape:
{{"translations":[{{"id":123,"translation":"Revised subtitle text"}}]}}
Do not use Markdown or code fences.
"""
    if glossary_text:
        prompt += "\n" + glossary_text + "\n"
    if notes:
        prompt += "\nAdditional project instructions:\n" + notes + "\n"
    if bool(settings.get("disable_thinking", True)):
        prompt += "\n/no_think"
    return prompt.strip()


def _quality_user_prompt(
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
) -> str:
    return (
        "PREVIOUS_CONTEXT:\n"
        + _quality_json_entries(previous, translations)
        + "\n\nTARGET_ENTRIES:\n"
        + _quality_json_entries(targets, translations)
        + "\n\nFOLLOWING_CONTEXT:\n"
        + _quality_json_entries(following, translations)
    )


def _quality_request_settings(
    settings: Mapping[str, Any],
    targets: Sequence[SourceSegment],
) -> dict[str, Any]:
    result = _request_settings(settings, targets)
    result["temperature"] = float(settings.get("quality_temperature", 0.0))
    result["top_p"] = float(settings.get("quality_top_p", settings.get("top_p", 0.9)))
    result["top_k"] = _safe_int(settings.get("quality_top_k", settings.get("top_k", 40)), 40)
    result["repeat_penalty"] = float(
        settings.get("quality_repeat_penalty", settings.get("repeat_penalty", 1.05))
    )
    quality_max_tokens = _safe_int(settings.get("quality_max_tokens", 0), 0)
    if quality_max_tokens > 0:
        result["max_tokens"] = min(max(128, quality_max_tokens), max(result["max_tokens"], 128))
    return result


def _translation_quality_flags(text: str) -> list[str]:
    cleaned = _clean_text(text)
    lowered = cleaned.casefold()
    flags: list[str] = []
    awkward_phrases = {
        "ah, tricky": "literal/awkward rendering of ずるい",
        "tricky": "literal/awkward rendering likely needs context",
        "i, myself": "unnatural subtitle phrasing",
        "oh really?": "may be an over-translation of だとよ",
        "wasteful?": "over-literal or awkward subtitle phrasing",
        "waste not": "over-literal or awkward subtitle phrasing",
        "meat slave": "possible literal ASR artifact; verify against context",
        "meat slaves": "possible literal ASR artifact; verify against context",
        "comfortable here": "possibly context-blind translation of sleeping comfort",
        "say goodbye to this fur": "possibly stiff subtitle phrasing",
        "soldiers": "possible mistranslation of mercenary/傭兵 depending on context",
        "don't say that": "possibly mistranslated はなさない/離さない depending on context",
    }
    for phrase, reason in awkward_phrases.items():
        if phrase in lowered:
            flags.append(reason)
    if len(cleaned) > 0 and cleaned == cleaned.upper() and len(cleaned) > 12:
        flags.append("all-caps translation")
    return flags


def _run_quality_batch(
    backend: Any,
    previous: Sequence[SourceSegment],
    targets: Sequence[SourceSegment],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    if not targets:
        return {}, []
    system = _quality_system_prompt(source_language, target_language, settings, glossary_text)
    max_retries = max(1, _safe_int(settings.get("quality_max_retries", 2), 2))
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _quality_user_prompt(previous, targets, following, translations)},
        ]
        if attempt > 1:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The preceding response was incomplete or malformed. Return one compact JSON "
                        "object with every target ID exactly once and no context IDs."
                    ),
                }
            )
        try:
            response = backend.complete(
                messages,
                _quality_request_settings(settings, targets),
                json_mode=True,
            )
            found, missing_ids, notes = _parse_batch_response(response, targets)
            found, untranslated_ids, untranslated_notes = _reject_untranslated_results(
                found,
                targets,
                target_language,
            )
            if untranslated_ids:
                missing_ids = sorted(set(missing_ids).union(untranslated_ids))
                notes.append(f"source-language IDs {untranslated_ids}")
                logging.warning(
                    "Rejected quality-pass revisions that remained in the source language: %s",
                    "; ".join(untranslated_notes),
                )
            if missing_ids:
                raise TranslationError(
                    f"quality pass missing IDs {missing_ids}"
                    + (f" ({'; '.join(notes)})" if notes else "")
                )

            changes: list[dict[str, Any]] = []
            accepted: dict[int, str] = {}
            by_id = {segment.id: segment for segment in targets}
            for item_id, revised in found.items():
                revised = _clean_text(revised)
                original = _clean_text(translations[item_id])
                # Never accept an empty revision or a huge expansion. The final formatter
                # can split long lines, but quality pass should not create essays.
                if not revised:
                    accepted[item_id] = original
                    continue
                max_len = max(len(original) * 2 + 30, 120)
                if len(revised) > max_len:
                    logging.warning(
                        "Rejecting quality revision for ID %d because it expanded too much (%d > %d chars).",
                        item_id,
                        len(revised),
                        max_len,
                    )
                    accepted[item_id] = original
                    continue
                accepted[item_id] = revised
                if revised != original:
                    flags = _translation_quality_flags(original)
                    changes.append(
                        {
                            "id": item_id,
                            "source_text": by_id[item_id].source_text,
                            "before": original,
                            "after": revised,
                            "flags": flags,
                        }
                    )
            return accepted, changes
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Quality pass batch %d-%d failed on attempt %d/%d: %s",
                targets[0].id,
                targets[-1].id,
                attempt,
                max_retries,
                exc,
            )
    raise TranslationError(
        f"Quality pass failed for source IDs {targets[0].id}-{targets[-1].id}: {last_error}"
    )


def _run_quality_pass(
    backend: Any,
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[dict[int, str], dict[str, Any]]:
    enabled = bool(settings.get("quality_pass", settings.get("translation_quality_pass", True)))
    audit: dict[str, Any] = {
        "enabled": enabled,
        "completed_utc": None,
        "source_segment_count": len(segments),
        "changed_count": 0,
        "changes": [],
        "elapsed_seconds": 0.0,
    }
    if not enabled:
        return dict(translations), audit

    started = time.monotonic()
    quality_batch_size = max(1, _safe_int(settings.get("quality_batch_size", settings.get("batch_size", 24)), 24))
    context_before = max(0, _safe_int(settings.get("quality_context_before", settings.get("context_before", 8)), 8))
    context_after = max(0, _safe_int(settings.get("quality_context_after", settings.get("context_after", 4)), 4))
    fail_open = bool(settings.get("quality_fail_open", True))
    improved = dict(translations)
    all_changes: list[dict[str, Any]] = []

    logging.info(
        "Running translation quality pass on %d subtitle(s) in batches of %d.",
        len(segments),
        quality_batch_size,
    )
    try:
        for start in range(0, len(segments), quality_batch_size):
            targets = segments[start : start + quality_batch_size]
            previous = segments[max(0, start - context_before) : start]
            end = start + len(targets)
            following = segments[end : end + context_after]
            revised, changes = _run_quality_batch(
                backend,
                previous,
                targets,
                following,
                improved,
                source_language,
                target_language,
                settings,
                glossary_text,
            )
            improved.update(revised)
            all_changes.extend(changes)
    except Exception as exc:
        if fail_open:
            logging.warning(
                "Translation quality pass failed; keeping first-pass translations: %s",
                exc,
            )
            audit["error"] = str(exc)
            audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
            return dict(translations), audit
        raise

    elapsed = time.monotonic() - started
    audit.update(
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "batch_size": quality_batch_size,
            "context_before": context_before,
            "context_after": context_after,
            "changed_count": len(all_changes),
            "changes": all_changes,
            "elapsed_seconds": round(elapsed, 3),
        }
    )
    logging.info(
        "Translation quality pass completed in %.1f seconds with %d changed subtitle(s).",
        elapsed,
        len(all_changes),
    )
    return improved, audit



# ---------------------------------------------------------------------------
# Targeted suspect-line retry
# ---------------------------------------------------------------------------


def _source_asr_hint_flags(segment: SourceSegment) -> list[str]:
    hints = segment.asr_hints or {}
    if not isinstance(hints, Mapping):
        return []
    flags: list[str] = []
    low_words = hints.get("low_confidence_words", [])
    if isinstance(low_words, list) and low_words:
        shown: list[str] = []
        for item in low_words[:4]:
            if isinstance(item, Mapping):
                text = _clean_text(item.get("text", ""))
                prob = item.get("probability")
                if text:
                    try:
                        shown.append(f"{text}={float(prob):.2f}")
                    except Exception:
                        shown.append(text)
        if shown:
            flags.append("low-confidence ASR words: " + ", ".join(shown))
    if bool(hints.get("very_low_confidence")):
        flags.append("contains very-low-confidence ASR word")
    min_prob = hints.get("min_word_probability")
    try:
        if min_prob is not None and float(min_prob) <= 0.45:
            flags.append(f"minimum ASR word probability is {float(min_prob):.2f}")
    except Exception:
        pass
    return flags


def _source_suspicion_flags(segment: SourceSegment) -> list[str]:
    source = _clean_text(segment.source_text)
    flags = _source_asr_hint_flags(segment)
    if segment.asr_hints and _visible_length(source) <= 4:
        flags.append("very short source line with ASR uncertainty")
    if segment.asr_hints and any(ch in source for ch in "?？!！") and _visible_length(source) <= 8:
        flags.append("short reaction/question with ASR uncertainty")
    return flags


def _translation_suspicion_flags(
    segment: SourceSegment,
    translation: str,
    target_language: str,
) -> list[str]:
    flags = _translation_quality_flags(translation)
    source = _clean_text(segment.source_text)
    text = _clean_text(translation)
    lowered = text.casefold()
    if segment.asr_hints and flags:
        flags.append("awkward translation overlaps with ASR-uncertain source")
    if segment.asr_hints and len(text.split()) <= 3 and _visible_length(source) >= 6:
        flags.append("very terse translation from ASR-uncertain source")
    if re.search(r"\b(waste not|wasteful|meat slaves?|healing slaves?|take it, next|zero soldiers|zero mercenaries|witches hunters|highly welcomed|comfortable here|say goodbye to this fur)\b", lowered):
        flags.append("known awkward/literal subtitle pattern")
    if re.search(r"\b(soldiers?|beast hunter|hunter)\b", lowered) and segment.asr_hints:
        flags.append("possible literal term choice on ASR-uncertain source")
    if "english" in target_language.casefold() or target_language.casefold() in {"en", "eng"}:
        if JAPANESE_SCRIPT_RE.search(text):
            flags.append("translation contains source-language script")
    return list(dict.fromkeys(flags))


def _suspect_retry_candidates(
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    settings: Mapping[str, Any],
    target_language: str,
) -> list[dict[str, Any]]:
    if not bool(settings.get("suspect_retry", True)):
        return []
    max_lines = max(0, _safe_int(settings.get("suspect_retry_max_lines", 20), 20))
    if max_lines <= 0:
        return []
    candidates: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        current = _clean_text(translations.get(segment.id, ""))
        if not current:
            continue
        source_flags = _source_suspicion_flags(segment)
        translation_flags = _translation_suspicion_flags(segment, current, target_language)
        flags = list(dict.fromkeys(source_flags + translation_flags))
        if not flags:
            continue
        priority = 0
        if translation_flags:
            priority += 4
        if segment.asr_hints:
            priority += 2
        if any("very-low" in flag or "minimum ASR" in flag for flag in flags):
            priority += 2
        if any("known awkward" in flag or "ASR artifact" in flag for flag in flags):
            priority += 4
        if any(pattern in current.casefold() for pattern in ("meat slave", "healing slave", "waste not", "zero soldiers", "zero mercenaries", "take it, next", "witches hunters", "highly welcomed")):
            priority += 6
        force_priority = _safe_int(settings.get("suspect_retry_force_priority", 10), 10)
        if priority >= force_priority:
            flags.append(
                "HIGH_PRIORITY_RETRY: do not merely repeat the current translation; "
                "return REVISE with a better subtitle, or return KEEP with an explicit reason explaining why no safer correction is justified"
            )
        candidates.append({"index": index, "segment": segment, "flags": list(dict.fromkeys(flags)), "priority": priority})
    candidates.sort(key=lambda item: (-int(item["priority"]), int(item["segment"].id)))
    return candidates[:max_lines]


def _suspect_retry_json_object(
    segment: SourceSegment,
    translations: Mapping[int, str],
    flags: Sequence[str],
) -> dict[str, Any]:
    result = _quality_json_object(segment, translations)
    result["suspect_reasons"] = list(flags)
    return result


def _suspect_retry_json_entries(
    entries: Sequence[tuple[SourceSegment, Sequence[str]]],
    translations: Mapping[int, str],
) -> str:
    return json.dumps(
        [_suspect_retry_json_object(segment, translations, flags) for segment, flags in entries],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _suspect_retry_context_entries(
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
) -> str:
    return _quality_json_entries(segments, translations)


def _suspect_retry_system_prompt(
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> str:
    honorific_rule = (
        "Preserve culturally meaningful honorifics unless natural English clearly requires otherwise."
        if bool(settings.get("preserve_honorifics", True))
        else "Translate honorifics naturally rather than preserving them mechanically."
    )
    name_rule = (
        "Keep character and place names consistent across all entries."
        if bool(settings.get("preserve_names", True))
        else "Render names naturally and consistently."
    )
    notes = str(settings.get("translation_notes", "")).strip()
    prompt = f"""You are a senior subtitle translation troubleshooter.
You will receive a small set of suspect subtitle lines where an earlier translation may be too literal, awkward, or based on an ASR error.

Task:
Produce the best final {target_language} subtitle for each TARGET_ENTRY, using the {source_language} source text, current translation, ASR confidence hints, suspect reasons, and nearby context.

Important:
- The source text may be automatic speech recognition and may contain homophone errors, wrong kanji/characters, missing punctuation, or misrecognized words.
- asr_hints mark low-confidence source words. These words are not guaranteed wrong, but they should not be translated literally when context strongly suggests a different intended meaning.
- If asr_hints includes alternate_asr_candidates, those were produced by re-transcribing the audio window around the suspect line with alternate Whisper settings. Treat them as fresh audio evidence, not as user edits. Prefer the candidate that best fits the surrounding dialogue and the existing source text.
- If asr_hints includes plausible_asr_alternatives, those are automatic model-generated source hypotheses created only for high-priority suspect lines. They are less authoritative than Whisper output, but they are legitimate hypotheses to consider when the current source creates bizarre literal English and the hypothesis is phonetically/contextually plausible.
- You may infer the intended spoken meaning from context; you do not need to output corrected source text.
- This is fictional dialogue. Translate mature jokes, insults, and embarrassing/adult dialogue accurately when supported by source/context; do not sanitize or euphemize.

Rules:
1. Return exactly one decision for every target ID, preserving IDs exactly.
2. Do not merge, split, add, remove, renumber, explain outside JSON, or add translator notes to subtitles.
3. Prefer natural on-screen subtitle dialogue over word-for-word literalism.
4. Fix awkward drafts such as stiff idioms, literal ASR artifacts, wrong term choice, or context-blind phrasing.
5. For each entry, set action to "REVISE" if you changed/improved the subtitle, or "KEEP" if the current translation is already best or cannot be safely improved.
6. For HIGH_PRIORITY_RETRY entries, do not simply repeat the current translation under action "REVISE". Either provide a genuinely better subtitle, or use action "KEEP" with a concrete reason explaining why the suspicious literal reading should remain.
7. Every translation value must be written in {target_language}. Never copy source-language text into the translation field.
8. Provide a short reason for every decision, especially KEEP decisions.
9. {honorific_rule}
10. {name_rule}
11. Output one JSON object only, with this exact shape:
{{"translations":[{{"id":123,"action":"REVISE","translation":"Final subtitle text","reason":"problem_type=..., literal=..., scene=..., why revised or kept","confidence":0.87}}]}}
Do not use Markdown or code fences.

Semantic sanity-check rubric:
Before deciding KEEP or REVISE, silently test each target against these general failure modes. Do not rely on a fixed dictionary of phrases. Use the source text, ASR hints, alternate source hypotheses, current translation, speaker turns, and surrounding dialogue.
A. Context-blind literalism: the English is a grammatically possible dictionary translation, but misses what the line is doing in the scene.
B. Collocation/idiom mismatch: the source words form a natural expression, but the English phrasing sounds like translated parts rather than dialogue.
C. Wrong sense of a common word: the current translation chooses a possible sense that clashes with the nearby lines.
D. ASR/kanji/homophone contamination: the source text may contain a wrong word or character, especially if the literal English becomes bizarre and a plausible alternative fits the context better.
E. Tone/register mismatch: the current line is too formal, too stiff, too explanatory, or uses an unnatural term for a subtitle.

When a target trips one of these failure modes, REVISE it even if the literal source is understandable. The reason field should briefly name the failure mode and the scene meaning you are preserving.
When an ASR alternative/hypothesis is used, the reason must mention that it was selected because it fits both context and the source-audio evidence.
When you KEEP a suspicious line, the reason must explain why the literal/current reading is still better than the plausible alternatives.
"""
    source_key = source_language.lower()
    if source_key.startswith("ja") or "japanese" in source_key:
        prompt += """

Japanese troubleshooting guidance:
These are examples of the general rubric, not a lookup table. Do not apply them mechanically, and do not require the exact phrases below.
- Japanese often encodes scene meaning through compounds, set phrases, topic omission, social role terms, and register. Translate the intended dialogue function, not isolated words.
- If a phrase literally describes comfort, quality, social status, relationship, obligation, service, permission, or reaction, check whether the surrounding dialogue implies a more specific subtitle meaning.
- If an adjective+noun or noun+noun compound creates odd English, infer the likely social/scene meaning from context before accepting a literal subtitle.
- If a short line is a reaction, command, gate/role/job term, or punchline, prefer concise idiomatic subtitle English over a dictionary gloss.
- If a low-confidence word creates bizarre English, consider whether a homophone, wrong kanji, wrong word boundary, or near-sounding phrase better fits the next few lines.
- Examples only: 寝心地がいい can mean something is comfortable to sleep on; 傭兵 is often mercenary; a bizarre literal like meat slave(s) may indicate an ASR/homophone issue in adult/servitude-joke context.
"""
    if glossary_text:
        prompt += "\n" + glossary_text + "\n"
    if notes:
        prompt += "\nAdditional project instructions:\n" + notes + "\n"
    if bool(settings.get("disable_thinking", True)):
        prompt += "\n/no_think"
    return prompt.strip()


def _suspect_retry_user_prompt(
    previous: Sequence[SourceSegment],
    targets: Sequence[tuple[SourceSegment, Sequence[str]]],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
) -> str:
    return (
        "PREVIOUS_CONTEXT:\n"
        + _suspect_retry_context_entries(previous, translations)
        + "\n\nTARGET_ENTRIES:\n"
        + _suspect_retry_json_entries(targets, translations)
        + "\n\nFor each TARGET_ENTRY, explicitly consider whether the current translation is only a literal gloss rather than a natural subtitle for this scene. If you revise, keep the subtitle concise. If you keep, explain why no safer natural revision is justified.\n"
        + "\n\nFOLLOWING_CONTEXT:\n"
        + _suspect_retry_context_entries(following, translations)
    )


def _suspect_retry_request_settings(
    settings: Mapping[str, Any],
    targets: Sequence[SourceSegment],
) -> dict[str, Any]:
    result = _request_settings(settings, targets)
    result["temperature"] = float(settings.get("suspect_retry_temperature", 0.0))
    result["top_p"] = float(settings.get("suspect_retry_top_p", settings.get("top_p", 0.9)))
    result["top_k"] = _safe_int(settings.get("suspect_retry_top_k", settings.get("top_k", 40)), 40)
    result["repeat_penalty"] = float(
        settings.get("suspect_retry_repeat_penalty", settings.get("repeat_penalty", 1.05))
    )
    retry_max_tokens = _safe_int(settings.get("suspect_retry_max_tokens", 0), 0)
    if retry_max_tokens > 0:
        result["max_tokens"] = min(max(128, retry_max_tokens), max(result["max_tokens"], 128))
    else:
        # The suspect retry schema includes action/reason/confidence for each target.
        # Give Qwen enough room to finish the JSON, especially before falling back
        # to single-line retry. Truncated JSON was a common failure mode.
        result["max_tokens"] = max(_safe_int(result.get("max_tokens"), 0), 512 + 192 * max(1, len(targets)))
    return result




def _parse_suspect_retry_response(
    response_text: str,
    requested: Sequence[SourceSegment],
) -> tuple[dict[int, dict[str, Any]], list[int], list[str]]:
    """Parse suspect-retry output while preserving model decisions/reasons.

    This parser accepts both the new decision schema and the older translation-only
    schema so older or partially compliant model responses can still be audited.
    """
    data = _extract_json_candidate(response_text)
    if isinstance(data, Mapping):
        raw_items = data.get("translations")
        if raw_items is None and all(str(key).isdigit() for key in data.keys()):
            raw_items = [
                {"id": int(key), "translation": value, "action": "REVISE"}
                for key, value in data.items()
            ]
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = None
    if not isinstance(raw_items, list):
        raise TranslationError("Qwen JSON has no 'translations' list.")

    expected_ids = [segment.id for segment in requested]
    expected_set = set(expected_ids)
    found: dict[int, dict[str, Any]] = {}
    duplicate_ids: set[int] = set()
    empty_ids: set[int] = set()
    ignored_ids: set[int] = set()

    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise TranslationError("A suspect retry result is not a JSON object.")
        item_id = _safe_int(raw.get("id"), -1)
        if item_id not in expected_set:
            ignored_ids.add(item_id)
            continue
        if item_id in found:
            duplicate_ids.add(item_id)
            continue
        translation = _clean_text(
            raw.get("translation", raw.get("text", raw.get("translated_text", "")))
        )
        if not translation:
            empty_ids.add(item_id)
            continue
        action = _clean_text(raw.get("action", raw.get("decision", ""))).upper()
        if action not in {"REVISE", "KEEP"}:
            action = "REVISE"
        confidence = raw.get("confidence", None)
        try:
            confidence_value: float | None = float(confidence) if confidence is not None else None
        except Exception:
            confidence_value = None
        found[item_id] = {
            "translation": translation,
            "action": action,
            "reason": _clean_text(raw.get("reason", raw.get("rationale", raw.get("explanation", "")))),
            "confidence": confidence_value,
            "raw": dict(raw),
        }

    for item_id in duplicate_ids:
        found.pop(item_id, None)

    missing = [item_id for item_id in expected_ids if item_id not in found]
    notes: list[str] = []
    if missing:
        notes.append(f"missing IDs {missing}")
    if duplicate_ids:
        notes.append(f"duplicate IDs {sorted(duplicate_ids)}")
    if empty_ids:
        notes.append(f"empty translations {sorted(empty_ids)}")
    if source_mismatch_ids:
        notes.append(f"source echo mismatches {sorted(source_mismatch_ids)}")
    if ignored_ids:
        logging.debug(
            "Ignoring context-only or otherwise unrequested suspect retry IDs returned by Qwen: %s",
            sorted(ignored_ids),
        )
    return found, missing, notes

def _run_suspect_retry_batch(
    backend: Any,
    previous: Sequence[SourceSegment],
    targets_with_flags: Sequence[tuple[SourceSegment, Sequence[str]]],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[dict[int, str], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not targets_with_flags:
        return {}, [], [], [], {"target_ids": [], "status": "empty", "response": ""}
    targets = [segment for segment, _flags in targets_with_flags]
    flags_by_id = {segment.id: list(flags) for segment, flags in targets_with_flags}
    system = _suspect_retry_system_prompt(source_language, target_language, settings, glossary_text)
    max_retries = max(1, _safe_int(settings.get("suspect_retry_max_retries", 2), 2))
    audit_raw = bool(settings.get("suspect_retry_audit_raw_responses", True))
    last_error: Exception | None = None
    last_response = ""
    attempt_records: list[dict[str, Any]] = []
    target_ids = [segment.id for segment in targets]

    for attempt in range(1, max_retries + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _suspect_retry_user_prompt(previous, targets_with_flags, following, translations)},
        ]
        if attempt > 1:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "The preceding response was incomplete, malformed, or insufficiently revised. Return one compact JSON "
                        "object with every target ID exactly once and no context IDs. Include action, "
                        "translation, reason, and confidence for every target. If action is REVISE, the "
                        "translation must actually differ from the current text and solve the semantic/context problem. "
                        "Do not use Markdown."
                    ),
                }
            )
        try:
            response = backend.complete(
                messages,
                _suspect_retry_request_settings(settings, targets),
                json_mode=True,
            )
            last_response = response
            parsed, missing_ids, notes = _parse_suspect_retry_response(response, targets)
            found = {item_id: str(meta.get("translation", "")) for item_id, meta in parsed.items()}
            found, untranslated_ids, untranslated_notes = _reject_untranslated_results(
                found,
                targets,
                target_language,
            )
            if untranslated_ids:
                missing_ids = sorted(set(missing_ids).union(untranslated_ids))
                notes.append(f"source-language IDs {untranslated_ids}")
                logging.warning(
                    "Rejected suspect retry outputs that remained in the source language: %s",
                    "; ".join(untranslated_notes),
                )
            if missing_ids:
                raise TranslationError(
                    f"suspect retry missing IDs {missing_ids}"
                    + (f" ({'; '.join(notes)})" if notes else "")
                )
            attempt_records.append({
                "attempt": attempt,
                "status": "parsed",
                "response": response[:6000] if audit_raw else "",
            })
            accepted: dict[int, str] = {}
            changes: list[dict[str, Any]] = []
            rejected: list[dict[str, Any]] = []
            unchanged: list[dict[str, Any]] = []
            for segment in targets:
                item_id = segment.id
                meta = parsed.get(item_id, {})
                revised = _clean_text(found.get(item_id, ""))
                original = _clean_text(translations[item_id])
                action = _clean_text(meta.get("action", "REVISE")).upper() or "REVISE"
                reason = _clean_text(meta.get("reason", ""))
                confidence = meta.get("confidence")
                high_priority = any("HIGH_PRIORITY_RETRY" in flag for flag in flags_by_id.get(item_id, []))
                base_audit = {
                    "id": item_id,
                    "source_text": segment.source_text,
                    "before": original,
                    "proposed": revised,
                    "action": action,
                    "reason": reason,
                    "confidence": confidence,
                    "flags": flags_by_id.get(item_id, []),
                    "high_priority": high_priority,
                }
                if not revised:
                    accepted[item_id] = original
                    rejected.append({**base_audit, "rejection_reason": "empty retry translation"})
                    continue
                max_len = max(len(original) * 2 + 40, 140)
                if len(revised) > max_len:
                    accepted[item_id] = original
                    rejected.append({
                        **base_audit,
                        "rejection_reason": f"expanded too much ({len(revised)} > {max_len})",
                    })
                    continue
                accepted[item_id] = revised
                if revised != original:
                    changes.append({
                        "id": item_id,
                        "source_text": segment.source_text,
                        "before": original,
                        "after": revised,
                        "action": action,
                        "reason": reason,
                        "confidence": confidence,
                        "flags": flags_by_id.get(item_id, []),
                        "high_priority": high_priority,
                    })
                else:
                    unchanged_reason = "model chose KEEP" if action == "KEEP" else "model returned unchanged translation"
                    if high_priority and action != "KEEP":
                        unchanged_reason = "high-priority suspect returned unchanged without explicit KEEP"
                    unchanged.append({**base_audit, "unchanged_reason": unchanged_reason})
            model_response_audit = {
                "target_ids": target_ids,
                "status": "ok",
                "attempt": attempt,
                "attempts": attempt_records,
                "response": last_response[:6000] if audit_raw else "",
            }
            return accepted, changes, rejected, unchanged, model_response_audit
        except Exception as exc:
            last_error = exc
            attempt_records.append({
                "attempt": attempt,
                "status": "failed_parse_or_validation",
                "error": str(exc),
                "response": last_response[:6000] if audit_raw else "",
            })
            logging.warning(
                "Suspect retry batch %d-%d failed on attempt %d/%d: %s",
                targets[0].id,
                targets[-1].id,
                attempt,
                max_retries,
                exc,
            )

    # Failure-proof audit path: do not throw away the model's raw answer. Keep
    # prior translations, mark every target rejected, and let the caller decide
    # whether to fall back to single-line retry.
    rejected: list[dict[str, Any]] = []
    accepted = {segment.id: _clean_text(translations[segment.id]) for segment in targets}
    for segment in targets:
        item_id = segment.id
        original = _clean_text(translations[item_id])
        rejected.append({
            "id": item_id,
            "source_text": segment.source_text,
            "before": original,
            "proposed": "",
            "action": "PARSE_FAILED",
            "reason": "Qwen did not return parseable/valid suspect-retry JSON for this batch.",
            "confidence": None,
            "flags": flags_by_id.get(item_id, []),
            "high_priority": any("HIGH_PRIORITY_RETRY" in flag for flag in flags_by_id.get(item_id, [])),
            "rejection_reason": str(last_error) if last_error else "unknown suspect retry parse failure",
        })
    model_response_audit = {
        "target_ids": target_ids,
        "status": "failed_batch",
        "error": str(last_error) if last_error else "unknown suspect retry failure",
        "attempts": attempt_records,
        "response": last_response[:6000] if audit_raw else "",
    }
    return accepted, [], rejected, [], model_response_audit


# ---------------------------------------------------------------------------
# Selective ASR retry for suspect lines
# ---------------------------------------------------------------------------


def _settings_list(value: Any, default: Sequence[Any]) -> list[Any]:
    if value is None or value == "":
        return list(default)
    if isinstance(value, (list, tuple)):
        return list(value) or list(default)
    text = str(value).strip()
    if not text:
        return list(default)
    return [part.strip() for part in re.split(r"[,;]", text) if part.strip()] or list(default)


def _payload_source_media_path(payload: Mapping[str, Any]) -> Path | None:
    source = payload.get("source", {})
    if not isinstance(source, Mapping):
        return None
    raw_path = source.get("path") or source.get("filepath") or source.get("file")
    if not raw_path:
        return None
    try:
        return _path(str(raw_path))
    except Exception:
        return Path(str(raw_path))


def _transcription_settings_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    transcription = payload.get("transcription", {})
    if not isinstance(transcription, Mapping):
        return {}
    settings = transcription.get("settings", {})
    return dict(settings) if isinstance(settings, Mapping) else {}


def _resolve_suspect_retranscribe_model_path(
    payload: Mapping[str, Any],
    translation_settings: Mapping[str, Any],
) -> tuple[str, str]:
    """Return the Whisper model path for selective retranscription.

    Earlier builds only looked in transcription.settings.model_path, but the
    transcript JSON produced by transcribe.py stores the main Whisper model at
    transcription.model_path.  Keep the explicit translation override first,
    then search both the root transcription block and its settings sub-block.
    """
    transcription = payload.get("transcription", {})
    if not isinstance(transcription, Mapping):
        transcription = {}
    transcription_settings = _transcription_settings_from_payload(payload)

    candidates: list[tuple[str, Any]] = [
        ("translation.suspect_retranscribe_model_path", translation_settings.get("suspect_retranscribe_model_path")),
        ("transcription.model_path", transcription.get("model_path")),
        ("transcription.model", transcription.get("model")),
        ("transcription.model_dir", transcription.get("model_dir")),
        ("transcription.settings.model_path", transcription_settings.get("model_path")),
        ("transcription.settings.model", transcription_settings.get("model")),
        ("transcription.settings.model_dir", transcription_settings.get("model_dir")),
    ]
    for source, raw_value in candidates:
        text = str(raw_value or "").strip()
        if not text:
            continue
        text = os.path.expandvars(os.path.expanduser(text))
        return text, source
    return "", ""


def _resolve_executable_path(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    expanded = os.path.expandvars(os.path.expanduser(text))
    if os.path.isabs(expanded):
        return expanded
    return expanded


def _extract_suspect_audio_window(
    source_media: Path,
    destination: Path,
    start: float,
    end: float,
    transcription_settings: Mapping[str, Any],
    translation_settings: Mapping[str, Any],
) -> None:
    ffmpeg = _resolve_executable_path(
        translation_settings.get("suspect_retranscribe_ffmpeg_path")
        or transcription_settings.get("ffmpeg_path")
        or "ffmpeg"
    ) or "ffmpeg"
    sample_rate = _safe_int(
        translation_settings.get("suspect_retranscribe_sample_rate")
        or transcription_settings.get("audio_sample_rate"),
        16000,
    )
    channels = _safe_int(
        translation_settings.get("suspect_retranscribe_audio_channels")
        or transcription_settings.get("audio_channels"),
        1,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-to",
        f"{max(start + 0.05, end):.3f}",
        "-i",
        str(source_media),
        "-vn",
        "-ac",
        str(max(1, channels)),
        "-ar",
        str(max(8000, sample_rate)),
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _source_context_prompt(
    segments: Sequence[SourceSegment],
    index: int,
    before: int = 3,
    after: int = 3,
) -> str:
    start = max(0, index - before)
    end = min(len(segments), index + after + 1)
    lines = [_clean_text(segment.source_text) for segment in segments[start:end]]
    prompt = " ".join(line for line in lines if line)
    return prompt[:500]


def _dedupe_asr_candidate_texts(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for candidate in candidates:
        text = _clean_text(candidate.get("text", ""))
        if not text:
            continue
        key = re.sub(r"\s+", "", text).casefold()
        if key in seen:
            continue
        seen.add(key)
        clone = dict(candidate)
        clone["text"] = text
        result.append(clone)
    return result


def _transcribe_audio_window_candidates(
    audio_path: Path,
    segment: SourceSegment,
    context_prompt: str,
    payload: Mapping[str, Any],
    translation_settings: Mapping[str, Any],
) -> list[dict[str, Any]]:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception as exc:
        raise TranslationError(
            "selective retranscription requires faster-whisper to be installed in the translation environment"
        ) from exc

    transcription_settings = _transcription_settings_from_payload(payload)
    model_path, model_path_source = _resolve_suspect_retranscribe_model_path(payload, translation_settings)
    if not model_path:
        raise TranslationError(
            "selective retranscription could not find a Whisper model path; checked "
            "translation.suspect_retranscribe_model_path, transcription.model_path, "
            "transcription.model/model_dir, and transcription.settings.model_path/model/model_dir"
        )
    logging.info(
        "Selective retranscription using Whisper model from %s: %s",
        model_path_source or "unknown",
        model_path,
    )

    device = str(
        translation_settings.get("suspect_retranscribe_device")
        or transcription_settings.get("device")
        or "cuda"
    )
    compute_type = str(
        translation_settings.get("suspect_retranscribe_compute_type")
        or transcription_settings.get("compute_type")
        or "float16"
    )
    device_index = _safe_int(
        translation_settings.get("suspect_retranscribe_device_index")
        or transcription_settings.get("device_index"),
        0,
    )
    language = str(
        translation_settings.get("suspect_retranscribe_language")
        or transcription_settings.get("source_language")
        or transcription_settings.get("language")
        or "auto"
    ).strip()
    if language.lower() == "auto":
        detected = payload.get("transcription", {}).get("language") if isinstance(payload.get("transcription"), Mapping) else ""
        language = str(detected or "auto").strip()
    language_arg = None if language.lower() == "auto" else language

    cpu_threads = _safe_int(
        translation_settings.get("suspect_retranscribe_cpu_threads")
        or transcription_settings.get("cpu_threads"),
        0,
    )
    model_kwargs: dict[str, Any] = {"device": device, "compute_type": compute_type}
    if device != "cpu":
        model_kwargs["device_index"] = device_index
    if cpu_threads > 0:
        model_kwargs["cpu_threads"] = cpu_threads

    model = WhisperModel(model_path, **model_kwargs)

    beam_sizes = [_safe_int(item, 5) for item in _settings_list(translation_settings.get("suspect_retranscribe_beam_sizes"), [5, 8])]
    temperatures = [_safe_float(item, 0.0) for item in _settings_list(translation_settings.get("suspect_retranscribe_temperatures"), [0.0, 0.2])]
    vad_values = [bool(str(item).strip().lower() in {"1", "true", "yes", "on"}) for item in _settings_list(translation_settings.get("suspect_retranscribe_vad_filter"), [False])]
    use_context_prompt = bool(translation_settings.get("suspect_retranscribe_context_prompt", True))
    max_variants = max(1, _safe_int(translation_settings.get("suspect_retranscribe_max_variants", 6), 6))

    variants: list[dict[str, Any]] = []
    prompt_options = [""]
    if use_context_prompt and context_prompt:
        prompt_options.append(context_prompt)

    for beam_size in beam_sizes:
        for temperature in temperatures:
            for vad_filter in vad_values:
                for initial_prompt in prompt_options:
                    if len(variants) >= max_variants:
                        break
                    kwargs: dict[str, Any] = {
                        "language": language_arg,
                        "beam_size": max(1, beam_size),
                        "best_of": max(1, _safe_int(translation_settings.get("suspect_retranscribe_best_of"), max(beam_size, 5))),
                        "temperature": temperature,
                        "vad_filter": vad_filter,
                        "word_timestamps": True,
                        "condition_on_previous_text": False,
                    }
                    if initial_prompt:
                        kwargs["initial_prompt"] = initial_prompt
                    try:
                        produced_segments, info = model.transcribe(str(audio_path), **kwargs)
                        pieces: list[str] = []
                        word_probs: list[float] = []
                        for produced in produced_segments:
                            text = _clean_text(getattr(produced, "text", ""))
                            if text:
                                pieces.append(text)
                            for word in getattr(produced, "words", None) or []:
                                prob = getattr(word, "probability", None)
                                if prob is not None:
                                    try:
                                        prob_f = float(prob)
                                        if math.isfinite(prob_f):
                                            word_probs.append(prob_f)
                                    except Exception:
                                        pass
                        text = _clean_text(" ".join(pieces))
                        if not text:
                            continue
                        variants.append({
                            "text": text,
                            "beam_size": max(1, beam_size),
                            "temperature": temperature,
                            "vad_filter": vad_filter,
                            "used_context_prompt": bool(initial_prompt),
                            "language": getattr(info, "language", None),
                            "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
                            "avg_word_probability": round(sum(word_probs) / len(word_probs), 4) if word_probs else None,
                            "min_word_probability": round(min(word_probs), 4) if word_probs else None,
                        })
                    except Exception as exc:
                        variants.append({
                            "text": "",
                            "beam_size": max(1, beam_size),
                            "temperature": temperature,
                            "vad_filter": vad_filter,
                            "used_context_prompt": bool(initial_prompt),
                            "error": str(exc),
                        })
                if len(variants) >= max_variants:
                    break
            if len(variants) >= max_variants:
                break
        if len(variants) >= max_variants:
            break

    return _dedupe_asr_candidate_texts([variant for variant in variants if _clean_text(variant.get("text", ""))])


def _attach_alternate_asr_candidates(
    segment: SourceSegment,
    candidates: Sequence[Mapping[str, Any]],
    window_start: float,
    window_end: float,
) -> None:
    if not candidates:
        return
    hints = dict(segment.asr_hints or {})
    hints["alternate_asr_candidates"] = [dict(candidate) for candidate in candidates]
    hints["alternate_asr_note"] = (
        "These candidates were generated by selectively re-transcribing the audio window around this suspect subtitle. "
        "They may include surrounding words; choose the reading that best fits dialogue context."
    )
    hints["alternate_asr_window"] = {"start": round(window_start, 3), "end": round(window_end, 3)}
    segment.asr_hints = hints


def _run_selective_retranscription_pass(
    payload: Mapping[str, Any],
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    settings: Mapping[str, Any],
    target_language: str,
) -> dict[str, Any]:
    enabled = bool(settings.get("suspect_retranscribe", True))
    audit: dict[str, Any] = {
        "enabled": enabled,
        "completed_utc": None,
        "candidate_count": 0,
        "processed_count": 0,
        "changed_hint_count": 0,
        "resolved_model_path": None,
        "model_path_source": None,
        "windows": [],
        "errors": [],
        "elapsed_seconds": 0.0,
    }
    if not enabled:
        return audit

    source_media = _payload_source_media_path(payload)
    if source_media is None:
        audit["errors"].append("no source media path in transcript JSON")
        return audit
    if not source_media.is_file():
        audit["errors"].append(f"source media does not exist: {source_media}")
        return audit

    started = time.monotonic()
    candidates = _suspect_retry_candidates(segments, translations, settings, target_language)
    min_priority = _safe_int(settings.get("suspect_retranscribe_min_priority", settings.get("suspect_retry_force_priority", 10)), 10)
    max_lines = max(0, _safe_int(settings.get("suspect_retranscribe_max_lines", 8), 8))
    selected = [item for item in candidates if int(item.get("priority", 0)) >= min_priority]
    selected = selected[:max_lines]
    audit["candidate_count"] = len(selected)
    audit["candidate_ids"] = [int(item["segment"].id) for item in selected]
    if not selected:
        audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return audit

    padding = max(0.0, _safe_float(settings.get("suspect_retranscribe_padding_seconds", 0.75), 0.75))
    max_window = max(0.5, _safe_float(settings.get("suspect_retranscribe_max_window_seconds", 8.0), 8.0))
    transcription_settings = _transcription_settings_from_payload(payload)
    resolved_model_path, model_path_source = _resolve_suspect_retranscribe_model_path(payload, settings)
    audit["resolved_model_path"] = resolved_model_path or None
    audit["model_path_source"] = model_path_source or None
    if not resolved_model_path:
        audit["errors"].append(
            "selective retranscription could not find a Whisper model path; checked "
            "translation.suspect_retranscribe_model_path, transcription.model_path, "
            "transcription.model/model_dir, and transcription.settings.model_path/model/model_dir"
        )
        audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return audit

    logging.info(
        "Running selective retranscription on %d high-priority suspect subtitle(s).",
        len(selected),
    )
    with tempfile.TemporaryDirectory(prefix="yaast_suspect_asr_") as tmpdir:
        tmp = Path(tmpdir)
        for item in selected:
            segment: SourceSegment = item["segment"]
            index = segments.index(segment)
            center_start = max(0.0, segment.start - padding)
            center_end = segment.end + padding
            if center_end - center_start > max_window:
                midpoint = (center_start + center_end) / 2.0
                center_start = max(0.0, midpoint - max_window / 2.0)
                center_end = center_start + max_window
            wav_path = tmp / f"suspect_{segment.id}.wav"
            window_audit: dict[str, Any] = {
                "id": segment.id,
                "source_text": segment.source_text,
                "current_translation": translations.get(segment.id, ""),
                "priority": int(item.get("priority", 0)),
                "flags": list(item.get("flags", [])),
                "window_start": round(center_start, 3),
                "window_end": round(center_end, 3),
                "candidates": [],
                "status": "started",
            }
            try:
                _extract_suspect_audio_window(
                    source_media,
                    wav_path,
                    center_start,
                    center_end,
                    transcription_settings,
                    settings,
                )
                context_prompt = _source_context_prompt(segments, index)
                asr_candidates = _transcribe_audio_window_candidates(
                    wav_path,
                    segment,
                    context_prompt,
                    payload,
                    settings,
                )
                _attach_alternate_asr_candidates(segment, asr_candidates, center_start, center_end)
                window_audit["candidates"] = asr_candidates
                window_audit["status"] = "ok" if asr_candidates else "no_candidates"
                audit["processed_count"] += 1
                if asr_candidates:
                    audit["changed_hint_count"] += 1
            except Exception as exc:
                message = f"subtitle {segment.id}: {exc}"
                logging.warning("Selective retranscription failed for %s", message)
                window_audit["status"] = "error"
                window_audit["error"] = str(exc)
                audit["errors"].append(message)
            audit["windows"].append(window_audit)

    audit["completed_utc"] = datetime.now(timezone.utc).isoformat()
    audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return audit



# ---------------------------------------------------------------------------
# Plausible ASR alternative generation for high-priority suspect lines
# ---------------------------------------------------------------------------


def _plausible_asr_alternative_candidates(
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    settings: Mapping[str, Any],
    target_language: str,
) -> list[dict[str, Any]]:
    if not bool(settings.get("suspect_alternative_generation", True)):
        return []
    base_candidates = _suspect_retry_candidates(segments, translations, settings, target_language)
    min_priority = _safe_int(
        settings.get("suspect_alternative_min_priority", settings.get("suspect_retry_force_priority", 10)),
        10,
    )
    max_lines = max(0, _safe_int(settings.get("suspect_alternative_max_lines", 8), 8))
    if max_lines <= 0:
        return []
    result: list[dict[str, Any]] = []
    for item in base_candidates:
        segment = item["segment"]
        priority = int(item.get("priority", 0))
        flags = list(item.get("flags", []))
        current = _clean_text(translations.get(segment.id, ""))
        # This pass is for source-level uncertainty, not ordinary style cleanup.
        has_source_reason = bool(segment.asr_hints) or any(
            phrase in " ".join(flags).casefold()
            for phrase in ("asr", "artifact", "bizarre", "low-confidence", "known awkward")
        ) or any(
            phrase in (segment.source_text or "")
            for phrase in ("肉奴隷", "癒やしい奴隷", "魔女を狩る選手", "獣打ち", "特許証")
        ) or any(
            phrase in current.casefold()
            for phrase in ("meat slave", "healing slave", "witch hunters", "zero mercenaries")
        )
        if priority >= min_priority and has_source_reason:
            result.append(item)
    result.sort(key=lambda item: (-int(item.get("priority", 0)), int(item["segment"].id)))
    return result[:max_lines]


def _plausible_asr_alternative_system_prompt(
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
) -> str:
    notes = str(settings.get("suspect_alternative_notes", "")).strip()
    max_alts = max(1, _safe_int(settings.get("suspect_alternative_per_line", 4), 4))
    prompt = f"""You are an ASR hypothesis analyst for subtitle translation.
You will receive high-priority suspect {source_language} subtitle lines. The current transcription may contain a homophone error, wrong kanji/characters, or a short misrecognized phrase.

Task:
For each TARGET_ENTRY, propose up to {max_alts} plausible alternate {source_language} source readings that are BOTH:
1. phonetically plausible from the original source text, and
2. contextually plausible given nearby dialogue and the current {target_language} translation.

This is not a translation task. Output source-language alternatives only.

Rules:
1. Return exactly one result for every target ID.
2. Include an empty alternatives list if no safer source-level alternative is justified.
3. Do not invent plot details or rewrite a whole scene.
4. Prefer minimal source changes: one word, one short phrase, or alternate kanji/kana when possible.
5. A low-confidence ASR word is a strong clue, but not proof.
6. If the current source produces bizarre literal English and the surrounding context strongly supports an adult joke, insult, title, or idiom, include the plausible alternative even if it is mature. This is fictional dialogue; do not sanitize.
7. Every alternative must include source_text, reason, confidence, and whether it is a direct phonetic/kanji alternative.
8. Output one JSON object only, with this exact shape:
{{"results":[{{"id":123,"alternatives":[{{"source_text":"...","reason":"...","confidence":0.73,"phonetic":true}}]}}]}}
Do not use Markdown or code fences.
"""
    if source_language.casefold().startswith("ja") or "japanese" in source_language.casefold():
        prompt += """

Japanese-specific guidance:
- Consider kana/kanji substitutions and close-sounding phrases, not English meanings.
- Do not assume Whisper's kanji choice is correct when a low-confidence word creates absurd English.
- Example only: if a line like 肉奴隷だ appears in an adult/servitude joke context, 性奴隷だ may be a plausible hypothesis because it fits the following lines about master/night service. Do not apply mechanically; judge context.
- 癒やしい and 卑しい can be confused semantically in translation context; consider whether the source is a likely wrong-kanji/wrong-word ASR result.
"""
    if notes:
        prompt += "\nAdditional project instructions:\n" + notes + "\n"
    if bool(settings.get("disable_thinking", True)):
        prompt += "\n/no_think"
    return prompt.strip()


def _plausible_asr_alternative_user_prompt(
    previous: Sequence[SourceSegment],
    targets: Sequence[tuple[SourceSegment, Sequence[str]]],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
) -> str:
    return (
        "PREVIOUS_CONTEXT:\n"
        + _suspect_retry_context_entries(previous, translations)
        + "\n\nTARGET_ENTRIES:\n"
        + _suspect_retry_json_entries(targets, translations)
        + "\n\nFor each TARGET_ENTRY, explicitly consider whether the current translation is only a literal gloss rather than a natural subtitle for this scene. If you revise, keep the subtitle concise. If you keep, explain why no safer natural revision is justified.\n"
        + "\n\nFOLLOWING_CONTEXT:\n"
        + _suspect_retry_context_entries(following, translations)
    )


def _plausible_asr_alternative_request_settings(
    settings: Mapping[str, Any],
    targets: Sequence[SourceSegment],
) -> dict[str, Any]:
    result = _request_settings(settings, targets)
    result["temperature"] = float(settings.get("suspect_alternative_temperature", 0.2))
    result["top_p"] = float(settings.get("suspect_alternative_top_p", settings.get("top_p", 0.9)))
    result["top_k"] = _safe_int(settings.get("suspect_alternative_top_k", settings.get("top_k", 40)), 40)
    result["repeat_penalty"] = float(
        settings.get("suspect_alternative_repeat_penalty", settings.get("repeat_penalty", 1.05))
    )
    explicit = _safe_int(settings.get("suspect_alternative_max_tokens", 0), 0)
    if explicit > 0:
        result["max_tokens"] = max(192, explicit)
    else:
        result["max_tokens"] = max(_safe_int(result.get("max_tokens"), 0), 512 + 192 * max(1, len(targets)))
    return result


def _parse_plausible_asr_alternative_response(
    response_text: str,
    requested: Sequence[SourceSegment],
) -> tuple[dict[int, list[dict[str, Any]]], list[int], list[str]]:
    data = _extract_json_candidate(response_text)
    if isinstance(data, Mapping):
        raw_items = data.get("results") or data.get("alternatives") or data.get("items")
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = None
    if not isinstance(raw_items, list):
        raise TranslationError("Qwen JSON has no plausible-ASR results list.")
    expected_ids = [segment.id for segment in requested]
    expected_set = set(expected_ids)
    original_by_id = {segment.id: _clean_text(segment.source_text) for segment in requested}
    found: dict[int, list[dict[str, Any]]] = {}
    notes: list[str] = []
    max_alts = max(1, _safe_int(len(raw_items), 1))
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise TranslationError("A plausible-ASR result is not a JSON object.")
        item_id = _safe_int(raw.get("id"), -1)
        if item_id not in expected_set:
            continue
        raw_alts = raw.get("alternatives", [])
        if isinstance(raw_alts, Mapping):
            raw_alts = [raw_alts]
        if isinstance(raw_alts, str):
            raw_alts = [{"source_text": raw_alts}]
        if not isinstance(raw_alts, list):
            raw_alts = []
        cleaned_alts: list[dict[str, Any]] = []
        seen: set[str] = set()
        for alt in raw_alts:
            if isinstance(alt, str):
                alt = {"source_text": alt}
            if not isinstance(alt, Mapping):
                continue
            source_text = _clean_text(
                alt.get("source_text", alt.get("text", alt.get("source", alt.get("candidate", ""))))
            )
            if not source_text or source_text == original_by_id.get(item_id, ""):
                continue
            if source_text in seen:
                continue
            seen.add(source_text)
            conf_raw = alt.get("confidence", None)
            try:
                confidence = float(conf_raw) if conf_raw is not None else None
            except Exception:
                confidence = None
            cleaned_alts.append({
                "source_text": source_text,
                "reason": _clean_text(alt.get("reason", alt.get("rationale", ""))),
                "confidence": confidence,
                "phonetic": bool(alt.get("phonetic", alt.get("phonetically_plausible", False))),
            })
        found[item_id] = cleaned_alts
    missing = [item_id for item_id in expected_ids if item_id not in found]
    if missing:
        notes.append(f"missing IDs {missing}")
    return found, missing, notes


def _run_plausible_asr_alternative_batch(
    backend: Any,
    previous: Sequence[SourceSegment],
    targets_with_flags: Sequence[tuple[SourceSegment, Sequence[str]]],
    following: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    if not targets_with_flags:
        return {}, [], {"target_ids": [], "status": "empty", "response": ""}
    targets = [segment for segment, _flags in targets_with_flags]
    flags_by_id = {segment.id: list(flags) for segment, flags in targets_with_flags}
    system = _plausible_asr_alternative_system_prompt(source_language, target_language, settings)
    max_retries = max(1, _safe_int(settings.get("suspect_alternative_max_retries", 2), 2))
    audit_raw = bool(settings.get("suspect_alternative_audit_raw_responses", True))
    target_ids = [segment.id for segment in targets]
    last_error: Exception | None = None
    last_response = ""
    attempts: list[dict[str, Any]] = []
    for attempt in range(1, max_retries + 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _plausible_asr_alternative_user_prompt(previous, targets_with_flags, following, translations)},
        ]
        if attempt > 1:
            messages.append({"role": "user", "content": "Return only the required compact JSON object. Include every target ID exactly once."})
        try:
            response = backend.complete(
                messages,
                _plausible_asr_alternative_request_settings(settings, targets),
                json_mode=True,
            )
            last_response = response
            parsed, missing_ids, notes = _parse_plausible_asr_alternative_response(response, targets)
            if missing_ids:
                raise TranslationError("plausible-ASR missing IDs " + str(missing_ids) + (f" ({'; '.join(notes)})" if notes else ""))
            attempts.append({"attempt": attempt, "status": "parsed", "response": response[:6000] if audit_raw else ""})
            records: list[dict[str, Any]] = []
            for segment in targets:
                records.append({
                    "id": segment.id,
                    "source_text": segment.source_text,
                    "current_translation": translations.get(segment.id, ""),
                    "flags": flags_by_id.get(segment.id, []),
                    "alternatives": parsed.get(segment.id, []),
                })
            return parsed, records, {
                "target_ids": target_ids,
                "status": "ok",
                "attempt": attempt,
                "attempts": attempts,
                "response": last_response[:6000] if audit_raw else "",
            }
        except Exception as exc:
            last_error = exc
            attempts.append({"attempt": attempt, "status": "failed_parse_or_validation", "error": str(exc), "response": last_response[:6000] if audit_raw else ""})
            logging.warning(
                "Plausible-ASR alternative batch %d-%d failed on attempt %d/%d: %s",
                targets[0].id,
                targets[-1].id,
                attempt,
                max_retries,
                exc,
            )
    records = [{
        "id": segment.id,
        "source_text": segment.source_text,
        "current_translation": translations.get(segment.id, ""),
        "flags": flags_by_id.get(segment.id, []),
        "alternatives": [],
        "error": str(last_error) if last_error else "unknown plausible-ASR failure",
    } for segment in targets]
    return {}, records, {
        "target_ids": target_ids,
        "status": "failed_batch",
        "error": str(last_error) if last_error else "unknown plausible-ASR failure",
        "attempts": attempts,
        "response": last_response[:6000] if audit_raw else "",
    }


def _run_plausible_asr_alternative_pass(
    backend: Any,
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    enabled = bool(settings.get("suspect_alternative_generation", True))
    audit: dict[str, Any] = {
        "enabled": enabled,
        "completed_utc": None,
        "source_segment_count": len(segments),
        "candidate_count": 0,
        "changed_hint_count": 0,
        "records": [],
        "model_responses": [],
        "elapsed_seconds": 0.0,
    }
    if not enabled:
        return audit
    candidates = _plausible_asr_alternative_candidates(segments, translations, settings, target_language)
    audit["candidate_count"] = len(candidates)
    audit["candidates"] = [
        {"id": int(item["segment"].id), "flags": list(item["flags"]), "priority": int(item["priority"])}
        for item in candidates
    ]
    if not candidates:
        return audit
    started = time.monotonic()
    batch_size = max(1, _safe_int(settings.get("suspect_alternative_batch_size", 4), 4))
    context_before = max(0, _safe_int(settings.get("suspect_alternative_context_before", settings.get("suspect_retry_context_before", 8)), 8))
    context_after = max(0, _safe_int(settings.get("suspect_alternative_context_after", settings.get("suspect_retry_context_after", 8)), 8))
    by_index = {int(item["index"]): item for item in candidates}
    selected_indices = sorted(by_index)
    all_records: list[dict[str, Any]] = []
    all_responses: list[dict[str, Any]] = []
    changed_hint_count = 0
    logging.info("Running plausible-ASR alternative generation on %d subtitle(s).", len(candidates))
    for group_start in range(0, len(selected_indices), batch_size):
        group_indices = selected_indices[group_start : group_start + batch_size]
        first_index = group_indices[0]
        last_index = group_indices[-1]
        previous = segments[max(0, first_index - context_before) : first_index]
        following = segments[last_index + 1 : last_index + 1 + context_after]
        targets_with_flags = [(by_index[index]["segment"], by_index[index]["flags"]) for index in group_indices]
        parsed, records, response = _run_plausible_asr_alternative_batch(
            backend,
            previous,
            targets_with_flags,
            following,
            translations,
            source_language,
            target_language,
            settings,
        )
        all_records.extend(records)
        all_responses.append(response)
        for segment, _flags in targets_with_flags:
            alts = parsed.get(segment.id, [])
            if not alts:
                continue
            if segment.asr_hints is None:
                segment.asr_hints = {}
            existing = segment.asr_hints.get("plausible_asr_alternatives")
            if not isinstance(existing, list):
                existing = []
            seen = {_clean_text(item.get("source_text", "")) for item in existing if isinstance(item, Mapping)}
            additions = []
            for alt in alts:
                alt_text = _clean_text(alt.get("source_text", ""))
                if alt_text and alt_text not in seen:
                    additions.append(dict(alt))
                    seen.add(alt_text)
            if additions:
                segment.asr_hints["plausible_asr_alternatives"] = list(existing) + additions
                changed_hint_count += 1
    elapsed = time.monotonic() - started
    audit.update({
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "changed_hint_count": changed_hint_count,
        "records": all_records,
        "model_responses": all_responses,
        "elapsed_seconds": round(elapsed, 3),
        "batch_size": batch_size,
        "context_before": context_before,
        "context_after": context_after,
    })
    logging.info(
        "Plausible-ASR alternative generation completed with %d subtitle(s) receiving alternatives in %.1f seconds.",
        changed_hint_count,
        elapsed,
    )
    return audit

def _run_suspect_retry_pass(
    backend: Any,
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    source_language: str,
    target_language: str,
    settings: Mapping[str, Any],
    glossary_text: str,
) -> tuple[dict[int, str], dict[str, Any]]:
    enabled = bool(settings.get("suspect_retry", True))
    audit: dict[str, Any] = {
        "enabled": enabled,
        "completed_utc": None,
        "source_segment_count": len(segments),
        "candidate_count": 0,
        "changed_count": 0,
        "changes": [],
        "rejected_count": 0,
        "rejected": [],
        "unchanged_count": 0,
        "unchanged": [],
        "model_responses": [],
        "elapsed_seconds": 0.0,
    }
    if not enabled:
        return dict(translations), audit

    candidates = _suspect_retry_candidates(segments, translations, settings, target_language)
    audit["candidate_count"] = len(candidates)
    audit["candidates"] = [
        {"id": int(item["segment"].id), "flags": list(item["flags"]), "priority": int(item["priority"])}
        for item in candidates
    ]
    if not candidates:
        return dict(translations), audit

    started = time.monotonic()
    retry_batch_size = max(1, _safe_int(settings.get("suspect_retry_batch_size", 6), 6))
    context_before = max(0, _safe_int(settings.get("suspect_retry_context_before", settings.get("context_before", 8)), 8))
    context_after = max(0, _safe_int(settings.get("suspect_retry_context_after", settings.get("context_after", 6)), 6))
    fail_open = bool(settings.get("suspect_retry_fail_open", True))
    improved = dict(translations)
    all_changes: list[dict[str, Any]] = []
    all_rejected: list[dict[str, Any]] = []
    all_unchanged: list[dict[str, Any]] = []
    all_model_responses: list[dict[str, Any]] = []

    logging.info(
        "Running suspect-line retry on %d subtitle(s) in batches of %d.",
        len(candidates),
        retry_batch_size,
    )
    try:
        by_index = {int(item["index"]): item for item in candidates}
        selected_indices = sorted(by_index)
        for group_start in range(0, len(selected_indices), retry_batch_size):
            group_indices = selected_indices[group_start : group_start + retry_batch_size]
            first_index = group_indices[0]
            last_index = group_indices[-1]
            previous = segments[max(0, first_index - context_before) : first_index]
            following = segments[last_index + 1 : last_index + 1 + context_after]
            targets_with_flags = [
                (by_index[index]["segment"], by_index[index]["flags"])
                for index in group_indices
            ]
            revised, changes, rejected, unchanged, model_response = _run_suspect_retry_batch(
                backend,
                previous,
                targets_with_flags,
                following,
                improved,
                source_language,
                target_language,
                settings,
                glossary_text,
            )
            fallback_single = bool(settings.get("suspect_retry_single_line_fallback", True))
            if model_response.get("status") == "failed_batch" and fallback_single and len(targets_with_flags) > 1:
                all_model_responses.append({**model_response, "fallback": "single_line"})
                logging.info(
                    "Suspect retry batch %d-%d failed; falling back to single-line retry for %d target(s).",
                    targets_with_flags[0][0].id,
                    targets_with_flags[-1][0].id,
                    len(targets_with_flags),
                )
                for single_segment, single_flags in targets_with_flags:
                    single_index = segments.index(single_segment)
                    single_previous = segments[max(0, single_index - context_before) : single_index]
                    single_following = segments[single_index + 1 : single_index + 1 + context_after]
                    single_revised, single_changes, single_rejected, single_unchanged, single_response = _run_suspect_retry_batch(
                        backend,
                        single_previous,
                        [(single_segment, single_flags)],
                        single_following,
                        improved,
                        source_language,
                        target_language,
                        settings,
                        glossary_text,
                    )
                    improved.update(single_revised)
                    all_changes.extend(single_changes)
                    all_rejected.extend(single_rejected)
                    all_unchanged.extend(single_unchanged)
                    all_model_responses.append({**single_response, "fallback_parent_ids": model_response.get("target_ids", [])})
            else:
                improved.update(revised)
                all_changes.extend(changes)
                all_rejected.extend(rejected)
                all_unchanged.extend(unchanged)
                all_model_responses.append(model_response)
    except Exception as exc:
        if fail_open:
            logging.warning(
                "Suspect-line retry failed; keeping prior translations: %s",
                exc,
            )
            audit["error"] = str(exc)
            audit["elapsed_seconds"] = round(time.monotonic() - started, 3)
            return dict(translations), audit
        raise

    elapsed = time.monotonic() - started
    audit.update(
        {
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "changed_count": len(all_changes),
            "changes": all_changes,
            "rejected_count": len(all_rejected),
            "rejected": all_rejected,
            "unchanged_count": len(all_unchanged),
            "unchanged": all_unchanged,
            "model_responses": all_model_responses,
            "elapsed_seconds": round(elapsed, 3),
            "batch_size": retry_batch_size,
            "context_before": context_before,
            "context_after": context_after,
        }
    )
    logging.info(
        "Suspect-line retry completed with %d changed subtitle(s) from %d candidate(s) in %.1f seconds.",
        len(all_changes),
        len(candidates),
        elapsed,
    )
    return improved, audit


# ---------------------------------------------------------------------------
# Subtitle formatting and post-translation resegmentation
# ---------------------------------------------------------------------------


def _split_words_for_wrapping(text: str) -> list[str]:
    # English and most target languages use spaces. Preserve explicit hard line breaks
    # as spaces because SmartSub controls final line wrapping itself.
    return re.findall(r"\S+", text.replace("\n", " "))


def _line_cost(lines: Sequence[str], max_chars: int, max_lines: int) -> float:
    if not lines or len(lines) > max_lines:
        return float("inf")
    lengths = [len(line) for line in lines]
    if any(length > max_chars for length in lengths):
        return float("inf")
    imbalance = max(lengths) - min(lengths) if len(lengths) > 1 else 0
    ragged = sum((max_chars - length) ** 2 for length in lengths)
    punctuation_bonus = 0.0
    for line in lines[:-1]:
        if re.search(r"[,;:!?—–-][\"'”’]?$", line):
            punctuation_bonus -= 8.0
    return imbalance * 2.0 + ragged * 0.03 + punctuation_bonus


def _balanced_wrap(text: str, max_chars: int, max_lines: int) -> str | None:
    words = _split_words_for_wrapping(text)
    if not words:
        return ""
    if max_lines <= 1:
        line = " ".join(words)
        return line if len(line) <= max_chars else None

    # Dynamic programming over every possible line break. Subtitle entries are short,
    # so exhaustive break evaluation is inexpensive and produces better balance than
    # textwrap's greedy algorithm.
    best: tuple[float, list[str]] | None = None

    def visit(start: int, lines: list[str]) -> None:
        nonlocal best
        if start == len(words):
            cost = _line_cost(lines, max_chars, max_lines)
            if best is None or cost < best[0]:
                best = (cost, list(lines))
            return
        if len(lines) >= max_lines:
            return

        current: list[str] = []
        for end in range(start, len(words)):
            current.append(words[end])
            line = " ".join(current)
            if len(line) > max_chars:
                break
            visit(end + 1, lines + [line])

    visit(0, [])
    return "\n".join(best[1]) if best else None


def _sentence_units(text: str) -> list[str]:
    """Split translated text at strong sentence endings without losing punctuation."""
    text = _clean_text(text).replace("\n", " ")
    if not text:
        return []

    # A sentence boundary requires terminal punctuation followed by whitespace and
    # a plausible next token. Ellipses are preserved as endings as well.
    parts = re.split(r'(?<=[.!?…])(?:["\'”’])?\s+(?=[A-Z0-9“"\'])', text)
    return [part.strip() for part in parts if part.strip()]


def _soft_split_points(text: str) -> list[int]:
    """Return clause/word boundaries ranked implicitly by their location."""
    points: list[int] = []
    for match in re.finditer(r"(?<=[,;:—–-])\s+|\s+", text):
        points.append(match.end())
    return points


def _choose_balanced_split(text: str, limit: int, min_fragment: int) -> int | None:
    """Choose a natural split near the midpoint while avoiding tiny fragments."""
    points = _soft_split_points(text)
    if not points:
        return None

    low = min_fragment
    high = len(text) - min_fragment
    viable = [point for point in points if low <= point <= high]
    if not viable:
        return None

    # Prefer a split near the smaller of the visual midpoint or configured limit.
    target = min(limit, max(min_fragment, len(text) // 2))
    return min(viable, key=lambda point: (abs(point - target), -point))


def _split_long_sentence(sentence: str, max_total: int) -> list[str]:
    """Split one oversized sentence at balanced clause/word boundaries."""
    sentence = sentence.strip()
    if len(sentence) <= max_total:
        return [sentence]

    min_fragment = max(12, min(28, int(max_total * 0.32)))
    chunks: list[str] = []
    remaining = sentence

    while len(remaining) > max_total:
        # Consider a window slightly beyond the nominal limit so a nearby comma or
        # phrase boundary can be selected instead of cutting at an arbitrary word.
        window_end = min(len(remaining), max_total + max(10, max_total // 5))
        window = remaining[:window_end]
        split_at = _choose_balanced_split(window, max_total, min_fragment)

        if split_at is None:
            points = [point for point in _soft_split_points(remaining) if point <= max_total]
            split_at = max(points) if points else max_total

        chunk = remaining[:split_at].strip()
        tail = remaining[split_at:].strip()

        # Do not create a tiny tail. Move the split earlier when possible.
        if tail and len(tail) < min_fragment:
            earlier = [
                point for point in _soft_split_points(remaining)
                if min_fragment <= point < split_at and len(remaining) - point >= min_fragment
            ]
            if earlier:
                split_at = max(earlier)
                chunk = remaining[:split_at].strip()
                tail = remaining[split_at:].strip()

        if not chunk or chunk == remaining:
            break
        chunks.append(chunk)
        remaining = tail

    if remaining:
        chunks.append(remaining)

    # Final safety: fold a very short orphan into the previous chunk and rebalance.
    if len(chunks) >= 2 and len(chunks[-1]) < min_fragment:
        combined = f"{chunks[-2]} {chunks[-1]}".strip()
        split_at = _choose_balanced_split(combined, max_total, min_fragment)
        if split_at is not None:
            chunks[-2] = combined[:split_at].strip()
            chunks[-1] = combined[split_at:].strip()
        else:
            chunks[-2] = combined
            chunks.pop()

    return chunks


def _split_text_into_chunks(text: str, max_total: int) -> list[str]:
    """Create subtitle chunks while preserving whole sentence boundaries first."""
    text = _clean_text(text).replace("\n", " ")
    if len(text) <= max_total:
        return [text]

    sentences = _sentence_units(text)
    if not sentences:
        return _split_long_sentence(text, max_total)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence_chunks = _split_long_sentence(sentence, max_total)
        for part in sentence_chunks:
            candidate = f"{current} {part}".strip() if current else part
            if current and len(candidate) > max_total:
                chunks.append(current)
                current = part
            else:
                current = candidate
    if current:
        chunks.append(current)

    return chunks or [text]

def _allocate_times(
    start: float,
    end: float,
    chunks: Sequence[str],
    min_gap: float,
    min_duration: float,
) -> list[tuple[float, float]]:
    if len(chunks) == 1:
        return [(start, end)]

    total_duration = max(0.1, end - start)
    available = max(0.1, total_duration - min_gap * (len(chunks) - 1))
    weights = [max(1, _visible_length(chunk)) for chunk in chunks]
    weight_total = sum(weights)
    durations = [available * weight / weight_total for weight in weights]

    # Respect minimum duration only when the original timing can accommodate it.
    if available >= min_duration * len(chunks):
        deficient = [index for index, duration in enumerate(durations) if duration < min_duration]
        for index in deficient:
            needed = min_duration - durations[index]
            donors = [
                donor for donor in range(len(durations))
                if donor != index and durations[donor] > min_duration
            ]
            for donor in sorted(donors, key=lambda i: durations[i], reverse=True):
                transferable = min(needed, durations[donor] - min_duration)
                durations[donor] -= transferable
                durations[index] += transferable
                needed -= transferable
                if needed <= 1e-6:
                    break

    result: list[tuple[float, float]] = []
    cursor = start
    for index, duration in enumerate(durations):
        cue_end = end if index == len(durations) - 1 else cursor + duration
        result.append((round(cursor, 3), round(cue_end, 3)))
        cursor = cue_end + min_gap
    # Rounding and gaps can push the final cue slightly. Pin it to the source end.
    last_start, _ = result[-1]
    result[-1] = (min(last_start, end - 0.05), round(end, 3))
    return result


def _format_translations(
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    subtitle_settings: Mapping[str, Any],
) -> list[OutputCue]:
    max_lines = max(1, _safe_int(subtitle_settings.get("max_lines"), 2))
    max_chars_line = max(10, _safe_int(subtitle_settings.get("max_chars_per_line"), 42))
    configured_total = max(10, _safe_int(subtitle_settings.get("max_chars_total"), 84))
    max_total = min(configured_total, max_lines * max_chars_line)
    max_cps = max(1.0, float(subtitle_settings.get("max_chars_per_second", 20.0)))
    min_duration = max(0.1, float(subtitle_settings.get("min_duration", 1.0)))
    min_gap = max(0.0, float(subtitle_settings.get("min_gap", 0.08)))
    allow_split = bool(subtitle_settings.get("allow_post_translation_resegment", True))

    cues: list[OutputCue] = []
    cue_id = 1
    for segment in segments:
        text = _clean_text(translations[segment.id])
        duration = max(0.1, segment.end - segment.start)
        cps_limit = max(1, int(duration * max_cps))
        exceeds_character_limit = len(text) > max_total
        exceeds_reading_speed = _visible_length(text) > cps_limit

        # Character capacity is a hard display constraint. Reading speed is advisory:
        # splitting a complete sentence without word-level target timings often creates
        # worse subtitles, including tiny trailing cues. The processor already supplies
        # sentence-aware source units, so only split here when the rendered text cannot
        # fit within the configured line capacity.
        if allow_split and exceeds_character_limit:
            chunks = _split_text_into_chunks(text, max_total)
        else:
            chunks = [text]
            if exceeds_reading_speed:
                logging.debug(
                    "Keeping source ID %s as one complete cue despite %.1f CPS to preserve sentence integrity.",
                    segment.id,
                    _visible_length(text) / duration,
                )

        # Never create cue fragments when the source timing cannot provide each chunk
        # with a minimally usable display duration.
        required = min_duration * len(chunks) + min_gap * max(0, len(chunks) - 1)
        if len(chunks) > 1 and duration < required:
            logging.warning(
                "Keeping source ID %s unsplit because %.2fs cannot safely hold %d cue fragments.",
                segment.id,
                duration,
                len(chunks),
            )
            chunks = [text]

        timings = _allocate_times(
            segment.start,
            segment.end,
            chunks,
            min_gap=min_gap,
            min_duration=min_duration,
        )

        for chunk, (start, end) in zip(chunks, timings):
            wrapped = _balanced_wrap(chunk, max_chars_line, max_lines)
            if wrapped is None:
                # Last-resort wrapping avoids losing text. It can exceed max_lines when
                # splitting is disabled or a single token exceeds the line length.
                wrapped = "\n".join(
                    textwrap.wrap(
                        chunk,
                        width=max_chars_line,
                        break_long_words=True,
                        break_on_hyphens=False,
                    )
                )
            cues.append(
                OutputCue(
                    id=cue_id,
                    source_id=segment.id,
                    start=start,
                    end=end,
                    text=wrapped,
                )
            )
            cue_id += 1
    return cues


# ---------------------------------------------------------------------------
# SRT and JSON output
# ---------------------------------------------------------------------------


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _render_srt(cues: Sequence[OutputCue]) -> str:
    blocks: list[str] = []
    for cue in cues:
        blocks.append(
            f"{cue.id}\n"
            f"{_srt_timestamp(cue.start)} --> {_srt_timestamp(cue.end)}\n"
            f"{cue.text}\n"
        )
    return "\n".join(blocks)


def _update_payload(
    payload: dict[str, Any],
    segments: Sequence[SourceSegment],
    translations: Mapping[int, str],
    cues: Sequence[OutputCue],
    model_path: Path,
    source_language: str,
    target_language: str,
    translation_settings: Mapping[str, Any],
    subtitle_settings: Mapping[str, Any],
    elapsed_seconds: float,
    quality_audit: Mapping[str, Any] | None = None,
    native_cleanup_audit: Mapping[str, Any] | None = None,
    suspect_retry_audit: Mapping[str, Any] | None = None,
    selective_retranscribe_audit: Mapping[str, Any] | None = None,
    plausible_asr_alternative_audit: Mapping[str, Any] | None = None,
) -> None:
    subtitles = payload.setdefault("subtitles", {})
    raw_segments = subtitles.get("segments", []) if isinstance(subtitles, Mapping) else []
    if isinstance(raw_segments, list):
        by_id = {segment.id: translations[segment.id] for segment in segments}
        for raw in raw_segments:
            if isinstance(raw, dict):
                item_id = _safe_int(raw.get("id"), -1)
                if item_id in by_id:
                    raw["translated_text"] = by_id[item_id]

    payload["translation"] = {
        "schema_version": TRANSLATION_SCHEMA_VERSION,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "engine": "llama-cpp-python",
        "model_path": str(model_path),
        "model_filename": model_path.name,
        "source_language": source_language,
        "target_language": target_language,
        "settings": dict(translation_settings),
        "subtitle_settings": dict(subtitle_settings),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "source_segment_count": len(segments),
        "output_cue_count": len(cues),
        "translations": [
            {
                "id": segment.id,
                "source_text": segment.source_text,
                "translated_text": translations[segment.id],
            }
            for segment in segments
        ],
        "output_cues": [
            {
                "id": cue.id,
                "source_id": cue.source_id,
                "start": cue.start,
                "end": cue.end,
                "text": cue.text,
            }
            for cue in cues
        ],
        "native_cleanup": dict(native_cleanup_audit or {"enabled": False}),
        "quality_pass": dict(quality_audit or {"enabled": False}),
        "selective_retranscription": dict(selective_retranscribe_audit or {"enabled": False}),
        "plausible_asr_alternatives": dict(plausible_asr_alternative_audit or {"enabled": False}),
        "suspect_retry": dict(suspect_retry_audit or {"enabled": False}),
    }


# ---------------------------------------------------------------------------
# Public SmartSub interface
# ---------------------------------------------------------------------------


def translate_subtitles(
    json_path: Path,
    srt_path: Path,
    model_path: Path,
    settings: dict[str, Any],
) -> Path:
    """Translate one SmartSub transcript JSON and write a translated SRT."""
    started = time.monotonic()
    json_path = _path(json_path)
    srt_path = _path(srt_path)
    model_path = _path(model_path)

    if not model_path.is_file():
        raise TranslationError(f"Qwen GGUF model does not exist: {model_path}")

    translation_settings = settings.get("translation", {})
    subtitle_settings = settings.get("subtitles", {})
    if not isinstance(translation_settings, Mapping) or not isinstance(
        subtitle_settings, Mapping
    ):
        raise TranslationError("Invalid translation settings received from yaast.py")

    payload = _read_json(json_path)
    schema = str(payload.get("schema", ""))
    if schema and schema != "smartsub-transcript":
        raise TranslationError(f"Unsupported transcript schema: {schema}")

    segments = _load_source_segments(payload, translation_settings)
    source_language = _detect_source_language(payload, translation_settings)
    target_language = str(
        translation_settings.get("target_language", "English")
    ).strip() or "English"
    glossary = _load_glossary(translation_settings.get("glossary_file", ""))
    glossary_text = _format_glossary(glossary)

    batch_size = max(1, _safe_int(translation_settings.get("batch_size"), 24))
    if bool(translation_settings.get("alignment_guard", True)):
        alignment_batch_cap = max(1, _safe_int(translation_settings.get("alignment_guard_batch_size"), 12))
        if batch_size > alignment_batch_cap:
            logging.info(
                "Alignment guard enabled: capping first-pass translation batch size from %d to %d. "
                "Set translation.alignment_guard=false to disable or alignment_guard_batch_size to tune.",
                batch_size,
                alignment_batch_cap,
            )
            batch_size = alignment_batch_cap
    context_before = max(0, _safe_int(translation_settings.get("context_before"), 8))
    context_after = max(0, _safe_int(translation_settings.get("context_after"), 4))

    parallel_batches = max(1, _safe_int(translation_settings.get("parallel_batches"), 1))
    logging.info("translate.py build: %s", TRANSLATE_BUILD)
    hinted_count = sum(1 for segment in segments if segment.asr_hints)
    if hinted_count:
        logging.info(
            "ASR confidence hints attached to %d/%d source subtitle(s).",
            hinted_count,
            len(segments),
        )
    logging.info(
        "Translating %d source subtitles from %s to %s in batches of %d "
        "with up to %d concurrent request(s).",
        len(segments),
        source_language,
        target_language,
        batch_size,
        parallel_batches,
    )

    server_executable = _find_llama_server(translation_settings) if parallel_batches > 1 else None
    if parallel_batches > 1 and server_executable is None:
        logging.warning(
            "parallel_batches=%d was requested, but llama-server was not found. "
            "Place llama-server.exe in the YAAST utils directory or on PATH. "
            "Falling back to sequential in-process translation.",
            parallel_batches,
        )
        parallel_batches = 1

    backend: Any
    if parallel_batches > 1 and server_executable is not None:
        backend = _LlamaServerBackend(
            server_executable, model_path, translation_settings, parallel_batches
        )
    else:
        backend = _InProcessBackend(model_path, translation_settings)

    native_cleanup_audit: dict[str, Any] = {"enabled": False}
    try:
        segments, native_cleanup_audit = _run_native_cleanup_pass(
            backend,
            segments,
            source_language,
            translation_settings,
            glossary_text,
        )
    except Exception:
        # Non fail-open errors are intentionally fatal, but keep the variable defined
        # for the final payload when callers catch and inspect exceptions.
        raise

    batch_jobs: list[tuple[int, list[SourceSegment], list[SourceSegment], list[SourceSegment]]] = []
    for batch_number, start in enumerate(range(0, len(segments), batch_size), start=1):
        targets = segments[start : start + batch_size]
        previous = segments[max(0, start - context_before) : start]
        end = start + len(targets)
        following = segments[end : end + context_after]
        batch_jobs.append((batch_number, previous, targets, following))

    translations: dict[int, str] = {}

    def run_job(job: tuple[int, list[SourceSegment], list[SourceSegment], list[SourceSegment]]) -> tuple[int, dict[int, str]]:
        batch_number, previous, targets, following = job
        logging.info(
            "Translation batch %d/%d: source IDs %d-%d",
            batch_number,
            len(batch_jobs),
            targets[0].id,
            targets[-1].id,
        )
        result = _translate_batch(
            backend,
            previous,
            targets,
            following,
            source_language,
            target_language,
            translation_settings,
            glossary_text,
        )
        return batch_number, result

    quality_audit: dict[str, Any] = {"enabled": False}
    selective_retranscribe_audit: dict[str, Any] = {"enabled": False}
    plausible_asr_alternative_audit: dict[str, Any] = {"enabled": False}
    suspect_retry_audit: dict[str, Any] = {"enabled": False}
    backend_closed_for_retranscribe = False
    try:
        if parallel_batches > 1 and backend.supports_parallel:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=parallel_batches,
                thread_name_prefix="yaast-translate",
            ) as executor:
                futures = {executor.submit(run_job, job): job[0] for job in batch_jobs}
                for future in concurrent.futures.as_completed(futures):
                    batch_number, result = future.result()
                    translations.update(result)
                    logging.info(
                        "Completed translation batch %d/%d.",
                        batch_number,
                        len(batch_jobs),
                    )
        else:
            for job in batch_jobs:
                _, result = run_job(job)
                translations.update(result)

        missing = [segment.id for segment in segments if segment.id not in translations]
        if missing:
            raise TranslationError(f"Translation ended with missing subtitle IDs: {missing}")

        translations, quality_audit = _run_quality_pass(
            backend,
            segments,
            translations,
            source_language,
            target_language,
            translation_settings,
            glossary_text,
        )

        # Selective retranscription can briefly load Whisper again. Close Qwen first
        # to reduce GPU/VRAM pressure, then reopen it for the suspect retry pass.
        try:
            backend.close()
            backend_closed_for_retranscribe = True
        except Exception as exc:
            logging.debug("Qwen backend cleanup before selective retranscription failed: %s", exc)

        selective_retranscribe_audit = _run_selective_retranscription_pass(
            payload,
            segments,
            translations,
            translation_settings,
            target_language,
        )

        if parallel_batches > 1 and server_executable is not None:
            backend = _LlamaServerBackend(
                server_executable, model_path, translation_settings, parallel_batches
            )
        else:
            backend = _InProcessBackend(model_path, translation_settings)
        backend_closed_for_retranscribe = False

        plausible_asr_alternative_audit = _run_plausible_asr_alternative_pass(
            backend,
            segments,
            translations,
            source_language,
            target_language,
            translation_settings,
        )

        translations, suspect_retry_audit = _run_suspect_retry_pass(
            backend,
            segments,
            translations,
            source_language,
            target_language,
            translation_settings,
            glossary_text,
        )
    finally:
        if not backend_closed_for_retranscribe:
            try:
                backend.close()
            except Exception as exc:
                logging.debug("Qwen backend cleanup failed: %s", exc)

    missing = [segment.id for segment in segments if segment.id not in translations]
    if missing:
        raise TranslationError(f"Translation ended with missing subtitle IDs: {missing}")

    cues = _format_translations(segments, translations, subtitle_settings)
    if not cues:
        raise TranslationError("Translation produced no subtitle cues.")

    encoding = str(subtitle_settings.get("encoding", "utf-8-sig"))
    _atomic_write_text(srt_path, _render_srt(cues), encoding)

    elapsed = time.monotonic() - started
    _update_payload(
        payload,
        segments,
        translations,
        cues,
        model_path,
        source_language,
        target_language,
        translation_settings,
        subtitle_settings,
        elapsed,
        quality_audit,
        native_cleanup_audit,
        suspect_retry_audit,
        selective_retranscribe_audit,
        plausible_asr_alternative_audit,
    )
    _atomic_write_json(json_path, payload)

    logging.info(
        "Wrote translated SRT with %d cues in %.1f seconds: %s",
        len(cues),
        elapsed,
        srt_path,
    )
    return srt_path


if __name__ == "__main__":
    raise SystemExit(
        "translate.py is a SmartSub module. Run yaast.py rather than this file directly."
    )
