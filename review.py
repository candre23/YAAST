#!/usr/bin/env python3
"""
SmartSub conservative translation-review stage.

This module runs after translate.py and before muxing. It:
- reads a translated SmartSub JSON file
- asks the same local Qwen GGUF model to identify recurring proper names and terms
- reviews source/translation pairs in overlapping batches
- deterministically applies high-confidence target-language glossary variants while preserving honorifics/titles
- accepts only explicit, high-confidence, targeted model patches
- preserves subtitle IDs, source text, speaker labels, timings, and cue structure
- regenerates the translated SRT through translate.py's sentence-safe formatter
- writes a detailed review audit JSON

It intentionally does not perform general stylistic rewriting.

Public SmartSub interface:
    review_subtitles(json_path, srt_path, model_path, settings) -> Path
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REVIEW_SCHEMA_VERSION = 1
REVIEW_BUILD = "0.4.0-honorific-safe-review-retry-2026-07-03"


class ReviewError(RuntimeError):
    """Raised when the review stage cannot complete safely."""


@dataclass(frozen=True)
class ReviewEntry:
    id: int
    start: float
    end: float
    speaker: str
    source: str
    translation: str


@dataclass(frozen=True)
class ReviewPatch:
    id: int
    original: str
    replacement: str
    reason: str
    confidence: float


def _path(value: str | os.PathLike[str]) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _clean_text(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _atomic_write_text(path: Path, text: str, encoding: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding=encoding, newline="\n")
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReviewError(f"Translated transcript JSON does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReviewError(
            f"Invalid transcript JSON at line {exc.lineno}, column {exc.colno}: {path}"
        ) from exc
    except OSError as exc:
        raise ReviewError(f"Could not read transcript JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReviewError("Transcript JSON must contain a top-level object.")
    return payload


def _load_translate_module():
    script_dir = Path(__file__).resolve().parent
    candidates = [script_dir / "translate.py", script_dir / "translate_v6_sentence_safe_output.py"]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        spec = importlib.util.spec_from_file_location("smartsub_translate_runtime", candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    raise ReviewError(
        "review.py must be placed beside the current translate.py so it can reuse "
        "the model backend and sentence-safe SRT formatter."
    )


def _extract_json_candidate(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    starts = [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0]
    if not starts:
        raise ReviewError(f"Qwen returned no JSON object: {cleaned[:1000]}")
    start = min(starts)
    for end in range(len(cleaned), start, -1):
        if cleaned[end - 1] not in "}]":
            continue
        try:
            return json.loads(cleaned[start:end])
        except json.JSONDecodeError:
            continue
    raise ReviewError(f"Could not parse Qwen JSON response: {cleaned[:1500]}")


def _source_language(payload: Mapping[str, Any]) -> str:
    transcription = payload.get("transcription")
    if isinstance(transcription, Mapping):
        value = str(transcription.get("language", "")).strip()
        if value:
            return value
    return "the source language"


def _target_language(payload: Mapping[str, Any]) -> str:
    translation = payload.get("translation")
    if isinstance(translation, Mapping):
        value = str(translation.get("target_language", "")).strip()
        if value:
            return value
    return "English"


def _load_entries(payload: Mapping[str, Any]) -> list[ReviewEntry]:
    subtitles = payload.get("subtitles")
    if not isinstance(subtitles, Mapping):
        raise ReviewError("Transcript has no subtitles object.")
    raw_segments = subtitles.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ReviewError("Transcript has no subtitle segments.")

    translation = payload.get("translation")
    translated_by_id: dict[int, str] = {}
    if isinstance(translation, Mapping):
        records = translation.get("translations")
        if isinstance(records, list):
            for record in records:
                if isinstance(record, Mapping):
                    item_id = _safe_int(record.get("id"), -1)
                    text = _clean_text(record.get("translated_text"))
                    if item_id >= 0 and text:
                        translated_by_id[item_id] = text

    result: list[ReviewEntry] = []
    seen: set[int] = set()
    for position, raw in enumerate(raw_segments, start=1):
        if not isinstance(raw, Mapping):
            continue
        item_id = _safe_int(raw.get("id"), position)
        if item_id in seen:
            raise ReviewError(f"Duplicate subtitle ID {item_id}.")
        seen.add(item_id)
        source = _clean_text(raw.get("source_text"))
        translated = _clean_text(raw.get("translated_text")) or translated_by_id.get(item_id, "")
        if not source or not translated:
            raise ReviewError(
                f"Subtitle {item_id} has no source text or translation. Run translate first."
            )
        result.append(
            ReviewEntry(
                id=item_id,
                start=_safe_float(raw.get("start")),
                end=_safe_float(raw.get("end")),
                speaker=str(raw.get("speaker") or "").strip(),
                source=source,
                translation=translated,
            )
        )
    if not result:
        raise ReviewError("No translated subtitle entries were found.")
    return result


def _entry_payload(entries: Sequence[ReviewEntry]) -> list[dict[str, Any]]:
    return [
        {
            "id": entry.id,
            "speaker": entry.speaker or None,
            "source": entry.source,
            "translation": entry.translation,
        }
        for entry in entries
    ]


def _build_backend(translate: Any, model_path: Path, inference: Mapping[str, Any]):
    parallel = max(1, _safe_int(inference.get("parallel_batches"), 1))
    server = translate._find_llama_server(inference) if parallel > 1 else None
    if parallel > 1 and server is None:
        logging.warning(
            "Review parallel_batches=%d requested but llama-server was not found; using one in-process request at a time.",
            parallel,
        )
        parallel = 1
    if parallel > 1 and server is not None:
        return translate._LlamaServerBackend(server, model_path, inference, parallel), parallel
    return translate._InProcessBackend(model_path, inference), 1


def _review_inference_settings(settings: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    translation_cfg = settings.get("translation", {})
    review_cfg = settings.get("review", {})
    if not isinstance(translation_cfg, Mapping):
        translation_cfg = {}
    if not isinstance(review_cfg, Mapping):
        review_cfg = {}
    merged = dict(translation_cfg)
    # Review is deterministic and conservative by default.
    merged.update(
        {
            "temperature": float(review_cfg.get("temperature", 0.05)),
            "top_p": float(review_cfg.get("top_p", 0.8)),
            "top_k": _safe_int(review_cfg.get("top_k"), 20),
            "repeat_penalty": float(review_cfg.get("repeat_penalty", 1.05)),
            "max_tokens": _safe_int(review_cfg.get("max_tokens"), 4096),
            "review_max_tokens": _safe_int(review_cfg.get("review_max_tokens"), 1536),
            "review_retries": _safe_int(review_cfg.get("review_retries"), 2),
            "glossary_max_tokens": _safe_int(review_cfg.get("glossary_max_tokens"), 768),
            "context_size": _safe_int(
                review_cfg.get("context_size"),
                _safe_int(translation_cfg.get("context_size"), 8192),
            ),
            "parallel_batches": _safe_int(review_cfg.get("parallel_batches"), 1),
            "disable_thinking": True,
        }
    )
    return merged


def _glossary_system_prompt(source_language: str, target_language: str) -> str:
    return f"""You are performing a conservative consistency audit of film subtitles translated from {source_language} into {target_language}.
Identify only recurring proper names, places, organizations, titles, and special terms whose English rendering is inconsistent or obviously mistaken.
Do not rewrite dialogue. Do not guess from a single occurrence unless the source and context make the correction obvious.
Return JSON only with this exact shape:
{{"terms":[{{"canonical":"Sally","variants":["Solly","Sully"],"category":"person","evidence_ids":[12,87],"confidence":0.95}}]}}
Rules:
- Return at most 12 terms.
- canonical must be the preferred target-language form.
- variants must contain only distinct forms that should be normalized to canonical.
- Never include canonical itself in variants.
- Include at most 8 variants per term, with no duplicates.
- evidence_ids must reference supplied subtitle IDs and contain no duplicates.
- confidence must be 0.0 to 1.0.
- omit uncertain candidates and ordinary words.
- If no useful inconsistency exists, return {{"terms":[]}}.
/no_think""".strip()


def _sanitize_glossary_terms(parsed: Any) -> list[dict[str, Any]]:
    """Normalize one glossary response and remove repeated/generated junk."""
    if not isinstance(parsed, Mapping):
        return []
    terms = parsed.get("terms")
    if not isinstance(terms, list):
        return []
    cleaned_terms: list[dict[str, Any]] = []
    for raw in terms[:12]:
        if not isinstance(raw, Mapping):
            continue
        canonical = _clean_text(raw.get("canonical"))
        if not canonical:
            continue
        seen_variants: set[str] = set()
        variants: list[str] = []
        raw_variants = raw.get("variants")
        if isinstance(raw_variants, list):
            for value in raw_variants:
                variant = _clean_text(value)
                key = variant.casefold()
                if not variant or key == canonical.casefold() or key in seen_variants:
                    continue
                seen_variants.add(key)
                variants.append(variant)
                if len(variants) >= 8:
                    break
        if not variants:
            continue
        evidence: list[int] = []
        seen_evidence: set[int] = set()
        raw_evidence = raw.get("evidence_ids")
        if isinstance(raw_evidence, list):
            for value in raw_evidence:
                item_id = _safe_int(value, -1)
                if item_id >= 0 and item_id not in seen_evidence:
                    seen_evidence.add(item_id)
                    evidence.append(item_id)
        cleaned_terms.append(
            {
                "canonical": canonical,
                "variants": variants,
                "category": _clean_text(raw.get("category")) or "term",
                "evidence_ids": evidence,
                "confidence": _safe_float(raw.get("confidence"), 0.0),
            }
        )
    return cleaned_terms


def _glossary_inference_settings(inference: Mapping[str, Any], attempt: int = 0) -> dict[str, Any]:
    """Use a small, repetition-resistant output budget for glossary extraction."""
    tuned = dict(inference)
    tuned["temperature"] = 0.0
    tuned["top_p"] = min(_safe_float(inference.get("top_p"), 0.8), 0.70)
    tuned["top_k"] = min(max(1, _safe_int(inference.get("top_k"), 20)), 20)
    tuned["repeat_penalty"] = max(1.15 + (attempt * 0.05), _safe_float(inference.get("repeat_penalty"), 1.05))
    tuned["max_tokens"] = min(max(256, _safe_int(inference.get("glossary_max_tokens"), 768)), 1024)
    return tuned


def _discover_glossary_chunk(
    backend: Any,
    entries: Sequence[ReviewEntry],
    source_language: str,
    target_language: str,
    inference: Mapping[str, Any],
    *,
    retries: int = 2,
    split_depth: int = 0,
) -> list[dict[str, Any]]:
    """Discover glossary terms, retrying malformed output and splitting large chunks."""
    messages = [
        {"role": "system", "content": _glossary_system_prompt(source_language, target_language)},
        {
            "role": "user",
            "content": "SUBTITLES:\n" + json.dumps(_entry_payload(entries), ensure_ascii=False),
        },
    ]
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = backend.complete(
                messages, _glossary_inference_settings(inference, attempt), json_mode=True
            )
            parsed = _extract_json_candidate(raw)
            return _sanitize_glossary_terms(parsed)
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Glossary response for IDs %d-%d was invalid (attempt %d/%d): %s",
                entries[0].id,
                entries[-1].id,
                attempt + 1,
                retries + 1,
                str(exc)[:240],
            )

    # A smaller prompt is the most reliable recovery from a repetition loop.
    if len(entries) >= 40 and split_depth < 2:
        midpoint = len(entries) // 2
        left = entries[:midpoint]
        right = entries[midpoint:]
        logging.warning(
            "Splitting failed glossary scan IDs %d-%d into %d-%d and %d-%d.",
            entries[0].id, entries[-1].id,
            left[0].id, left[-1].id, right[0].id, right[-1].id,
        )
        return (
            _discover_glossary_chunk(
                backend, left, source_language, target_language, inference,
                retries=retries, split_depth=split_depth + 1,
            )
            + _discover_glossary_chunk(
                backend, right, source_language, target_language, inference,
                retries=retries, split_depth=split_depth + 1,
            )
        )

    logging.error(
        "Skipping glossary scan IDs %d-%d after repeated invalid responses: %s",
        entries[0].id, entries[-1].id, str(last_error)[:300] if last_error else "unknown error",
    )
    return []


def _merge_glossaries(raw_terms: Sequence[Mapping[str, Any]], min_confidence: float) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for raw in raw_terms:
        canonical = _clean_text(raw.get("canonical"))
        confidence = _safe_float(raw.get("confidence"), 0.0)
        if not canonical or confidence < min_confidence:
            continue
        variants_raw = raw.get("variants")
        variants = {
            _clean_text(value)
            for value in variants_raw
            if _clean_text(value) and _clean_text(value).casefold() != canonical.casefold()
        } if isinstance(variants_raw, list) else set()
        if not variants:
            continue
        evidence_raw = raw.get("evidence_ids")
        evidence = {
            _safe_int(value, -1) for value in evidence_raw if _safe_int(value, -1) >= 0
        } if isinstance(evidence_raw, list) else set()
        key = canonical.casefold()
        item = merged.setdefault(
            key,
            {
                "canonical": canonical,
                "variants": set(),
                "category": _clean_text(raw.get("category")) or "term",
                "evidence_ids": set(),
                "confidence": confidence,
            },
        )
        item["variants"].update(variants)
        item["evidence_ids"].update(evidence)
        item["confidence"] = max(float(item["confidence"]), confidence)
    return [
        {
            "canonical": item["canonical"],
            "variants": sorted(item["variants"], key=str.casefold),
            "category": item["category"],
            "evidence_ids": sorted(item["evidence_ids"]),
            "confidence": round(float(item["confidence"]), 3),
        }
        for item in sorted(merged.values(), key=lambda value: str(value["canonical"]).casefold())
    ]


def _review_system_prompt(
    source_language: str,
    target_language: str,
    glossary: Sequence[Mapping[str, Any]],
    *,
    preserve_honorifics: bool,
    preserve_titles: bool,
) -> str:
    glossary_json = json.dumps(list(glossary), ensure_ascii=False)
    honorific_rule = "Preserve honorifics such as -chan, -san, -sama, -kun, -sensei, and -senpai unless the current translation is already clearly wrong." if preserve_honorifics else "Honorifics may be normalized only when clearly appropriate."
    title_rule = "Preserve titles such as Mr., Ms., Dr., Professor, Sir, Princess, Captain, and similar address terms unless the current translation is already clearly wrong." if preserve_titles else "Titles may be normalized only when clearly appropriate."
    return f"""You are performing a final, conservative subtitle quality check from {source_language} into {target_language}.
Correct only glaring mistakes that a viewer would immediately notice:
- inconsistent recurring proper names or special terms,
- an obvious mistranslation contradicted by the source and nearby context,
- an obvious omitted word or phrase present in the source,
- accidental untranslated source-language text,
- broken grammar caused by translation rather than natural dialogue.

Do NOT polish style, paraphrase acceptable translations, alter tone, add information, merge entries, split entries, or change IDs.
{honorific_rule}
{title_rule}
Use the glossary when supported by the source and context, but do not remove social context just to make names shorter.
Return at most 10 patches. Omit uncertain changes.
Each patch must repeat the exact current {target_language} translation in original. Never put source-language text in original.
Return JSON only in this shape:
{{"patches":[{{"id":12,"original":"Solly-chan, come here!","replacement":"Sally-chan, come here!","reason":"Recurring character name","confidence":0.97}}]}}
If nothing needs correction, return {{"patches":[]}}.
Confidence must be 0.0 to 1.0.

CONSISTENCY_GLOSSARY:
{glossary_json}
/no_think""".strip()


def _review_chunk_once(
    backend: Any,
    context: Sequence[ReviewEntry],
    targets: Sequence[ReviewEntry],
    source_language: str,
    target_language: str,
    glossary: Sequence[Mapping[str, Any]],
    inference: Mapping[str, Any],
    *,
    preserve_honorifics: bool,
    preserve_titles: bool,
    attempt: int = 0,
) -> list[ReviewPatch]:
    target_ids = {entry.id for entry in targets}
    messages = [
        {
            "role": "system",
            "content": _review_system_prompt(
                source_language,
                target_language,
                glossary,
                preserve_honorifics=preserve_honorifics,
                preserve_titles=preserve_titles,
            ),
        },
        {
            "role": "user",
            "content": (
                "CONTEXT_AND_TARGETS:\n"
                + json.dumps(_entry_payload(context), ensure_ascii=False)
                + "\n\nPATCH_ONLY_THESE_IDS:\n"
                + json.dumps(sorted(target_ids))
            ),
        },
    ]
    raw = backend.complete(
        messages,
        _review_patch_inference_settings(inference, attempt),
        json_mode=True,
    )
    parsed = _extract_json_candidate(raw)
    if not isinstance(parsed, Mapping):
        return []
    raw_patches = parsed.get("patches")
    if not isinstance(raw_patches, list):
        return []
    result: list[ReviewPatch] = []
    for raw_patch in raw_patches:
        if not isinstance(raw_patch, Mapping):
            continue
        item_id = _safe_int(raw_patch.get("id"), -1)
        if item_id not in target_ids:
            continue
        original = _clean_text(raw_patch.get("original"))
        replacement = _clean_text(raw_patch.get("replacement"))
        # A model response that repeats the same text is not a candidate patch.
        # Discard it here so the audit contains only actual proposed changes.
        if not original or not replacement or replacement == original:
            continue
        result.append(
            ReviewPatch(
                id=item_id,
                original=original,
                replacement=replacement,
                reason=_clean_text(raw_patch.get("reason")) or "Obvious translation inconsistency",
                confidence=_safe_float(raw_patch.get("confidence"), 0.0),
            )
        )
    return result


def _review_chunk(
    backend: Any,
    context: Sequence[ReviewEntry],
    targets: Sequence[ReviewEntry],
    source_language: str,
    target_language: str,
    glossary: Sequence[Mapping[str, Any]],
    inference: Mapping[str, Any],
    *,
    retries: int = 2,
    split_depth: int = 0,
    preserve_honorifics: bool = True,
    preserve_titles: bool = True,
) -> list[ReviewPatch]:
    """Review one target batch. Invalid model JSON is retried, split, then skipped."""
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return _review_chunk_once(
                backend,
                context,
                targets,
                source_language,
                target_language,
                glossary,
                inference,
                preserve_honorifics=preserve_honorifics,
                preserve_titles=preserve_titles,
                attempt=attempt,
            )
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Review response for IDs %d-%d was invalid (attempt %d/%d): %s",
                targets[0].id,
                targets[-1].id,
                attempt + 1,
                retries + 1,
                str(exc)[:240],
            )

    if len(targets) >= 8 and split_depth < 3:
        midpoint = len(targets) // 2
        left = targets[:midpoint]
        right = targets[midpoint:]
        logging.warning(
            "Splitting failed review batch IDs %d-%d into %d-%d and %d-%d.",
            targets[0].id, targets[-1].id,
            left[0].id, left[-1].id,
            right[0].id, right[-1].id,
        )
        return (
            _review_chunk(
                backend, context, left, source_language, target_language, glossary, inference,
                retries=retries, split_depth=split_depth + 1,
                preserve_honorifics=preserve_honorifics, preserve_titles=preserve_titles,
            )
            + _review_chunk(
                backend, context, right, source_language, target_language, glossary, inference,
                retries=retries, split_depth=split_depth + 1,
                preserve_honorifics=preserve_honorifics, preserve_titles=preserve_titles,
            )
        )

    logging.error(
        "Skipping review batch IDs %d-%d after repeated invalid responses: %s",
        targets[0].id,
        targets[-1].id,
        str(last_error)[:300] if last_error else "unknown error",
    )
    return []


HONORIFIC_SUFFIXES = (
    "-chan", "-san", "-sama", "-kun", "-sensei", "-senpai", "-sempai", "-dono",
    " chan", " san", " sama", " kun", " sensei", " senpai", " sempai", " dono",
)

TITLE_PREFIXES = (
    "Mr. ", "Mrs. ", "Ms. ", "Miss ", "Dr. ", "Doctor ", "Professor ", "Prof. ",
    "Sir ", "Lady ", "Lord ", "Princess ", "Prince ", "Queen ", "King ",
    "Captain ", "Officer ", "Detective ", "Father ", "Mother ", "Sister ", "Brother ",
    "Aunt ", "Uncle ", "Madam ", "Madame ", "Mademoiselle ",
)


def _strip_protected_affixes(text: str) -> tuple[str, str, str]:
    """Return (prefix, base, suffix) for protected target-language titles/honorifics."""
    value = _clean_text(text)
    prefix = ""
    suffix = ""
    for candidate in sorted(TITLE_PREFIXES, key=len, reverse=True):
        if value.casefold().startswith(candidate.casefold()):
            prefix = value[: len(candidate)]
            value = value[len(candidate) :].strip()
            break
    for candidate in sorted(HONORIFIC_SUFFIXES, key=len, reverse=True):
        if value.casefold().endswith(candidate.casefold()):
            suffix = value[len(value) - len(candidate) :]
            value = value[: len(value) - len(candidate)].strip()
            break
    return prefix, value, suffix


def _same_except_protected_affixes(left: str, right: str) -> bool:
    """True when two forms differ only by honorific/title punctuation/affixes."""
    _, left_base, _ = _strip_protected_affixes(left)
    _, right_base, _ = _strip_protected_affixes(right)
    return bool(left_base and right_base and left_base.casefold() == right_base.casefold())


def _replacement_preserving_affixes(
    canonical: str,
    variant: str,
    *,
    preserve_honorifics: bool,
    preserve_titles: bool,
) -> str | None:
    """Build a deterministic replacement that never strips protected social context.

    Examples when preserve_honorifics=True:
      Sori-chan -> Sally-chan
      Solly     -> Sally
      Sally-chan -> Sally is skipped because it only removes an honorific.
    """
    canonical = _clean_text(canonical)
    variant = _clean_text(variant)
    if not canonical or not variant:
        return None

    c_prefix, c_base, c_suffix = _strip_protected_affixes(canonical)
    v_prefix, v_base, v_suffix = _strip_protected_affixes(variant)

    # Do not normalize merely to add/remove an honorific or title.
    if _same_except_protected_affixes(canonical, variant):
        return None

    replacement = canonical

    if preserve_titles and v_prefix and not c_prefix:
        replacement = v_prefix + replacement

    if preserve_honorifics and v_suffix and not c_suffix:
        # Preserve the exact style that appeared in the subtitle, including hyphen/space.
        replacement = replacement.rstrip() + v_suffix

    if replacement.casefold() == variant.casefold():
        return None
    return replacement


def _review_patch_inference_settings(inference: Mapping[str, Any], attempt: int = 0) -> dict[str, Any]:
    """Use a smaller, retry-safe output budget for the patch review pass."""
    tuned = dict(inference)
    tuned["temperature"] = 0.0 if attempt > 0 else min(_safe_float(inference.get("temperature"), 0.05), 0.05)
    tuned["top_p"] = min(_safe_float(inference.get("top_p"), 0.8), 0.75)
    tuned["top_k"] = min(max(1, _safe_int(inference.get("top_k"), 20)), 20)
    tuned["repeat_penalty"] = max(1.10 + (attempt * 0.05), _safe_float(inference.get("repeat_penalty"), 1.05))
    tuned["max_tokens"] = min(max(512, _safe_int(inference.get("review_max_tokens"), 1536)), 2048)
    return tuned


def _contains_latin_letter(text: str) -> bool:
    """Return True when text contains at least one Latin alphabetic character."""
    return bool(re.search(r"[A-Za-z]", text))


def _variant_pattern(variant: str) -> re.Pattern[str]:
    """Compile a conservative, case-insensitive whole-token pattern."""
    # \w boundaries work poorly around punctuation and hyphenated names. Negative
    # lookarounds prevent replacement inside a longer alphanumeric/underscore token
    # while still matching forms such as "Sally-chan" next to punctuation.
    return re.compile(rf"(?<![\w]){re.escape(variant)}(?![\w])", re.IGNORECASE | re.UNICODE)


def _safe_glossary_variants(
    glossary: Sequence[Mapping[str, Any]],
    min_confidence: float,
    min_variant_chars: int,
    *,
    preserve_honorifics: bool,
    preserve_titles: bool,
) -> list[dict[str, Any]]:
    """Return deterministic target-language variant rules safe enough to enforce."""
    rules: list[dict[str, Any]] = []
    allowed_categories = {"person", "place", "organization", "title", "special_term", "term"}
    for term in glossary:
        canonical = _clean_text(term.get("canonical"))
        category = _clean_text(term.get("category")).casefold() or "term"
        confidence = _safe_float(term.get("confidence"), 0.0)
        variants = term.get("variants")
        if (
            not canonical
            or confidence < min_confidence
            or category not in allowed_categories
            or not isinstance(variants, list)
            or not _contains_latin_letter(canonical)
        ):
            continue
        for raw_variant in variants:
            variant = _clean_text(raw_variant)
            if (
                not variant
                or variant.casefold() == canonical.casefold()
                or len(re.sub(r"\W", "", variant, flags=re.UNICODE)) < min_variant_chars
                or not _contains_latin_letter(variant)
            ):
                continue
            replacement = _replacement_preserving_affixes(
                canonical,
                variant,
                preserve_honorifics=preserve_honorifics,
                preserve_titles=preserve_titles,
            )
            if not replacement:
                continue
            rules.append(
                {
                    "canonical": canonical,
                    "variant": variant,
                    "replacement": replacement,
                    "category": category,
                    "confidence": confidence,
                    "pattern": _variant_pattern(variant),
                }
            )
    # Match longer variants first, e.g. Sally-chan before Sally.
    rules.sort(key=lambda item: (-len(str(item["variant"])), str(item["variant"]).casefold()))
    return rules

def _apply_glossary_replacements(
    entries: Sequence[ReviewEntry],
    glossary: Sequence[Mapping[str, Any]],
    min_confidence: float,
    min_variant_chars: int,
    *,
    preserve_honorifics: bool,
    preserve_titles: bool,
) -> tuple[list[ReviewEntry], list[dict[str, Any]]]:
    """Apply high-confidence glossary variants directly to target translations."""
    rules = _safe_glossary_variants(
        glossary,
        min_confidence,
        min_variant_chars,
        preserve_honorifics=preserve_honorifics,
        preserve_titles=preserve_titles,
    )
    corrected_entries: list[ReviewEntry] = []
    changes: list[dict[str, Any]] = []

    for entry in entries:
        text = entry.translation
        applied: list[dict[str, Any]] = []
        for rule in rules:
            pattern = rule["pattern"]
            replacement = str(rule["replacement"])
            updated, count = pattern.subn(lambda _match: replacement, text)
            if count:
                applied.append(
                    {
                        "variant": rule["variant"],
                        "canonical": rule["canonical"],
                        "replacement": replacement,
                        "category": rule["category"],
                        "confidence": round(float(rule["confidence"]), 3),
                        "occurrences": count,
                    }
                )
                text = updated
        if text != entry.translation:
            changes.append(
                {
                    "id": entry.id,
                    "source_text": entry.source,
                    "before": entry.translation,
                    "after": text,
                    "reason": "Deterministic glossary normalization",
                    "confidence": round(max(item["confidence"] for item in applied), 3),
                    "replacements": applied,
                }
            )
        corrected_entries.append(
            ReviewEntry(
                id=entry.id,
                start=entry.start,
                end=entry.end,
                speaker=entry.speaker,
                source=entry.source,
                translation=text,
            )
        )
    return corrected_entries, changes

def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _validate_patch(
    patch: ReviewPatch,
    entry: ReviewEntry,
    min_confidence: float,
    max_length_growth: float,
    min_length_ratio: float,
) -> tuple[bool, str]:
    if patch.confidence < min_confidence:
        return False, "confidence below threshold"
    if patch.original != entry.translation:
        return False, "original text did not exactly match current translation"
    if not patch.replacement or patch.replacement == entry.translation:
        return False, "replacement was empty or unchanged"
    old_len = max(1, len(entry.translation))
    new_len = len(patch.replacement)
    ratio = new_len / old_len
    if ratio < min_length_ratio:
        return False, "replacement removed too much text"
    if ratio > max_length_growth:
        return False, "replacement added too much text"
    old_words = max(1, _word_count(entry.translation))
    new_words = _word_count(patch.replacement)
    if new_words < max(1, int(old_words * min_length_ratio)):
        return False, "replacement removed too many words"
    return True, "accepted"


def _audit_path(json_path: Path, srt_path: Path, configured: Any) -> Path:
    value = str(configured or "").strip()
    if value:
        return _path(value)
    return srt_path.with_suffix(".review.json")


def review_subtitles(
    json_path: Path,
    srt_path: Path,
    model_path: Path,
    settings: dict[str, Any],
) -> Path:
    """Review translated SmartSub entries and rewrite the SRT conservatively."""
    started = time.monotonic()
    json_path = _path(json_path)
    srt_path = _path(srt_path)
    model_path = _path(model_path)
    if not model_path.is_file():
        raise ReviewError(f"Qwen GGUF model does not exist: {model_path}")

    payload = _read_json(json_path)
    entries = _load_entries(payload)
    translate = _load_translate_module()
    review_cfg = settings.get("review", {})
    if not isinstance(review_cfg, Mapping):
        review_cfg = {}
    subtitle_cfg = settings.get("subtitles", {})
    if not isinstance(subtitle_cfg, Mapping):
        subtitle_cfg = {}
    inference = _review_inference_settings(settings, payload)

    enabled = bool(review_cfg.get("enabled", True))
    if not enabled:
        logging.info("Translation review is disabled; leaving translated output unchanged.")
        return srt_path

    source_language = _source_language(payload)
    target_language = _target_language(payload)
    glossary_batch = max(20, _safe_int(review_cfg.get("glossary_batch_size"), 120))
    glossary_overlap = max(0, _safe_int(review_cfg.get("glossary_overlap"), 20))
    review_batch = max(5, _safe_int(review_cfg.get("batch_size"), 40))
    context_before = max(0, _safe_int(review_cfg.get("context_before"), 12))
    context_after = max(0, _safe_int(review_cfg.get("context_after"), 12))
    glossary_confidence = float(review_cfg.get("glossary_min_confidence", 0.88))
    glossary_apply_confidence = float(
        review_cfg.get("glossary_apply_min_confidence", max(0.90, glossary_confidence))
    )
    glossary_min_variant_chars = max(
        3, _safe_int(review_cfg.get("glossary_min_variant_chars"), 4)
    )
    patch_confidence = float(review_cfg.get("patch_min_confidence", 0.90))
    max_length_growth = float(review_cfg.get("max_length_growth", 1.75))
    min_length_ratio = float(review_cfg.get("min_length_ratio", 0.60))
    glossary_retries = max(0, _safe_int(review_cfg.get("glossary_retries"), 2))
    review_retries = max(0, _safe_int(review_cfg.get("review_retries"), _safe_int(inference.get("review_retries"), 2)))
    preserve_honorifics = bool(review_cfg.get("preserve_honorifics", settings.get("translation", {}).get("preserve_honorifics", True) if isinstance(settings.get("translation", {}), Mapping) else True))
    preserve_titles = bool(review_cfg.get("preserve_titles", True))

    logging.info("review.py build: %s", REVIEW_BUILD)
    logging.info(
        "Reviewing %d translated subtitles for obvious consistency and translation errors.",
        len(entries),
    )

    backend, parallel = _build_backend(translate, model_path, inference)
    raw_terms: list[dict[str, Any]] = []
    glossary: list[dict[str, Any]] = []
    review_entries = list(entries)
    deterministic_changes: list[dict[str, Any]] = []
    candidate_patches: list[ReviewPatch] = []
    try:
        step = max(1, glossary_batch - glossary_overlap)
        glossary_chunks = [entries[start : start + glossary_batch] for start in range(0, len(entries), step)]
        for number, chunk in enumerate(glossary_chunks, start=1):
            logging.info("Review glossary scan %d/%d: IDs %d-%d", number, len(glossary_chunks), chunk[0].id, chunk[-1].id)
            raw_terms.extend(
                _discover_glossary_chunk(
                    backend, chunk, source_language, target_language, inference,
                    retries=glossary_retries,
                )
            )
        glossary = _merge_glossaries(raw_terms, glossary_confidence)
        logging.info("Review glossary identified %d high-confidence recurring term(s).", len(glossary))

        review_entries, deterministic_changes = _apply_glossary_replacements(
            entries,
            glossary,
            glossary_apply_confidence,
            glossary_min_variant_chars,
            preserve_honorifics=preserve_honorifics,
            preserve_titles=preserve_titles,
        )
        if deterministic_changes:
            logging.info(
                "Applied %d deterministic glossary normalization(s) before model review.",
                len(deterministic_changes),
            )
        else:
            logging.info("No deterministic glossary normalizations were needed.")

        jobs: list[tuple[int, list[ReviewEntry], list[ReviewEntry]]] = []
        for number, start in enumerate(range(0, len(review_entries), review_batch), start=1):
            targets = review_entries[start : start + review_batch]
            context = review_entries[
                max(0, start - context_before) : min(len(review_entries), start + len(targets) + context_after)
            ]
            jobs.append((number, context, targets))

        def run_job(job: tuple[int, list[ReviewEntry], list[ReviewEntry]]) -> tuple[int, list[ReviewPatch]]:
            number, context, targets = job
            logging.info(
                "Review batch %d/%d: target IDs %d-%d",
                number,
                len(jobs),
                targets[0].id,
                targets[-1].id,
            )
            patches = _review_chunk(
                backend,
                context,
                targets,
                source_language,
                target_language,
                glossary,
                inference,
                retries=review_retries,
                preserve_honorifics=preserve_honorifics,
                preserve_titles=preserve_titles,
            )
            return number, patches

        if parallel > 1 and getattr(backend, "supports_parallel", False):
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as executor:
                futures = [executor.submit(run_job, job) for job in jobs]
                for future in concurrent.futures.as_completed(futures):
                    _, patches = future.result()
                    candidate_patches.extend(patches)
        else:
            for job in jobs:
                _, patches = run_job(job)
                candidate_patches.extend(patches)
    finally:
        backend.close()

    by_id = {entry.id: entry for entry in review_entries}
    accepted_model_patches: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    corrected = {entry.id: entry.translation for entry in review_entries}
    seen_patch_ids: set[int] = set()

    for patch in sorted(candidate_patches, key=lambda item: item.id):
        entry = by_id.get(patch.id)
        if entry is None:
            continue
        if patch.id in seen_patch_ids:
            rejected.append({**patch.__dict__, "rejection_reason": "duplicate patch for ID"})
            continue
        seen_patch_ids.add(patch.id)
        valid, explanation = _validate_patch(
            patch,
            entry,
            patch_confidence,
            max_length_growth,
            min_length_ratio,
        )
        record = {
            "id": patch.id,
            "source_text": entry.source,
            "before": entry.translation,
            "after": patch.replacement,
            "reason": patch.reason,
            "confidence": round(patch.confidence, 3),
        }
        if valid:
            corrected[patch.id] = patch.replacement
            accepted_model_patches.append(record)
        else:
            record["rejection_reason"] = explanation
            rejected.append(record)

    # Reuse the exact sentence-safe formatter already used by translate.py.
    source_segments = translate._load_source_segments(payload)
    cues = translate._format_translations(source_segments, corrected, subtitle_cfg)
    encoding = str(subtitle_cfg.get("encoding", "utf-8-sig")) or "utf-8-sig"
    _atomic_write_text(srt_path, translate._render_srt(cues), encoding)

    subtitles = payload.get("subtitles")
    if isinstance(subtitles, Mapping):
        raw_segments = subtitles.get("segments")
        if isinstance(raw_segments, list):
            for raw in raw_segments:
                if isinstance(raw, dict):
                    item_id = _safe_int(raw.get("id"), -1)
                    if item_id in corrected:
                        raw["translated_text"] = corrected[item_id]

    translation = payload.get("translation")
    if isinstance(translation, dict):
        records = translation.get("translations")
        if isinstance(records, list):
            for record in records:
                if isinstance(record, dict):
                    item_id = _safe_int(record.get("id"), -1)
                    if item_id in corrected:
                        record["translated_text"] = corrected[item_id]
        translation["output_cue_count"] = len(cues)
        translation["output_cues"] = [
            {
                "id": cue.id,
                "source_id": cue.source_id,
                "start": cue.start,
                "end": cue.end,
                "text": cue.text,
            }
            for cue in cues
        ]

    elapsed = time.monotonic() - started
    audit = {
        "schema": "smartsub-translation-review",
        "schema_version": REVIEW_SCHEMA_VERSION,
        "build": REVIEW_BUILD,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_json": str(json_path),
        "output_srt": str(srt_path),
        "model_path": str(model_path),
        "source_language": source_language,
        "target_language": target_language,
        "entry_count": len(entries),
        "settings": {**dict(review_cfg), "preserve_honorifics_effective": preserve_honorifics, "preserve_titles_effective": preserve_titles},
        "glossary": glossary,
        "deterministic_change_count": len(deterministic_changes),
        "deterministic_changes": deterministic_changes,
        "candidate_patch_count": len(candidate_patches),
        "accepted_model_patch_count": len(accepted_model_patches),
        "rejected_patch_count": len(rejected),
        "accepted_model_patches": accepted_model_patches,
        "accepted_patch_count": len(deterministic_changes) + len(accepted_model_patches),
        "accepted_patches": deterministic_changes + accepted_model_patches,
        "rejected_patches": rejected,
        "elapsed_seconds": round(elapsed, 3),
    }
    audit_path = _audit_path(json_path, srt_path, review_cfg.get("audit_path", ""))
    _atomic_write_json(audit_path, audit)

    payload["review"] = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "build": REVIEW_BUILD,
        "completed_utc": audit["completed_utc"],
        "model_path": str(model_path),
        "audit_path": str(audit_path),
        "entry_count": len(entries),
        "deterministic_change_count": len(deterministic_changes),
        "accepted_model_patch_count": len(accepted_model_patches),
        "accepted_patch_count": len(deterministic_changes) + len(accepted_model_patches),
        "rejected_patch_count": len(rejected),
        "elapsed_seconds": round(elapsed, 3),
        "changes": deterministic_changes + accepted_model_patches,
    }
    _atomic_write_json(json_path, payload)

    logging.info(
        "Review complete: %d glossary normalization(s), %d accepted model correction(s), %d rejected candidate(s).",
        len(deterministic_changes),
        len(accepted_model_patches),
        len(rejected),
    )
    logging.info("Wrote review audit: %s", audit_path)
    logging.info("Rewrote reviewed SRT: %s", srt_path)
    return srt_path


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ReviewError("Python 3.11 or newer is required for TOML support.") from exc
    try:
        with path.open("rb") as handle:
            payload = tomllib.load(handle)
    except OSError as exc:
        raise ReviewError(f"Could not read TOML config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReviewError("TOML config must contain a top-level table.")
    return payload


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Conservatively review a translated SmartSub file.")
    parser.add_argument("json", type=Path, help="Translated processed SmartSub JSON")
    parser.add_argument("srt", type=Path, help="Translated SRT to rewrite")
    parser.add_argument("model", type=Path, help="Qwen GGUF model")
    parser.add_argument("--config", type=Path, required=True, help="SmartSub TOML configuration")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )
    try:
        review_subtitles(args.json, args.srt, args.model, _load_toml(args.config))
    except Exception as exc:
        logging.error("Review failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
