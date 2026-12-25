#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""OpenAI-compatible parity, determinism, safety, and loop-detection gate for NeuTR Engine.

Verifies against any OpenAI-compatible neutr-engine endpoint:
  1. unsafe_excess_total == 0.0 on /health both before and after running prompts.
  2. Absence of loop/garble artifacts (repeated n-grams such as #luetluet...,
     #### runs, empty responses, finish_reason == "error", abnormal repetition ratios).
  3. Exact R1 == R2 greedy determinism at temperature=0.0 across all prompts.
  4. Optional save/compare baseline parity across kernel toggle flags
     (STRATA_GQA8_SPLITK, STRATA_DF2_P6, STRATA_SHEXP_KS4, STRATA_HC_DOWN_1PASS).
  5. Emits a clean JSON receipt (--out) with per-prompt tok_s, ttft_ms,
     match_r1_r2, loop_flags, ex_before, and ex_after.

Zero external dependencies (stdlib Python 3 only).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import hashlib
import http.server
import json
import math
import os
import pathlib
import re
import sys
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request
import zlib

TRACKED_TOGGLE_VARS: tuple[str, ...] = (
    "STRATA_GQA8_SPLITK",
    "STRATA_DF2_P6",
    "STRATA_SHEXP_KS4",
    "STRATA_HC_DOWN_1PASS",
)

BUILTIN_PROMPTS: tuple[dict[str, typing.Any], ...] = (
    {
        "id": "red_black_tree_python",
        "prompt": (
            "Write a clean, self-contained Python 3 implementation of a Red-Black Tree "
            "supporting insert(key), search(key), and inorder() traversal with left/right "
            "rotations and proper color fixup."
        ),
    },
    {
        "id": "algebra",
        "prompt": (
            "Solve the system of equations step by step and verify your solution:\n"
            "  3x + 2y = 19\n"
            "  5x - 4y = 17\n"
            "Then evaluate x^2 + xy + y^2."
        ),
    },
    {
        "id": "probability",
        "prompt": (
            "Box A contains 3 red and 5 blue marbles. Box B contains 6 red and 2 blue "
            "marbles. A fair coin selects a box, and one marble is drawn at random. "
            "If the marble is red, what is the exact probability (as a reduced fraction) "
            "that it came from Box A? Show your work using Bayes' theorem."
        ),
    },
    {
        "id": "knights_and_knaves",
        "prompt": (
            "On an island, knights always tell the truth and knaves always lie. "
            "You meet three inhabitants: A, B, and C.\n"
            "- A says: 'At least two of us are knaves.'\n"
            "- B says: 'A and C are of the same type.'\n"
            "- C says: 'B is a knight.'\n"
            "Determine who is a knight and who is a knave, and justify that the solution is unique."
        ),
    },
    {
        "id": "sql_window_query",
        "prompt": (
            "Given table sales(region TEXT, rep TEXT, sale_date DATE, amount NUMERIC), "
            "write a single ANSI SQL query using window functions to return, for each region, "
            "the top 2 reps by total sales amount along with each rep's cumulative share of "
            "their region's total revenue."
        ),
    },
    {
        "id": "json_extraction",
        "prompt": (
            "Extract the fields into a single valid JSON object with keys "
            "\"order_id\" (string), \"customer\" (string), \"items\" (array of "
            "{\"sku\": string, \"qty\": integer, \"unit_price\": number}), "
            "\"currency\" (string), and \"expedited\" (boolean). Output JSON only.\n\n"
            "Text: Order ORD-4821 placed by Maya Lin requests two units of SKU-A10 at "
            "$14.50 each and one unit of SKU-B22 at $39.00, billed in USD with expedited "
            "overnight shipping enabled."
        ),
    },
)

HASH_RUN_RE = re.compile(r"#{8,}|(?:#{4,}[ \t]+){3,}")
CONTIG_REPEAT_RE = re.compile(r"(.{3,48}?)\1{3,}", re.DOTALL)
SHORT_REPEAT_RE = re.compile(r"(.{2})\1{7,}", re.DOTALL)
SYMBOL_RUN_RE = re.compile(r"([^A-Za-z0-9\s\-=_*|.+/\\])\1{19,}")
REPLACEMENT_RUN_RE = re.compile(r"\ufffd{4,}")
HASH_MARKER_RE = re.compile(r"#[A-Za-z][A-Za-z0-9_]{1,15}")
BENIGN_REPEAT_CHARS = frozenset(" \t\r\n-=_*.,|")
TOKEN_RE = re.compile(r"\S+")
SEPARATOR_TOKEN_RE = re.compile(r"^[\-=_*.,|/\\+]+$")


@dataclasses.dataclass
class PromptSpec:
    id: str
    messages: list[dict[str, str]]
    max_tokens: int


@dataclasses.dataclass
class HealthSnapshot:
    url: str
    ok: bool
    http_status: int | None
    unsafe_excess_total: float | None
    status_text: str | None
    model: str | None
    error: str | None


@dataclasses.dataclass
class CompletionResult:
    text: str
    reasoning_content: str
    token_ids: list[int] | None
    finish_reason: str | None
    completion_tokens: int
    tokens_source: str
    elapsed_ms: float
    ttft_ms: float
    tok_s: float
    decode_tok_s: float
    text_sha256: str
    reasoning_sha256: str
    token_ids_sha256: str | None
    loop_flags: list[str]
    metrics: dict[str, typing.Any]
    error: str | None


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_token_ids(token_ids: list[int] | None) -> str | None:
    if token_ids is None:
        return None
    payload = json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def derive_endpoints(url: str, health_url: str | None) -> tuple[str, str]:
    raw = url.strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid --url (expected http/https URL): {url!r}")

    path = parsed.path.rstrip("/")
    if path.endswith("/v1/chat/completions"):
        base_path = path[: -len("/v1/chat/completions")]
        chat_path = path
    elif path.endswith("/chat/completions"):
        base_path = path[: -len("/chat/completions")]
        chat_path = path
    elif path.endswith("/v1"):
        base_path = path[: -len("/v1")]
        chat_path = f"{path}/chat/completions"
    else:
        base_path = path
        chat_path = f"{path}/v1/chat/completions"

    chat_url = urllib.parse.urlunparse(parsed._replace(path=chat_path, params="", query="", fragment=""))
    if health_url:
        h_parsed = urllib.parse.urlparse(health_url.strip())
        if h_parsed.scheme not in ("http", "https") or not h_parsed.netloc:
            raise ValueError(f"Invalid --health-url (expected http/https URL): {health_url!r}")
        resolved_health = health_url.strip()
    else:
        resolved_health = urllib.parse.urlunparse(
            parsed._replace(path=f"{base_path}/health", params="", query="", fragment="")
        )
    return chat_url, resolved_health


def load_api_key(api_key_file: str | None, api_key_env: str | None) -> str | None:
    if api_key_file and api_key_env:
        raise ValueError("Pass at most one of --api-key-file or --api-key-env")
    if api_key_file:
        p = pathlib.Path(api_key_file)
        if not p.is_file():
            raise ValueError(f"API key file not found: {api_key_file}")
        token = p.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError(f"API key file is empty: {api_key_file}")
        return token
    if api_key_env:
        token = os.environ.get(api_key_env, "").strip()
        if not token:
            raise ValueError(f"Environment variable {api_key_env!r} is unset or empty")
        return token
    return None


def build_headers(api_key: str | None, *, json_body: bool = False, accept_sse: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if json_body:
        headers["Content-Type"] = "application/json"
    if accept_sse:
        headers["Accept"] = "text/event-stream, application/json"
    return headers


def load_prompts(prompts_file: str | None, default_max_tokens: int) -> list[PromptSpec]:
    if prompts_file is None:
        raw_items: list[typing.Any] = list(BUILTIN_PROMPTS)
    else:
        p = pathlib.Path(prompts_file)
        if not p.is_file():
            raise ValueError(f"Prompts file not found: {prompts_file}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if not isinstance(data.get("prompts"), list):
                raise ValueError("Prompts JSON object must contain a list under 'prompts'")
            raw_items = data["prompts"]
        elif isinstance(data, list):
            raw_items = data
        else:
            raise ValueError("Prompts JSON must be a list or an object with a 'prompts' list")

    if not raw_items:
        raise ValueError("Prompt set must not be empty")

    specs: list[PromptSpec] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items, 1):
        if isinstance(item, str):
            pid = f"prompt_{idx:02d}"
            messages = [{"role": "user", "content": item}]
            max_toks = default_max_tokens
        elif isinstance(item, dict):
            pid = str(item.get("id") or f"prompt_{idx:02d}").strip()
            if not pid:
                raise ValueError(f"Prompt entry #{idx} has empty id")
            if "messages" in item:
                msgs = item["messages"]
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError(f"Prompt {pid!r} has invalid 'messages'")
                messages = []
                for m in msgs:
                    if not isinstance(m, dict) or "role" not in m or "content" not in m:
                        raise ValueError(f"Prompt {pid!r} has malformed message object")
                    messages.append({"role": str(m["role"]), "content": str(m["content"])})
            elif "prompt" in item:
                messages = []
                if item.get("system"):
                    messages.append({"role": "system", "content": str(item["system"])})
                messages.append({"role": "user", "content": str(item["prompt"])})
            else:
                raise ValueError(f"Prompt {pid!r} must specify 'prompt' or 'messages'")
            max_toks_raw = item.get("max_tokens", default_max_tokens)
            if isinstance(max_toks_raw, bool) or not isinstance(max_toks_raw, int) or max_toks_raw <= 0:
                raise ValueError(f"Prompt {pid!r} has invalid max_tokens: {max_toks_raw!r}")
            max_toks = max_toks_raw
        else:
            raise ValueError(f"Prompt entry #{idx} must be a string or object")

        if pid in seen_ids:
            raise ValueError(f"Duplicate prompt id: {pid!r}")
        seen_ids.add(pid)
        specs.append(PromptSpec(id=pid, messages=messages, max_tokens=max_toks))
    return specs


def collect_toggles(extra_names: list[str], overrides: list[str]) -> dict[str, str | None]:
    names = list(TRACKED_TOGGLE_VARS)
    for name in extra_names:
        clean = name.strip()
        if clean and clean not in names:
            names.append(clean)
    toggles: dict[str, str | None] = {name: os.environ.get(name) for name in names}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --toggle value (expected KEY=VAL): {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --toggle key: {item!r}")
        toggles[k] = v
    return toggles


def parse_unsafe_excess(value: typing.Any) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool):
        return None, "missing_or_non_numeric_unsafe_excess_total"
    if isinstance(value, (int, float)):
        fval = float(value)
    elif isinstance(value, str):
        try:
            fval = float(value)
        except ValueError:
            return None, f"unparseable_unsafe_excess_total:{value!r}"
    else:
        return None, f"unexpected_unsafe_excess_total_type:{type(value).__name__}"
    if not math.isfinite(fval):
        return fval, f"non_finite_unsafe_excess_total:{fval}"
    if fval != 0.0:
        return fval, f"unsafe_excess_total_nonzero:{fval}"
    return fval, None


def fetch_health(health_url: str, api_key: str | None, timeout: float) -> HealthSnapshot:
    req = urllib.request.Request(health_url, headers=build_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        return HealthSnapshot(
            url=health_url,
            ok=False,
            http_status=exc.code,
            unsafe_excess_total=None,
            status_text=None,
            model=None,
            error=f"http_{exc.code}:{body[:200]}",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HealthSnapshot(
            url=health_url,
            ok=False,
            http_status=None,
            unsafe_excess_total=None,
            status_text=None,
            model=None,
            error=f"health_request_failed:{exc}",
        )

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return HealthSnapshot(
            url=health_url,
            ok=False,
            http_status=status,
            unsafe_excess_total=None,
            status_text=None,
            model=None,
            error=f"invalid_health_json:{exc}",
        )
    if not isinstance(payload, dict):
        return HealthSnapshot(
            url=health_url,
            ok=False,
            http_status=status,
            unsafe_excess_total=None,
            status_text=None,
            model=None,
            error="health_payload_not_object",
        )

    ex_val, ex_err = parse_unsafe_excess(payload.get("unsafe_excess_total"))
    status_text = payload.get("status")
    status_str = str(status_text) if status_text is not None else None
    model_val = payload.get("model")
    if not isinstance(model_val, str) or not model_val.strip():
        models_val = payload.get("models")
        if isinstance(models_val, list) and models_val and isinstance(models_val[0], str):
            model_val = models_val[0]
        else:
            model_val = None
    ok = (status == 200) and (ex_err is None)
    return HealthSnapshot(
        url=health_url,
        ok=ok,
        http_status=status,
        unsafe_excess_total=ex_val,
        status_text=status_str,
        model=model_val,
        error=ex_err if ex_err is not None else (None if status == 200 else f"http_{status}"),
    )


def _is_benign_repeat_unit(unit: str) -> bool:
    if not unit:
        return True
    if all(ch in BENIGN_REPEAT_CHARS for ch in unit):
        return True
    # Pure digit/hex zero padding (e.g., 1000000000000) is not a loop artifact.
    if all(ch.isdigit() or ch == "." for ch in unit):
        return True
    return False


def _detect_sample_loops(sample: str, prefix: str) -> tuple[list[str], dict[str, typing.Any]]:
    flags: list[str] = []
    metrics: dict[str, typing.Any] = {}
    if not sample:
        return flags, metrics

    if HASH_RUN_RE.search(sample):
        flags.append(f"{prefix}hash_run")

    for m in CONTIG_REPEAT_RE.finditer(sample):
        unit = m.group(1)
        if not _is_benign_repeat_unit(unit):
            flags.append(f"{prefix}repeated_char_ngram")
            metrics["repeated_char_ngram_sample"] = unit[:48]
            break

    if f"{prefix}repeated_char_ngram" not in flags:
        for m in SHORT_REPEAT_RE.finditer(sample):
            unit = m.group(1)
            if not _is_benign_repeat_unit(unit):
                flags.append(f"{prefix}repeated_char_ngram")
                metrics["repeated_char_ngram_sample"] = unit[:48]
                break

    # Catch repeated corrupted #<word> markers when not common C preprocessor tokens.
    marker_counts = collections.Counter(HASH_MARKER_RE.findall(sample))
    for marker, cnt in marker_counts.items():
        if marker.lower() in ("#include", "#define", "#ifdef", "#ifndef", "#endif", "#pragma"):
            continue
        if cnt >= 4 and len(marker) >= 4:
            # Check whether this marker accounts for abnormal density.
            if (cnt * len(marker)) >= 0.15 * len(sample) or cnt >= 8:
                flags.append(f"{prefix}repeated_hash_marker")
                metrics["repeated_hash_marker"] = f"{marker}x{cnt}"
                break

    if SYMBOL_RUN_RE.search(sample):
        flags.append(f"{prefix}symbol_run")

    if REPLACEMENT_RUN_RE.search(sample):
        flags.append(f"{prefix}replacement_char_garble")

    tokens = TOKEN_RE.findall(sample)
    metrics["token_count_ws"] = len(tokens)
    if tokens:
        # Consecutive identical token run (excluding separator tokens).
        run_len = 1
        max_run = 1
        for i in range(1, len(tokens)):
            if tokens[i] == tokens[i - 1] and not SEPARATOR_TOKEN_RE.match(tokens[i]):
                run_len += 1
                if run_len > max_run:
                    max_run = run_len
            else:
                run_len = 1
        metrics["max_consecutive_token_run"] = max_run
        if max_run >= 6:
            flags.append(f"{prefix}repeated_token_run")

        # Consecutive identical word n-grams (k=2..12) repeated >= 4 times.
        found_word_ngram = False
        for k in range(2, 13):
            if len(tokens) < k * 4:
                break
            i = 0
            while i <= len(tokens) - k * 4:
                gram = tuple(tokens[i : i + k])
                if all(SEPARATOR_TOKEN_RE.match(tok) for tok in gram):
                    i += 1
                    continue
                reps = 1
                while i + (reps + 1) * k <= len(tokens) and tuple(
                    tokens[i + reps * k : i + (reps + 1) * k]
                ) == gram:
                    reps += 1
                if reps >= 4:
                    flags.append(f"{prefix}repeated_word_ngram")
                    metrics["repeated_word_ngram_k"] = k
                    metrics["repeated_word_ngram_reps"] = reps
                    found_word_ngram = True
                    break
                i += 1
            if found_word_ngram:
                break

        # Non-consecutive 5-gram repetition ratio.
        k_ratio = 5
        if len(tokens) >= 25:
            ngrams = [tuple(tokens[i : i + k_ratio]) for i in range(len(tokens) - k_ratio + 1)]
            dup_ratio = 1.0 - (len(set(ngrams)) / len(ngrams))
            metrics["ngram5_dup_ratio"] = round(dup_ratio, 4)
            if dup_ratio > 0.40:
                flags.append(f"{prefix}high_ngram_repetition_ratio")

        # Low unique token ratio on substantial responses.
        if len(tokens) >= 60:
            unique_ratio = len(set(tokens)) / len(tokens)
            metrics["unique_token_ratio"] = round(unique_ratio, 4)
            if unique_ratio < 0.20:
                flags.append(f"{prefix}low_unique_token_ratio")

    raw_bytes = sample.encode("utf-8")
    if len(raw_bytes) >= 256:
        comp_ratio = len(zlib.compress(raw_bytes, level=6)) / len(raw_bytes)
        metrics["zlib_compression_ratio"] = round(comp_ratio, 4)
        if comp_ratio < 0.14:
            flags.append(f"{prefix}abnormal_compression_ratio")

    return flags, metrics


def detect_loops(
    text: str,
    reasoning_content: str,
    finish_reason: str | None,
    error_message: str | None,
) -> tuple[list[str], dict[str, typing.Any]]:
    flags: list[str] = []
    metrics: dict[str, typing.Any] = {}

    if error_message is not None:
        flags.append("request_error")
    if finish_reason == "error":
        flags.append("finish_reason_error")

    if not text.strip() and not reasoning_content.strip():
        flags.append("empty_response")
        return flags, metrics

    if text:
        t_flags, t_metrics = _detect_sample_loops(text, prefix="")
        flags.extend(t_flags)
        metrics["content"] = t_metrics

    if reasoning_content:
        r_flags, r_metrics = _detect_sample_loops(reasoning_content, prefix="reasoning_")
        flags.extend(r_flags)
        metrics["reasoning"] = r_metrics

    return flags, metrics


def _parse_token_ids(raw: typing.Any) -> list[int] | None:
    if not isinstance(raw, list):
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(item)
    return out


def _finalize_result(
    *,
    text: str,
    reasoning_content: str,
    token_ids: list[int] | None,
    finish_reason: str | None,
    usage_completion_tokens: int | None,
    sse_chunk_count: int,
    elapsed_ms: float,
    ttft_ms: float,
    decode_elapsed_ms: float,
    error: str | None,
) -> CompletionResult:
    if usage_completion_tokens is not None:
        completion_tokens = usage_completion_tokens
        tokens_source = "usage"
    elif token_ids is not None:
        completion_tokens = len(token_ids)
        tokens_source = "token_ids"
    else:
        completion_tokens = sse_chunk_count
        tokens_source = "sse_chunks"

    elapsed_s = elapsed_ms / 1000.0
    tok_s = round(completion_tokens / elapsed_s, 3) if completion_tokens > 0 and elapsed_s > 0 else 0.0
    decode_s = decode_elapsed_ms / 1000.0
    if completion_tokens > 1 and decode_s > 0:
        decode_tok_s = round((completion_tokens - 1) / decode_s, 3)
    else:
        decode_tok_s = tok_s

    loop_flags, metrics = detect_loops(text, reasoning_content, finish_reason, error)
    return CompletionResult(
        text=text,
        reasoning_content=reasoning_content,
        token_ids=token_ids,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        tokens_source=tokens_source,
        elapsed_ms=round(elapsed_ms, 3),
        ttft_ms=round(ttft_ms, 3),
        tok_s=tok_s,
        decode_tok_s=decode_tok_s,
        text_sha256=sha256_text(text),
        reasoning_sha256=sha256_text(reasoning_content),
        token_ids_sha256=sha256_token_ids(token_ids),
        loop_flags=loop_flags,
        metrics=metrics,
        error=error,
    )


def _parse_non_stream_json(body: str, t0: float, t_end: float) -> CompletionResult:
    elapsed_ms = (t_end - t0) * 1000.0
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return _finalize_result(
            text="",
            reasoning_content="",
            token_ids=None,
            finish_reason="error",
            usage_completion_tokens=None,
            sse_chunk_count=0,
            elapsed_ms=elapsed_ms,
            ttft_ms=elapsed_ms,
            decode_elapsed_ms=0.0,
            error=f"invalid_json_response:{exc}",
        )

    if not isinstance(payload, dict):
        return _finalize_result(
            text="",
            reasoning_content="",
            token_ids=None,
            finish_reason="error",
            usage_completion_tokens=None,
            sse_chunk_count=0,
            elapsed_ms=elapsed_ms,
            ttft_ms=elapsed_ms,
            decode_elapsed_ms=0.0,
            error="json_response_not_object",
        )

    if isinstance(payload.get("error"), dict):
        err_msg = str(payload["error"].get("message") or payload["error"])
        return _finalize_result(
            text="",
            reasoning_content="",
            token_ids=None,
            finish_reason="error",
            usage_completion_tokens=None,
            sse_chunk_count=0,
            elapsed_ms=elapsed_ms,
            ttft_ms=elapsed_ms,
            decode_elapsed_ms=0.0,
            error=err_msg,
        )

    choices = payload.get("choices")
    text = ""
    reasoning = ""
    finish_reason: str | None = None
    token_ids: list[int] | None = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        ch0 = choices[0]
        fr = ch0.get("finish_reason")
        finish_reason = str(fr) if fr is not None else None
        token_ids = _parse_token_ids(ch0.get("token_ids"))
        msg = ch0.get("message")
        if isinstance(msg, dict):
            if isinstance(msg.get("content"), str):
                text = msg["content"]
            if isinstance(msg.get("reasoning_content"), str):
                reasoning = msg["reasoning_content"]
            if token_ids is None:
                token_ids = _parse_token_ids(msg.get("token_ids"))
        elif isinstance(ch0.get("text"), str):
            text = ch0["text"]

    usage_comp: int | None = None
    usage = payload.get("usage")
    if isinstance(usage, dict):
        ct = usage.get("completion_tokens")
        if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
            usage_comp = ct

    return _finalize_result(
        text=text,
        reasoning_content=reasoning,
        token_ids=token_ids,
        finish_reason=finish_reason,
        usage_completion_tokens=usage_comp,
        sse_chunk_count=0,
        elapsed_ms=elapsed_ms,
        ttft_ms=elapsed_ms,
        decode_elapsed_ms=0.0,
        error=None,
    )


def call_chat_completion(
    *,
    chat_url: str,
    model: str,
    spec: PromptSpec,
    api_key: str | None,
    timeout: float,
    stream: bool,
    enable_thinking: bool | None,
    return_token_ids: bool,
) -> CompletionResult:
    body_obj: dict[str, typing.Any] = {
        "model": model,
        "messages": spec.messages,
        "temperature": 0.0,
        "max_tokens": spec.max_tokens,
        "stream": stream,
    }
    if stream:
        body_obj["stream_options"] = {"include_usage": True}
    if enable_thinking is not None:
        body_obj["enable_thinking"] = enable_thinking
    if return_token_ids:
        body_obj["return_token_ids"] = True

    data = json.dumps(body_obj).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=data,
        headers=build_headers(api_key, json_body=True, accept_sse=stream),
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if not stream or "application/json" in content_type:
                raw_body = resp.read().decode("utf-8", errors="replace")
                return _parse_non_stream_json(raw_body, t0, time.perf_counter())

            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            finish_reason: str | None = None
            usage_comp: int | None = None
            token_ids: list[int] | None = None
            sse_chunks = 0
            t_first: float | None = None
            error_msg: str | None = None

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:]
                if payload_str.startswith(" "):
                    payload_str = payload_str[1:]
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except json.JSONDecodeError as exc:
                    error_msg = f"malformed_sse_json:{exc}"
                    finish_reason = "error"
                    break
                if not isinstance(chunk, dict):
                    error_msg = "sse_chunk_not_object"
                    finish_reason = "error"
                    break
                if isinstance(chunk.get("error"), dict):
                    error_msg = str(chunk["error"].get("message") or chunk["error"])
                    finish_reason = "error"
                    break
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    ct = usage.get("completion_tokens")
                    if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
                        usage_comp = ct
                choices = chunk.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    fr = ch0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)
                    tids = _parse_token_ids(ch0.get("token_ids"))
                    if tids is not None:
                        token_ids = tids
                    delta = ch0.get("delta")
                    emitted = False
                    if isinstance(delta, dict):
                        dc = delta.get("content")
                        if isinstance(dc, str) and dc:
                            text_parts.append(dc)
                            emitted = True
                        dr = delta.get("reasoning_content")
                        if isinstance(dr, str) and dr:
                            reasoning_parts.append(dr)
                            emitted = True
                    elif isinstance(ch0.get("text"), str) and ch0["text"]:
                        text_parts.append(ch0["text"])
                        emitted = True
                    if emitted:
                        if t_first is None:
                            t_first = time.perf_counter()
                        sse_chunks += 1

            t_end = time.perf_counter()
            elapsed_ms = (t_end - t0) * 1000.0
            ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else elapsed_ms
            decode_ms = ((t_end - t_first) * 1000.0) if t_first is not None else 0.0
            return _finalize_result(
                text="".join(text_parts),
                reasoning_content="".join(reasoning_parts),
                token_ids=token_ids,
                finish_reason=finish_reason,
                usage_completion_tokens=usage_comp,
                sse_chunk_count=sse_chunks,
                elapsed_ms=elapsed_ms,
                ttft_ms=ttft_ms,
                decode_elapsed_ms=decode_ms,
                error=error_msg,
            )
    except urllib.error.HTTPError as exc:
        t_end = time.perf_counter()
        err_body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        elapsed_ms = (t_end - t0) * 1000.0
        return _finalize_result(
            text="",
            reasoning_content="",
            token_ids=None,
            finish_reason="error",
            usage_completion_tokens=None,
            sse_chunk_count=0,
            elapsed_ms=elapsed_ms,
            ttft_ms=elapsed_ms,
            decode_elapsed_ms=0.0,
            error=f"http_{exc.code}:{err_body[:200]}",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        t_end = time.perf_counter()
        elapsed_ms = (t_end - t0) * 1000.0
        return _finalize_result(
            text="",
            reasoning_content="",
            token_ids=None,
            finish_reason="error",
            usage_completion_tokens=None,
            sse_chunk_count=0,
            elapsed_ms=elapsed_ms,
            ttft_ms=elapsed_ms,
            decode_elapsed_ms=0.0,
            error=f"request_failed:{exc}",
        )


def first_diff_preview(a: str, b: str, label_a: str, label_b: str, window: int = 40) -> dict[str, typing.Any]:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    start = max(0, idx - 12)
    return {
        "first_diff_index": idx,
        f"{label_a}_len": len(a),
        f"{label_b}_len": len(b),
        f"{label_a}_snippet": a[start : idx + window],
        f"{label_b}_snippet": b[start : idx + window],
    }


def outputs_match(
    text_a: str,
    reasoning_a: str,
    token_ids_a: list[int] | None,
    text_b: str,
    reasoning_b: str,
    token_ids_b: list[int] | None,
    label_a: str,
    label_b: str,
) -> tuple[bool, dict[str, typing.Any] | None]:
    if text_a != text_b:
        preview = first_diff_preview(text_a, text_b, label_a, label_b)
        preview["field"] = "content"
        return False, preview
    if reasoning_a != reasoning_b:
        preview = first_diff_preview(reasoning_a, reasoning_b, label_a, label_b)
        preview["field"] = "reasoning_content"
        return False, preview
    if token_ids_a is not None and token_ids_b is not None and token_ids_a != token_ids_b:
        limit = min(len(token_ids_a), len(token_ids_b))
        idx = 0
        while idx < limit and token_ids_a[idx] == token_ids_b[idx]:
            idx += 1
        return False, {
            "field": "token_ids",
            "first_diff_index": idx,
            f"{label_a}_len": len(token_ids_a),
            f"{label_b}_len": len(token_ids_b),
            f"{label_a}_snippet": token_ids_a[max(0, idx - 4) : idx + 8],
            f"{label_b}_snippet": token_ids_b[max(0, idx - 4) : idx + 8],
        }
    return True, None


def serialize_run(res: CompletionResult) -> dict[str, typing.Any]:
    return {
        "finish_reason": res.finish_reason,
        "completion_tokens": res.completion_tokens,
        "tokens_source": res.tokens_source,
        "elapsed_ms": res.elapsed_ms,
        "ttft_ms": res.ttft_ms,
        "tok_s": res.tok_s,
        "decode_tok_s": res.decode_tok_s,
        "text_sha256": res.text_sha256,
        "reasoning_sha256": res.reasoning_sha256,
        "token_ids_sha256": res.token_ids_sha256,
        "char_len": len(res.text),
        "reasoning_char_len": len(res.reasoning_content),
        "loop_flags": res.loop_flags,
        "metrics": res.metrics,
        "error": res.error,
    }


def write_json_file(path_str: str, payload: dict[str, typing.Any]) -> None:
    out_path = pathlib.Path(path_str)
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def run_verification(
    *,
    url: str,
    health_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    prompts: list[PromptSpec],
    timeout: float = 120.0,
    stream: bool = True,
    enable_thinking: bool | None = None,
    return_token_ids: bool = False,
    save_baseline_path: str | None = None,
    compare_baseline_path: str | None = None,
    toggles: dict[str, str | None] | None = None,
) -> dict[str, typing.Any]:
    chat_url, resolved_health_url = derive_endpoints(url, health_url)
    resolved_toggles = dict(toggles) if toggles is not None else {k: os.environ.get(k) for k in TRACKED_TOGGLE_VARS}
    failures: list[str] = []

    baseline_data: dict[str, typing.Any] | None = None
    baseline_prompts: dict[str, dict[str, typing.Any]] = {}
    baseline_toggles: dict[str, typing.Any] | None = None
    if compare_baseline_path is not None:
        bp = pathlib.Path(compare_baseline_path)
        if not bp.is_file():
            raise ValueError(f"Baseline file not found: {compare_baseline_path}")
        baseline_data = json.loads(bp.read_text(encoding="utf-8"))
        if not isinstance(baseline_data, dict) or not isinstance(baseline_data.get("prompts"), dict):
            raise ValueError(f"Invalid baseline JSON format: {compare_baseline_path}")
        baseline_prompts = baseline_data["prompts"]
        bt = baseline_data.get("toggles")
        baseline_toggles = bt if isinstance(bt, dict) else None

    health_before = fetch_health(resolved_health_url, api_key, timeout)
    ex_before = health_before.unsafe_excess_total
    if not health_before.ok:
        failures.append(f"health_before:{health_before.error}")

    resolved_model = model.strip() if isinstance(model, str) and model.strip() else (health_before.model or "default")
    max_tokens_echo = prompts[0].max_tokens if len({p.max_tokens for p in prompts}) == 1 else None

    prompt_results: list[dict[str, typing.Any]] = []
    baseline_save_prompts: dict[str, dict[str, typing.Any]] = {}
    health_after: HealthSnapshot | None = None

    if health_before.ok:
        for spec in prompts:
            r1 = call_chat_completion(
                chat_url=chat_url,
                model=resolved_model,
                spec=spec,
                api_key=api_key,
                timeout=timeout,
                stream=stream,
                enable_thinking=enable_thinking,
                return_token_ids=return_token_ids,
            )
            r2 = call_chat_completion(
                chat_url=chat_url,
                model=resolved_model,
                spec=spec,
                api_key=api_key,
                timeout=timeout,
                stream=stream,
                enable_thinking=enable_thinking,
                return_token_ids=return_token_ids,
            )
            match_r1_r2, diff_preview = outputs_match(
                r1.text,
                r1.reasoning_content,
                r1.token_ids,
                r2.text,
                r2.reasoning_content,
                r2.token_ids,
                "r1",
                "r2",
            )

            combined_flags: list[str] = []
            for f in r1.loop_flags:
                tag = f"r1:{f}"
                if tag not in combined_flags:
                    combined_flags.append(tag)
            for f in r2.loop_flags:
                tag = f"r2:{f}"
                if tag not in combined_flags:
                    combined_flags.append(tag)

            if not match_r1_r2:
                failures.append(f"{spec.id}:determinism_mismatch_r1_r2")
            if combined_flags:
                failures.append(f"{spec.id}:loop_flags({','.join(combined_flags)})")

            baseline_match: bool | None = None
            baseline_diff: dict[str, typing.Any] | None = None
            if baseline_data is not None:
                ref = baseline_prompts.get(spec.id)
                if not isinstance(ref, dict):
                    baseline_match = False
                    baseline_diff = {"field": "missing_in_baseline", "prompt_id": spec.id}
                    failures.append(f"{spec.id}:missing_in_baseline")
                else:
                    ref_text = ref.get("text")
                    ref_reasoning = ref.get("reasoning_content", "")
                    ref_tids = _parse_token_ids(ref.get("token_ids"))
                    if not isinstance(ref_text, str) or not isinstance(ref_reasoning, str):
                        baseline_match = False
                        baseline_diff = {"field": "invalid_baseline_entry", "prompt_id": spec.id}
                        failures.append(f"{spec.id}:invalid_baseline_entry")
                    else:
                        baseline_match, baseline_diff = outputs_match(
                            ref_text,
                            ref_reasoning,
                            ref_tids,
                            r1.text,
                            r1.reasoning_content,
                            r1.token_ids,
                            "baseline",
                            "current",
                        )
                        if not baseline_match:
                            failures.append(f"{spec.id}:baseline_mismatch")

            avg_tok_s = round((r1.tok_s + r2.tok_s) / 2.0, 3)
            avg_ttft_ms = round((r1.ttft_ms + r2.ttft_ms) / 2.0, 3)

            prompt_results.append(
                {
                    "id": spec.id,
                    "tok_s": avg_tok_s,
                    "ttft_ms": avg_ttft_ms,
                    "match_r1_r2": match_r1_r2,
                    "loop_flags": combined_flags,
                    "ex_before": ex_before,
                    "ex_after": None,
                    "r1": serialize_run(r1),
                    "r2": serialize_run(r2),
                    "diff_preview": diff_preview,
                    "baseline_match": baseline_match,
                    "baseline_diff_preview": baseline_diff,
                }
            )
            baseline_save_prompts[spec.id] = {
                "text": r1.text,
                "reasoning_content": r1.reasoning_content,
                "token_ids": r1.token_ids,
                "text_sha256": r1.text_sha256,
                "reasoning_sha256": r1.reasoning_sha256,
                "token_ids_sha256": r1.token_ids_sha256,
                "finish_reason": r1.finish_reason,
                "completion_tokens": r1.completion_tokens,
            }

        if baseline_data is not None:
            current_ids = {p.id for p in prompts}
            for extra_id in sorted(set(baseline_prompts.keys()) - current_ids):
                failures.append(f"{extra_id}:baseline_prompt_not_run")

        health_after = fetch_health(resolved_health_url, api_key, timeout)
        ex_after = health_after.unsafe_excess_total
        if not health_after.ok:
            failures.append(f"health_after:{health_after.error}")
        for entry in prompt_results:
            entry["ex_after"] = ex_after
    else:
        ex_after = None

    det_count = sum(1 for entry in prompt_results if entry["match_r1_r2"])
    loop_count = sum(1 for entry in prompt_results if entry["loop_flags"])
    baseline_mismatch_count = sum(1 for entry in prompt_results if entry["baseline_match"] is False)
    if baseline_data is not None:
        current_ids = {p.id for p in prompts}
        baseline_mismatch_count += len(set(baseline_prompts.keys()) - current_ids)

    mean_tok_s = (
        round(sum(entry["tok_s"] for entry in prompt_results) / len(prompt_results), 3)
        if prompt_results
        else 0.0
    )
    mean_ttft_ms = (
        round(sum(entry["ttft_ms"] for entry in prompt_results) / len(prompt_results), 3)
        if prompt_results
        else 0.0
    )

    if save_baseline_path is not None and health_before.ok and health_after is not None and health_after.ok:
        baseline_payload = {
            "schema_version": 1,
            "timestamp_utc": utc_now_iso(),
            "model": resolved_model,
            "temperature": 0.0,
            "toggles": resolved_toggles,
            "prompts": baseline_save_prompts,
        }
        write_json_file(save_baseline_path, baseline_payload)

    passed = len(failures) == 0
    receipt: dict[str, typing.Any] = {
        "schema_version": 1,
        "timestamp_utc": utc_now_iso(),
        "status": "pass" if passed else "fail",
        "passed": passed,
        "endpoint": {
            "url": chat_url,
            "health_url": resolved_health_url,
            "model": resolved_model,
            "stream": stream,
            "temperature": 0.0,
            "max_tokens": max_tokens_echo,
            "return_token_ids": return_token_ids,
        },
        "toggles": resolved_toggles,
        "health": {
            "ex_before": ex_before,
            "ex_after": ex_after,
            "before_ok": health_before.ok,
            "after_ok": health_after.ok if health_after is not None else False,
            "before_status": health_before.status_text,
            "after_status": health_after.status_text if health_after is not None else None,
            "before_error": health_before.error,
            "after_error": health_after.error if health_after is not None else "skipped_due_to_health_before_failure",
        },
        "ex_before": ex_before,
        "ex_after": ex_after,
        "baseline": {
            "compared_path": compare_baseline_path,
            "saved_path": save_baseline_path if (save_baseline_path and health_before.ok and health_after and health_after.ok) else None,
            "matched": (baseline_mismatch_count == 0) if baseline_data is not None else None,
            "diff_count": baseline_mismatch_count,
            "baseline_toggles": baseline_toggles,
        },
        "summary": {
            "prompt_count": len(prompt_results),
            "deterministic_count": det_count,
            "loop_flagged_count": loop_count,
            "baseline_mismatch_count": baseline_mismatch_count,
            "mean_tok_s": mean_tok_s,
            "mean_ttft_ms": mean_ttft_ms,
            "failures": failures,
        },
        "prompts": prompt_results,
    }
    return receipt


def _run_self_test() -> int:
    """In-process mock HTTP smoke test validating core gate assertions."""
    import tempfile

    state: dict[str, typing.Any] = {
        "health_seq": [0.0, 0.0],
        "health_idx": 0,
        "mode": "clean",
        "req_counts": {},
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: typing.Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            seq = state["health_seq"]
            idx = min(state["health_idx"], len(seq) - 1)
            ex = seq[idx]
            state["health_idx"] += 1
            body = json.dumps({"status": "ok", "model": "mock-neutr", "unsafe_excess_total": ex}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req_obj = json.loads(self.rfile.read(length).decode("utf-8"))
            key = req_obj["messages"][-1]["content"]
            cnt = state["req_counts"].get(key, 0)
            state["req_counts"][key] = cnt + 1
            mode = state["mode"]
            if mode == "clean":
                text = f"Verified deterministic answer for: {key[:48]}."
                fr = "stop"
            elif mode == "luet":
                text = "#luet" + "luet" * 16
                fr = "stop"
            elif mode == "hashes":
                text = "Output: " + "#" * 16
                fr = "stop"
            elif mode == "nondet":
                text = "Alpha answer." if cnt == 0 else "Beta answer."
                fr = "stop"
            else:
                text = "Shifted baseline answer."
                fr = "stop"
            body = json.dumps(
                {
                    "id": "cmpl-mock",
                    "object": "chat.completion",
                    "model": "mock-neutr",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fr}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        prompts = load_prompts(None, 256)
        with tempfile.TemporaryDirectory() as tmp:
            baseline_file = str(pathlib.Path(tmp) / "baseline.json")

            # 1. Clean pass + save baseline
            r_clean = run_verification(url=base_url, prompts=prompts, stream=False, save_baseline_path=baseline_file)
            assert r_clean["passed"] is True, r_clean["summary"]["failures"]

            # 2. #luet loop catch
            state.update({"health_seq": [0.0, 0.0], "health_idx": 0, "mode": "luet", "req_counts": {}})
            r_luet = run_verification(url=base_url, prompts=prompts[:1], stream=False)
            assert r_luet["passed"] is False and any("repeated_char_ngram" in f for f in r_luet["prompts"][0]["loop_flags"])

            # 3. #### run catch
            state.update({"health_seq": [0.0, 0.0], "health_idx": 0, "mode": "hashes", "req_counts": {}})
            r_hash = run_verification(url=base_url, prompts=prompts[:1], stream=False)
            assert r_hash["passed"] is False and any("hash_run" in f for f in r_hash["prompts"][0]["loop_flags"])

            # 4. R1 != R2 catch
            state.update({"health_seq": [0.0, 0.0], "health_idx": 0, "mode": "nondet", "req_counts": {}})
            r_nd = run_verification(url=base_url, prompts=prompts[:1], stream=False)
            assert r_nd["passed"] is False and r_nd["prompts"][0]["match_r1_r2"] is False

            # 5. unsafe_excess_total > 0 catch
            state.update({"health_seq": [0.0, 0.25], "health_idx": 0, "mode": "clean", "req_counts": {}})
            r_ex = run_verification(url=base_url, prompts=prompts[:1], stream=False)
            assert r_ex["passed"] is False and r_ex["ex_after"] == 0.25

            # 6. Baseline diff catch
            state.update({"health_seq": [0.0, 0.0], "health_idx": 0, "mode": "baseline_shift", "req_counts": {}})
            r_bd = run_verification(url=base_url, prompts=prompts, stream=False, compare_baseline_path=baseline_file)
            assert r_bd["passed"] is False and r_bd["baseline"]["matched"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    print("[verify_parity_and_determinism] SELF-TEST PASS (6/6 checks)")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify OpenAI-compatible neutr-engine parity, determinism, safety, and loop-free output."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8085", help="Base URL or /v1/chat/completions endpoint")
    parser.add_argument("--health-url", default=None, help="Explicit /health endpoint URL (defaults to <base>/health)")
    parser.add_argument("--model", default=None, help="Model name (defaults to /health model field or 'default')")
    parser.add_argument("--api-key-file", default=None, help="Path to file containing Bearer API token")
    parser.add_argument("--api-key-env", default=None, help="Environment variable holding Bearer API token")
    parser.add_argument("--prompts-file", default=None, help="Optional JSON file overriding the 6 built-in prompts")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Default max_tokens per completion (default: 1024)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds (default: 120)")
    parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (uses JSON completions)")
    parser.add_argument("--return-token-ids", action="store_true", help="Request return_token_ids for exact ID comparison")
    parser.add_argument(
        "--enable-thinking",
        choices=("true", "false"),
        default=None,
        help="Optional enable_thinking override sent in request payload",
    )
    parser.add_argument("--save-baseline", default=None, help="Write baseline JSON for cross-toggle parity diffs")
    parser.add_argument("--compare-baseline", default=None, help="Compare outputs against a saved baseline JSON")
    parser.add_argument("--toggles-env", default="", help="Extra comma-separated env var names to record in receipt")
    parser.add_argument("--toggle", action="append", default=[], help="Explicit KEY=VAL toggle metadata (repeatable)")
    parser.add_argument("--out", default=None, help="Path to write JSON verification receipt")
    parser.add_argument("--self-test", action="store_true", help="Run built-in in-process mock HTTP self-test")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return _run_self_test()

    if args.max_tokens <= 0:
        print("[verify_parity_and_determinism] ERROR: --max-tokens must be > 0", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("[verify_parity_and_determinism] ERROR: --timeout must be > 0", file=sys.stderr)
        return 2

    try:
        api_key = load_api_key(args.api_key_file, args.api_key_env)
        prompts = load_prompts(args.prompts_file, args.max_tokens)
        extra_toggles = [x.strip() for x in args.toggles_env.split(",") if x.strip()]
        toggles = collect_toggles(extra_toggles, args.toggle)
        enable_thinking = None if args.enable_thinking is None else (args.enable_thinking == "true")
        receipt = run_verification(
            url=args.url,
            health_url=args.health_url,
            model=args.model,
            api_key=api_key,
            prompts=prompts,
            timeout=args.timeout,
            stream=not args.no_stream,
            enable_thinking=enable_thinking,
            return_token_ids=args.return_token_ids,
            save_baseline_path=args.save_baseline,
            compare_baseline_path=args.compare_baseline,
            toggles=toggles,
        )
    except ValueError as exc:
        print(f"[verify_parity_and_determinism] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out:
        write_json_file(args.out, receipt)

    summary = receipt["summary"]
    print(
        f"[verify_parity_and_determinism] status={receipt['status']} "
        f"prompts={summary['prompt_count']} det={summary['deterministic_count']} "
        f"loops={summary['loop_flagged_count']} baseline_diffs={summary['baseline_mismatch_count']} "
        f"ex_before={receipt['ex_before']} ex_after={receipt['ex_after']} "
        f"mean_tok_s={summary['mean_tok_s']} mean_ttft_ms={summary['mean_ttft_ms']}"
    )
    if not receipt["passed"]:
        for failure in summary["failures"]:
            print(f"  FAIL: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
