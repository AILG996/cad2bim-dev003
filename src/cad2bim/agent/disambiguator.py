# -*- coding: utf-8 -*-
"""
Constrained 4-Tool Dual-Mode Disambiguator (`offline_deterministic` / `openai_compatible`)
for `cad2bim.agent`.

Architectural & Compliance Guarantees:
1. ZERO Coordinate Generation: Neither deterministic solvers nor online LLM hooks may ever
   emit raw geometry coordinates (`profile_mm`, `vertices_mm`, `faces`, `centerline_mm`,
   `holes_mm`, `void_profile_mm`) or imperative IFC scripts.
2. Finite-Candidate Guard: Every online LLM choice MUST be a verified member of the finite
   candidate set (semantic role enum, schedule candidate list, elevation candidate list, or
   axis cluster IDs). Any out-of-candidate hallucination or geometry-field smuggling is
   rejected, logged, and transparently falls back to deterministic resolution.
3. Offline-First Zero-Network Guarantee: Default `mode="offline_deterministic"` requires zero
   API keys and makes zero network calls. `mode="openai_compatible"` also makes zero network
   calls and falls back cleanly whenever `CAD2BIM_LLM_BASE_URL` / `CAD2BIM_LLM_API_KEY` /
   `CAD2BIM_LLM_MODEL` are unset.
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Iterable, Mapping
import urllib.error
import urllib.parse
import urllib.request

from cad2bim.agent.ledger import FORBIDDEN_GEOMETRY_FIELDS

VALID_LAYER_ROLES: tuple[str, ...] = (
    "grid_line",
    "grid_bubble",
    "wall",
    "column",
    "beam",
    "beam_text",
    "slab_text",
    "opening",
    "stair",
    "railing",
    "unknown",
)
VALID_LAYER_ROLE_SET: frozenset[str] = frozenset(VALID_LAYER_ROLES)

VALID_MODES: frozenset[str] = frozenset({"offline_deterministic", "openai_compatible"})

VALID_RELATION_DECISIONS: frozenset[str] = frozenset({"choose", "keep", "requery", "abstain"})

VALID_REQUERY_REQUESTS: frozenset[str] = frozenset({
    "section_through_opening",
    "same_mark_elevation",
    "adjacent_storey_opening",
    "schedule_row_lookup",
})

ALLOWED_RELATION_RESPONSE_KEYS: frozenset[str] = frozenset({
    "issue_id",
    "decision",
    "choice_id",
    "evidence_ids",
    "request",
    "rationale",
})

_FORBIDDEN_CODE_RE = re.compile(
    r"(?:\bdef\s+|\bimport\s+|ifcopenshell|create_entity|```|\bexec\s*\(|\beval\s*\(|__import__|\blambda\s+)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Multi-Provider OpenAI-Compatible Router (DeepSeek default + free mixing)
# ---------------------------------------------------------------------------

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"

KNOWN_SECRET_ENV_VARS: tuple[str, ...] = (
    "CAD2BIM_LLM_API_KEY",
    "CAD2BIM_VLM_API_KEY",
    "CAD2BIM_TABLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LOCAL_LLM_API_KEY",
)

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "base_url": DEFAULT_DEEPSEEK_BASE_URL,
        "default_model": DEFAULT_DEEPSEEK_MODEL,
        "vision_model": DEFAULT_DEEPSEEK_MODEL,
        "table_model": DEFAULT_DEEPSEEK_MODEL,
        "env_keys": ("DEEPSEEK_API_KEY",),
        "supports_vision": True,
        "requires_key": True,
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "vision_model": "qwen2.5-vl-72b-instruct",
        "table_model": "qwen-plus",
        "env_keys": ("DASHSCOPE_API_KEY",),
        "supports_vision": True,
        "requires_key": True,
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "vision_model": "gpt-4o-mini",
        "table_model": "gpt-4o-mini",
        "env_keys": ("OPENAI_API_KEY",),
        "supports_vision": True,
        "requires_key": True,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "vision_model": "gemini-2.5-flash",
        "table_model": "gemini-2.5-flash",
        "env_keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "supports_vision": True,
        "requires_key": True,
    },
    "local": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5vl:7b",
        "vision_model": "qwen2.5vl:7b",
        "table_model": "qwen2.5:7b",
        "env_keys": ("LOCAL_LLM_API_KEY",),
        "supports_vision": True,
        "requires_key": False,
    },
}

_SECRET_PATTERN_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{12,}"),
)

_VISION_REJECT_MARKERS: tuple[str, ...] = (
    "image_url",
    "multimodal",
    "vision",
    "does not support image",
    "unsupported image",
    "content must be a string",
    "unknown variant `image_url`",
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def scrub_secrets(
    text: Any,
    *,
    extra_secrets: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
) -> str:
    """Redact API keys and bearer tokens from any log, error message, or response text."""
    out = str(text if text is not None else "")
    if not out:
        return out
    env_map = os.environ if env is None else env
    candidates: list[str] = []
    for var in KNOWN_SECRET_ENV_VARS:
        val = str(env_map.get(var, "") or "").strip()
        if len(val) >= 6:
            candidates.append(val)
    for sec in extra_secrets:
        val = str(sec or "").strip()
        if len(val) >= 6:
            candidates.append(val)
    # Longest first avoids partial residual leakage when one secret prefixes another.
    for val in sorted(set(candidates), key=len, reverse=True):
        if val in out:
            out = out.replace(val, "[REDACTED]")
    for pat in _SECRET_PATTERN_RES:
        if pat.pattern.startswith("Bearer"):
            out = pat.sub("Bearer [REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset({
    "api_key",
    "apikey",
    "key",
    "token",
    "access_token",
    "secret",
    "auth",
})


def _redact_url(url: str, *, extra_secrets: Iterable[str] = (), env: Mapping[str, str] | None = None) -> str:
    """Redact userinfo credentials, sensitive query parameters, and known secrets from a URL."""
    raw = str(url or "").strip()
    if not raw:
        return raw
    try:
        parts = urllib.parse.urlsplit(raw)
        netloc = parts.netloc
        if "@" in netloc:
            netloc = "[REDACTED]@" + netloc.rsplit("@", 1)[1]
        query = parts.query
        if query:
            pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
            redacted_pairs = [
                (k, "[REDACTED]" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
                for k, v in pairs
            ]
            query = urllib.parse.urlencode(redacted_pairs, safe="[]")
        rebuilt = urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    except Exception:
        rebuilt = raw
    return scrub_secrets(rebuilt, extra_secrets=extra_secrets, env=env)


def _url_origin(url: str) -> tuple[str, str, int | None] | None:
    raw = str(url or "").strip()
    if not raw:
        return None
    try:
        parts = urllib.parse.urlsplit(raw)
        host = (parts.hostname or "").lower()
        if not parts.scheme or not host:
            return None
        return (parts.scheme.lower(), host, parts.port)
    except Exception:
        return None


def _scrub_nested_strings(obj: Any, secrets: list[str], env: Mapping[str, str]) -> Any:
    if isinstance(obj, str):
        return scrub_secrets(obj, extra_secrets=secrets, env=env)
    if isinstance(obj, list):
        return [_scrub_nested_strings(item, secrets, env) for item in obj]
    if isinstance(obj, dict):
        return {
            (scrub_secrets(k, extra_secrets=secrets, env=env) if isinstance(k, str) else k): _scrub_nested_strings(
                v, secrets, env
            )
            for k, v in obj.items()
        }
    return obj


def _preset_from_base_url(base_url: str) -> str:
    """Classify provider identity strictly by parsed hostname (never path/query substrings)."""
    raw = str(base_url or "").strip()
    if not raw:
        return ""
    try:
        host = (urllib.parse.urlsplit(raw).hostname or "").lower()
    except Exception:
        return "custom"
    if not host:
        return "custom"
    if host == "api.deepseek.com":
        return "deepseek"
    if host == "dashscope.aliyuncs.com":
        return "qwen"
    if host == "api.openai.com":
        return "openai"
    if host == "generativelanguage.googleapis.com":
        return "gemini"
    if host in {"127.0.0.1", "localhost", "::1"}:
        return "local"
    return "custom"


def _infer_preset_from_url_or_model(base_url: str, model: str) -> str:
    """
    Determine target provider preset:
    - When `base_url` is explicit, trust ONLY the parsed hostname so a model name or URL path
      cannot spoof another provider and hijack its env API key.
    - Otherwise infer from known model name tokens (or "" when neither is specified).
    """
    if str(base_url or "").strip():
        return _preset_from_base_url(base_url)
    m = str(model or "").lower()
    if "deepseek" in m:
        return "deepseek"
    if "qwen" in m:
        return "qwen"
    if "gemini" in m:
        return "gemini"
    if m.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return ""


def _lookup_preset_env_key(preset_name: str, env: Mapping[str, str]) -> tuple[str, str]:
    preset = PROVIDER_PRESETS.get(preset_name)
    if not preset:
        return ("", "")
    for var in preset.get("env_keys", ()):
        val = _env_get(env, var)
        if val:
            return (val, var)
    return ("", "")


def _preset_model_for_role(preset_name: str, role: str) -> str:
    preset = PROVIDER_PRESETS.get(preset_name, PROVIDER_PRESETS["deepseek"])
    if role == "vision":
        return str(preset.get("vision_model") or preset["default_model"])
    if role == "table":
        return str(preset.get("table_model") or preset["default_model"])
    return str(preset["default_model"])


@dataclass
class ProviderConfig:
    """Configuration for one OpenAI-compatible LLM/VLM endpoint (never prints secrets)."""

    name: str
    base_url: str
    api_key: str = field(default="", repr=False)
    model: str = ""
    supports_vision: bool = True
    role: str = "default"
    timeout_s: float = 30.0
    source: str = ""

    @property
    def has_key(self) -> bool:
        return bool(str(self.api_key or "").strip())

    @property
    def is_configured(self) -> bool:
        if not (str(self.base_url or "").strip() and str(self.model or "").strip()):
            return False
        if self.name == "local":
            return True
        return self.has_key

    def to_redacted_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_url": _redact_url(
                self.base_url,
                extra_secrets=(self.api_key,) if self.api_key else (),
            ),
            "model": self.model,
            "has_key": self.has_key,
            "supports_vision": bool(self.supports_vision),
            "role": self.role,
            "timeout_s": float(self.timeout_s),
            "source": self.source,
        }


def _env_get(env: Mapping[str, str], key: str) -> str:
    return str(env.get(key, "") or "").strip()


def _resolve_base_provider(role: str, env: Mapping[str, str]) -> ProviderConfig | None:
    """
    Resolve the default/text provider without cross-binding API keys across providers:
    - Explicit `CAD2BIM_LLM_API_KEY` binds to the configured URL/model (including custom hosts).
    - Provider env vars (`DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `DASHSCOPE_API_KEY`,
      `GEMINI_API_KEY`/`GOOGLE_API_KEY`) bind ONLY when the target host/model matches that provider.
    - Arbitrary custom `CAD2BIM_LLM_BASE_URL` without `CAD2BIM_LLM_API_KEY` returns `None`.
    """
    llm_key = _env_get(env, "CAD2BIM_LLM_API_KEY")
    llm_url = _env_get(env, "CAD2BIM_LLM_BASE_URL")
    llm_model = _env_get(env, "CAD2BIM_LLM_MODEL")
    target = _infer_preset_from_url_or_model(llm_url, llm_model)

    api_key = ""
    key_source = ""
    inferred_preset = ""

    if llm_key:
        api_key = llm_key
        key_source = "CAD2BIM_LLM_API_KEY"
        inferred_preset = target if target else "deepseek"
    elif target == "custom":
        # Never send another provider's secret to an arbitrary custom base URL.
        return None
    elif target == "local":
        api_key, key_var = _lookup_preset_env_key("local", env)
        key_source = key_var or "CAD2BIM_LLM_BASE_URL"
        inferred_preset = "local"
    elif target in PROVIDER_PRESETS:
        api_key, key_var = _lookup_preset_env_key(target, env)
        if not api_key:
            return None
        key_source = key_var
        inferred_preset = target
    else:
        # Neither URL nor model specified: pick DeepSeek default, then OpenAI.
        for candidate_preset in ("deepseek", "openai"):
            cand_key, cand_var = _lookup_preset_env_key(candidate_preset, env)
            if cand_key:
                api_key = cand_key
                key_source = cand_var
                inferred_preset = candidate_preset
                break
        if not inferred_preset:
            return None

    if inferred_preset == "custom":
        base_url = llm_url
        model = llm_model
        final_name = "custom"
    else:
        preset = PROVIDER_PRESETS.get(inferred_preset, PROVIDER_PRESETS["deepseek"])
        base_url = llm_url or str(preset["base_url"])
        model = llm_model or _preset_model_for_role(inferred_preset, role)
        final_name = _infer_preset_from_url_or_model(base_url, model) or inferred_preset

    cfg = ProviderConfig(
        name=final_name,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        supports_vision=bool(PROVIDER_PRESETS.get(final_name, {}).get("supports_vision", True)),
        role=role,
        source=key_source,
    )
    return cfg if cfg.is_configured else None


def _resolve_role_override(role: str, env: Mapping[str, str]) -> ProviderConfig | None:
    """
    Resolve optional `CAD2BIM_VLM_*` (`role='vision'`) or `CAD2BIM_TABLE_*` (`role='table'`)
    override without ever leaking one provider's env secret to another provider or custom host.
    """
    if role == "vision":
        prefix = "CAD2BIM_VLM"
    elif role == "table":
        prefix = "CAD2BIM_TABLE"
    else:
        return None

    r_key = _env_get(env, f"{prefix}_API_KEY")
    r_url = _env_get(env, f"{prefix}_BASE_URL")
    r_model = _env_get(env, f"{prefix}_MODEL")
    if not (r_key or r_url or r_model):
        return None

    target = _infer_preset_from_url_or_model(r_url, r_model)
    llm_key = _env_get(env, "CAD2BIM_LLM_API_KEY")
    llm_url = _env_get(env, "CAD2BIM_LLM_BASE_URL")
    llm_model = _env_get(env, "CAD2BIM_LLM_MODEL")
    base_target = _infer_preset_from_url_or_model(llm_url, llm_model) or "deepseek"

    api_key = ""
    key_source = f"{prefix}_OVERRIDE"
    inferred = target

    if r_key:
        api_key = r_key
        key_source = f"{prefix}_API_KEY"
        inferred = target if target else "deepseek"
    elif target == "custom":
        # Allow inheriting CAD2BIM_LLM_API_KEY ONLY when targeting the exact same custom origin.
        r_origin = _url_origin(r_url)
        llm_origin = _url_origin(llm_url)
        if llm_key and r_origin is not None and r_origin == llm_origin:
            api_key = llm_key
            key_source = "CAD2BIM_LLM_API_KEY"
        else:
            return None
    elif target == "local":
        api_key, key_var = _lookup_preset_env_key("local", env)
        key_source = key_var or "local"
        inferred = "local"
    elif target in PROVIDER_PRESETS:
        # Strict same-provider key binding only.
        api_key, key_var = _lookup_preset_env_key(target, env)
        if api_key:
            key_source = key_var
        elif (
            llm_key
            and target == base_target
            and (not r_url or _url_origin(r_url) == _url_origin(llm_url))
        ):
            api_key = llm_key
            key_source = "CAD2BIM_LLM_API_KEY"
        else:
            return None
    else:
        return None

    if inferred == "custom":
        base_url = r_url
        model = r_model
        name = "custom"
    else:
        preset = PROVIDER_PRESETS.get(inferred, PROVIDER_PRESETS["deepseek"])
        base_url = r_url or str(preset["base_url"])
        model = r_model or _preset_model_for_role(inferred, role)
        name = _infer_preset_from_url_or_model(base_url, model) or inferred

    cfg = ProviderConfig(
        name=name,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        supports_vision=bool(PROVIDER_PRESETS.get(name, {}).get("supports_vision", True)),
        role=role,
        source=f"{prefix}:{key_source}",
    )
    return cfg if cfg.is_configured else None


def _parse_fallback_providers(role: str, env: Mapping[str, str]) -> list[ProviderConfig]:
    """Parse `CAD2BIM_LLM_FALLBACK_PROVIDERS` (JSON list or comma-separated preset names)."""
    raw = _env_get(env, "CAD2BIM_LLM_FALLBACK_PROVIDERS")
    if not raw:
        return []

    items: list[Any]
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else []
        except Exception:
            items = []
    else:
        items = [tok.strip() for tok in raw.split(",") if tok.strip()]

    out: list[ProviderConfig] = []
    for entry in items:
        if isinstance(entry, str):
            pname = entry.strip().lower()
            preset = PROVIDER_PRESETS.get(pname)
            if not preset:
                continue
            api_key = ""
            src = f"fallback:{pname}"
            for ev in preset["env_keys"]:
                cand = _env_get(env, ev)
                if cand:
                    api_key = cand
                    src = f"fallback:{pname}:{ev}"
                    break
            cfg = ProviderConfig(
                name=pname,
                base_url=str(preset["base_url"]).rstrip("/"),
                api_key=api_key,
                model=_preset_model_for_role(pname, role),
                supports_vision=bool(preset.get("supports_vision", True)),
                role=role,
                source=src,
            )
            if cfg.is_configured:
                out.append(cfg)
        elif isinstance(entry, dict):
            pname = str(entry.get("name") or "custom").strip().lower()
            preset = PROVIDER_PRESETS.get(pname, {})
            base_url = str(entry.get("base_url") or preset.get("base_url") or "").strip().rstrip("/")
            model = str(entry.get("model") or (preset and _preset_model_for_role(pname, role)) or "").strip()
            api_key = str(entry.get("api_key") or "").strip()
            if not api_key and entry.get("api_key_env"):
                api_key = _env_get(env, str(entry["api_key_env"]).strip())
            if not api_key and preset and _preset_from_base_url(base_url) == pname:
                for ev in preset.get("env_keys", ()):
                    cand = _env_get(env, ev)
                    if cand:
                        api_key = cand
                        break
            supports_vision = bool(entry.get("supports_vision", preset.get("supports_vision", True)))
            cfg = ProviderConfig(
                name=pname,
                base_url=base_url,
                api_key=api_key,
                model=model,
                supports_vision=supports_vision,
                role=role,
                timeout_s=float(entry.get("timeout_s", 30.0) or 30.0),
                source=f"fallback_json:{pname}",
            )
            if cfg.is_configured:
                out.append(cfg)
    return out


def resolve_provider_stack(
    role: str = "default",
    *,
    env: Mapping[str, str] | None = None,
) -> list[ProviderConfig]:
    """
    Resolve the ordered OpenAI-compatible provider stack for `role` (`default`/`text`/`vision`/`table`).
    Default chain uses `CAD2BIM_LLM_API_KEY` -> `DEEPSEEK_API_KEY` -> `OPENAI_API_KEY`,
    with optional `CAD2BIM_VLM_*` / `CAD2BIM_TABLE_*` free-mixing overrides and
    `CAD2BIM_LLM_FALLBACK_PROVIDERS`.
    """
    env_map = os.environ if env is None else env
    norm_role = str(role or "default").strip().lower()
    if norm_role not in {"default", "text", "vision", "table"}:
        norm_role = "default"

    ordered: list[ProviderConfig] = []
    override = _resolve_role_override(norm_role, env_map)
    if override is not None:
        ordered.append(override)

    base = _resolve_base_provider(norm_role, env_map)
    if base is not None:
        ordered.append(base)
    elif norm_role == "vision" and override is None:
        # If no default LLM key exists, check vision-capable preset keys (DashScope/Gemini).
        for pname in ("qwen", "gemini"):
            preset = PROVIDER_PRESETS[pname]
            for ev in preset["env_keys"]:
                cand = _env_get(env_map, ev)
                if cand:
                    ordered.append(
                        ProviderConfig(
                            name=pname,
                            base_url=str(preset["base_url"]).rstrip("/"),
                            api_key=cand,
                            model=_preset_model_for_role(pname, "vision"),
                            supports_vision=True,
                            role="vision",
                            source=ev,
                        )
                    )
                    break
            if ordered:
                break

    ordered.extend(_parse_fallback_providers(norm_role, env_map))

    deduped: list[ProviderConfig] = []
    seen: set[tuple[str, str]] = set()
    for cfg in ordered:
        if not cfg.is_configured:
            continue
        key = (cfg.base_url.rstrip("/").lower(), cfg.model.strip())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cfg)
    return deduped


def describe_provider_stack(*, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return a secret-redacted description of configured provider stacks (`has_key` only)."""
    env_map = os.environ if env is None else env
    return {
        "secrets_redacted": True,
        "env_key_presence": {var: bool(_env_get(env_map, var)) for var in KNOWN_SECRET_ENV_VARS},
        "fallback_env_configured": bool(_env_get(env_map, "CAD2BIM_LLM_FALLBACK_PROVIDERS")),
        "roles": {
            role: [cfg.to_redacted_dict() for cfg in resolve_provider_stack(role, env=env_map)]
            for role in ("default", "vision", "table")
        },
    }


def _encode_image_to_data_url(item: str | bytes | bytearray | Path) -> str:
    """Encode local image path/bytes into an OpenAI-compatible `data:image/...;base64,...` URL."""
    if isinstance(item, str) and item.startswith("data:image/"):
        return item
    if isinstance(item, (bytes, bytearray)):
        raw = bytes(item)
    else:
        raw = Path(item).read_bytes()
    mime = "image/png"
    if raw[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw[:8] == b"\x89PNG\r\n\x1a\n":
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_json_object_text(content: Any) -> dict[str, Any] | None:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return None
    stripped = content.strip()
    if not stripped:
        return None
    fence_m = _JSON_FENCE_RE.match(stripped)
    if fence_m:
        stripped = fence_m.group(1).strip()
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Fallback: extract outermost JSON object if wrapped in stray commentary
        first = stripped.find("{")
        last = stripped.rfind("}")
        if first != -1 and last > first:
            try:
                obj = json.loads(stripped[first : last + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


class MultiProviderClient:
    """
    Multi-provider OpenAI-compatible multimodal JSON client with role-based free mixing
    (`default`/`text`, `vision`, `table`), ordered fallback on HTTP 404/429/5xx or
    image-url rejection, secret scrubbing, and zero-network `offline_deterministic` mode.
    """

    def __init__(
        self,
        *,
        providers: list[ProviderConfig] | None = None,
        role: str = "default",
        mode: str = "openai_compatible",
        timeout_s: float = 30.0,
        transport: Callable[[urllib.request.Request, float], tuple[int, str]] | None = None,
        env: Mapping[str, str] | None = None,
        allow_image_fallback: bool = False,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")
        self._explicit_providers = list(providers) if providers is not None else None
        self.default_role = str(role or "default").strip().lower()
        self.mode = mode
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._env = os.environ if env is None else env
        self.allow_image_fallback = bool(allow_image_fallback)
        self.call_history: list[dict[str, Any]] = []
        self.last_meta: dict[str, Any] = {}
        self._telemetry: dict[str, int] = {
            "relation_calls": 0,
            "vision_calls": 0,
            "table_calls": 0,
            "http_attempts": 0,
        }

    def telemetry_counters(self) -> dict[str, int]:
        """Return a snapshot of per-role call counters and actual HTTP attempt count."""
        return dict(self._telemetry)

    def _get_stack(self, role: str) -> list[ProviderConfig]:
        if self._explicit_providers is not None:
            return [p for p in self._explicit_providers if p.is_configured]
        return resolve_provider_stack(role or self.default_role, env=self._env)

    @property
    def model(self) -> str:
        stack = self._get_stack(self.default_role)
        return stack[0].model if stack else ""

    def is_configured(self, role: str | None = None) -> bool:
        if self.mode == "offline_deterministic":
            return False
        return bool(self._get_stack(role or self.default_role))

    def describe(self) -> dict[str, Any]:
        if self._explicit_providers is None:
            return describe_provider_stack(env=self._env)
        return {
            "secrets_redacted": True,
            "mode": self.mode,
            "roles": {
                self.default_role: [p.to_redacted_dict() for p in self._explicit_providers],
            },
        }

    def _default_http_call(self, req: urllib.request.Request, timeout_s: float) -> tuple[int, str]:
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                return status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = str(exc.reason or "")
            return int(exc.code), err_body

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        images: list[str | bytes] | None = None,
        role: str = "default",
        timeout_s: float = 30.0,
        allow_image_fallback: bool | None = None,
    ) -> dict[str, Any]:
        """
        Issue a constrained multimodal JSON completion request across the resolved provider stack.
        When `images` are attached and `allow_image_fallback` (defaulting to
        `self.allow_image_fallback`, which defaults to `False`) is falsy, retries are strictly
        restricted to the primary provider (index 0) so raw PNGs never forward cross-provider.
        Returns a metadata-wrapped dict (`ok`, `abstained`, `data`, `provider_used`, `model_used`,
        `latency_ms`, `fallback_used`, `attempts`, `reason`, `usage`). NEVER raises on
        HTTP/network failure and NEVER leaks API keys.
        """
        t0 = time.perf_counter()
        eff_role = str(role or self.default_role or "default").strip().lower()
        eff_allow_image_fallback = (
            self.allow_image_fallback if allow_image_fallback is None else bool(allow_image_fallback)
        )
        if self.mode == "offline_deterministic":
            res = {
                "ok": False,
                "abstained": True,
                "reason": "offline_deterministic_mode",
                "data": None,
                "provider_used": None,
                "model_used": None,
                "latency_ms": 0.0,
                "fallback_used": False,
                "attempts": [],
                "usage": None,
            }
            self.last_meta = dict(res)
            return res

        stack = self._get_stack(eff_role)
        all_secrets = [cfg.api_key for cfg in stack if cfg.api_key]
        if not stack:
            res = {
                "ok": False,
                "abstained": True,
                "reason": "no_configured_provider",
                "data": None,
                "provider_used": None,
                "model_used": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "fallback_used": False,
                "attempts": [],
                "usage": None,
            }
            self.last_meta = dict(res)
            return res

        encoded_images: list[str] = []
        if images:
            for img in images:
                try:
                    encoded_images.append(_encode_image_to_data_url(img))
                except Exception as exc:
                    err_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=all_secrets, env=self._env)
                    res = {
                        "ok": False,
                        "abstained": True,
                        "reason": f"image_encode_failed:{err_msg}",
                        "data": None,
                        "provider_used": None,
                        "model_used": None,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "fallback_used": False,
                        "attempts": [],
                        "usage": None,
                    }
                    self.last_meta = dict(res)
                    return res

        user_content: Any
        if encoded_images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": str(user_prompt)}]
            for data_url in encoded_images:
                parts.append({"type": "image_url", "image_url": {"url": data_url}})
            user_content = parts
        else:
            user_content = str(user_prompt)

        restrict_single_vision = bool(encoded_images) and not eff_allow_image_fallback
        iter_stack = stack[:1] if restrict_single_vision else stack

        eff_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        attempts: list[dict[str, Any]] = []
        call_fn = self._transport if self._transport is not None else self._default_http_call
        role_counted = False
        last_usage: dict[str, int] | None = None

        for idx, cfg in enumerate(iter_stack):
            if encoded_images and not cfg.supports_vision:
                attempts.append({
                    "provider": cfg.name,
                    "model": cfg.model,
                    "status_code": None,
                    "error": "skipped_no_vision_support",
                })
                continue

            endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"
            body = json.dumps(
                {
                    "model": cfg.model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": str(system_prompt)},
                        {"role": "user", "content": user_content},
                    ],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if cfg.api_key:
                headers["Authorization"] = f"Bearer {cfg.api_key}"
            req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")

            self._telemetry["http_attempts"] += 1
            if not role_counted:
                role_counted = True
                if encoded_images:
                    self._telemetry["vision_calls"] += 1
                elif eff_role == "table":
                    self._telemetry["table_calls"] += 1
                elif eff_role in {"default", "relation", "text"}:
                    self._telemetry["relation_calls"] += 1

            try:
                status_code, raw_body = call_fn(req, eff_timeout)
            except Exception as exc:
                safe_err = scrub_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=all_secrets, env=self._env)
                attempts.append({
                    "provider": cfg.name,
                    "model": cfg.model,
                    "status_code": None,
                    "error": safe_err[:240],
                })
                continue

            safe_body = scrub_secrets(raw_body, extra_secrets=all_secrets, env=self._env)
            if int(status_code) >= 400:
                lower_body = safe_body.lower()
                is_vision_reject = bool(encoded_images and any(m in lower_body for m in _VISION_REJECT_MARKERS))
                err_tag = "image_url_rejected" if is_vision_reject else f"http_{status_code}"
                attempts.append({
                    "provider": cfg.name,
                    "model": cfg.model,
                    "status_code": int(status_code),
                    "error": f"{err_tag}:{safe_body[:200]}",
                })
                continue

            try:
                envelope = json.loads(raw_body)
                msg_content = envelope.get("choices", [{}])[0].get("message", {}).get("content", "")
            except Exception as exc:
                attempts.append({
                    "provider": cfg.name,
                    "model": cfg.model,
                    "status_code": int(status_code),
                    "error": f"bad_response_envelope:{type(exc).__name__}",
                })
                continue

            usage_summary: dict[str, int] | None = None
            raw_usage = envelope.get("usage") if isinstance(envelope, dict) else None
            if isinstance(raw_usage, dict):
                extracted_u: dict[str, int] = {}
                for uk in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens"):
                    uv = raw_usage.get(uk)
                    if isinstance(uv, int) and not isinstance(uv, bool):
                        extracted_u[uk] = uv
                if extracted_u:
                    usage_summary = extracted_u
                    last_usage = extracted_u

            parsed_obj = _parse_json_object_text(msg_content)
            if parsed_obj is None:
                attempts.append({
                    "provider": cfg.name,
                    "model": cfg.model,
                    "status_code": int(status_code),
                    "error": "non_json_model_content",
                })
                continue

            clean_obj = _scrub_nested_strings(parsed_obj, all_secrets, self._env)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            fallback_used = idx > 0
            attempts.append({
                "provider": cfg.name,
                "model": cfg.model,
                "status_code": int(status_code),
                "error": None,
            })
            meta = {
                "ok": True,
                "abstained": False,
                "reason": "ok",
                "data": clean_obj,
                "provider_used": cfg.name,
                "model_used": cfg.model,
                "latency_ms": latency_ms,
                "fallback_used": fallback_used,
                "attempts": attempts,
                "usage": usage_summary,
            }
            self.last_meta = {k: v for k, v in meta.items() if k != "data"}
            self.call_history.append({
                "role": eff_role,
                "provider_used": cfg.name,
                "model_used": cfg.model,
                "latency_ms": latency_ms,
                "fallback_used": fallback_used,
                "has_images": bool(encoded_images),
                "image_count": len(encoded_images),
                "ok": True,
                "usage": usage_summary,
            })
            return meta

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fail_reason = (
            "vision_provider_failed_no_cross_provider_fallback"
            if restrict_single_vision
            else "all_providers_failed"
        )
        res = {
            "ok": False,
            "abstained": True,
            "reason": fail_reason,
            "data": None,
            "provider_used": None,
            "model_used": None,
            "latency_ms": latency_ms,
            "fallback_used": len(attempts) > 1,
            "attempts": attempts,
            "usage": last_usage,
        }
        self.last_meta = {k: v for k, v in res.items() if k != "data"}
        self.call_history.append({
            "role": eff_role,
            "provider_used": None,
            "model_used": None,
            "latency_ms": latency_ms,
            "fallback_used": len(attempts) > 1,
            "has_images": bool(encoded_images),
            "image_count": len(encoded_images),
            "ok": False,
            "usage": last_usage,
        })
        return res

    def complete_decision(
        self,
        task: str,
        payload: dict[str, Any],
        allowed_choices: Any,
        *,
        role: str | None = None,
        timeout_s: float | None = None,
        images: list[str | bytes] | None = None,
    ) -> dict[str, Any] | None:
        """
        Compatibility adapter for `resolve_relation` and legacy constrained selectors:
        delegates to `complete_json`, unwraps `{"ok": True, "data": {...}}`, and returns
        `None` on abstention/failure. When `images` is provided, routes to `role="vision"`.
        """
        system_prompt = (
            "You are a constrained CAD2BIM disambiguation selector. "
            "Respond ONLY with a valid JSON object selecting strictly from `allowed_choices`. "
            "NEVER invent new dimensions, NEVER emit raw geometry coordinates "
            "(profile_mm, vertices_mm, faces, centerline_mm, holes_mm, void_profile_mm), "
            "and NEVER emit code or IFC scripts."
        )
        user_prompt = json.dumps(
            {"task": task, "payload": payload, "allowed_choices": allowed_choices},
            ensure_ascii=False,
        )
        eff_role = "vision" if images else str(role or self.default_role or "default")
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        meta = self.complete_json(
            system_prompt,
            user_prompt,
            images=images,
            role=eff_role,
            timeout_s=eff_timeout,
        )
        if isinstance(meta, dict) and meta.get("ok") is True and isinstance(meta.get("data"), dict):
            return meta["data"]
        return None

_RELATION_STRENGTH_RANK: dict[str, int] = {
    "direct": 0,
    "corroborated": 1,
    "baseline": 2,
    "weak_inference": 9,
}

_SOURCE_PRIORITY_SCORE: dict[str, float] = {
    "schedule_table": 20.0,
    "central_label": 18.0,
    "leader_callout": 15.0,
    "same_mark_lookup": 11.0,
    "chain_central_propagation": 10.0,
    "plan_note_default": 6.0,
}


def _find_forbidden_geometry_key(obj: Any) -> str | None:
    """Recursively detect if an LLM response attempts to smuggle forbidden geometry fields."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).strip()
            if ks in FORBIDDEN_GEOMETRY_FIELDS:
                return ks
            nested = _find_forbidden_geometry_key(v)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for item in obj:
            nested = _find_forbidden_geometry_key(item)
            if nested is not None:
                return nested
    return None


class OpenAICompatibleClient:
    """
    Lightweight standard-library OpenAI-compatible JSON completion client.
    Reads `CAD2BIM_LLM_BASE_URL`, `CAD2BIM_LLM_API_KEY`, `CAD2BIM_LLM_MODEL` when not
    explicitly passed. Makes ZERO network calls if unconfigured.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = (base_url if base_url is not None else os.environ.get("CAD2BIM_LLM_BASE_URL", "")).strip()
        self.api_key = (api_key if api_key is not None else os.environ.get("CAD2BIM_LLM_API_KEY", "")).strip()
        self.model = (model if model is not None else os.environ.get("CAD2BIM_LLM_MODEL", "")).strip()
        self.timeout_s = float(timeout_s)

    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def complete_json(
        self,
        task: str,
        payload: dict[str, Any],
        allowed_choices: Any,
    ) -> dict[str, Any] | None:
        if not self.is_configured():
            return None
        endpoint = f"{self.base_url.rstrip('/')}/chat/completions"
        system_prompt = (
            "You are a constrained CAD2BIM disambiguation selector. "
            "Respond ONLY with a valid JSON object selecting strictly from `allowed_choices`. "
            "NEVER invent new dimensions, NEVER emit raw geometry coordinates "
            "(profile_mm, vertices_mm, faces, centerline_mm, holes_mm, void_profile_mm), "
            "and NEVER emit code or IFC scripts."
        )
        user_content = json.dumps(
            {"task": task, "payload": payload, "allowed_choices": allowed_choices},
            ensure_ascii=False,
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            content = (
                parsed.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if isinstance(content, dict):
                return content
            if isinstance(content, str) and content.strip():
                obj = json.loads(content)
                return obj if isinstance(obj, dict) else None
        except Exception:
            return None
        return None


def _unwrap_provider_envelope(resp: Any) -> Any:
    if isinstance(resp, dict) and "ok" in resp and "abstained" in resp and "data" in resp:
        if resp.get("ok") is True and isinstance(resp.get("data"), dict):
            return resp["data"]
        return None
    return resp


def _call_structured_client(
    client: Any,
    task: str,
    payload: dict[str, Any],
    allowed_choices: Any,
    *,
    images: list[str | bytes] | None = None,
) -> tuple[bool, Any]:
    """
    Invoke `MultiProviderClient` (`complete_decision`), legacy `OpenAICompatibleClient`
    (`complete_json(task, payload, allowed_choices)`), or plain callable uniformly.
    When `images` is non-empty, fail closed if the client cannot accept `images` instead
    of silently dropping visual inputs and running text-only.
    """
    if hasattr(client, "complete_decision") and callable(client.complete_decision):
        if images:
            try:
                sig = inspect.signature(client.complete_decision)
                accepts_images = "images" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_images = False
            if not accepts_images:
                return False, "client_unconfigured_for_vision"
            return True, client.complete_decision(task, payload, allowed_choices, images=images)
        return True, client.complete_decision(task, payload, allowed_choices)
    if hasattr(client, "complete_json") and callable(client.complete_json):
        if images:
            return False, "client_unconfigured_for_vision"
        return True, _unwrap_provider_envelope(client.complete_json(task, payload, allowed_choices))
    if callable(client):
        if images:
            return False, "client_unconfigured_for_vision"
        return True, _unwrap_provider_envelope(client(task, payload, allowed_choices))
    return False, None


def _invoke_llm_client(
    mode: str,
    llm_client: Any,
    task: str,
    payload: dict[str, Any],
    allowed_choices: Any,
    rejection_log: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Safely call `llm_client` ONLY in `openai_compatible` mode; reject geometry smuggling."""
    if mode == "offline_deterministic":
        return None
    if mode not in VALID_MODES:
        rejection_log.append({"task": task, "reason": f"unsupported_mode:{mode}"})
        return None

    client = llm_client
    if client is None:
        client = OpenAICompatibleClient()
        if not client.is_configured():
            return None

    try:
        proto_ok, resp = _call_structured_client(client, task, payload, allowed_choices)
        if not proto_ok:
            rejection_log.append({"task": task, "reason": "invalid_llm_client_protocol"})
            return None
    except Exception as exc:
        rejection_log.append({"task": task, "reason": f"llm_client_error:{type(exc).__name__}"})
        return None

    if resp is None:
        return None
    if not isinstance(resp, dict):
        rejection_log.append({"task": task, "reason": f"non_dict_llm_response:{type(resp).__name__}"})
        return None

    bad_geo_key = _find_forbidden_geometry_key(resp)
    if bad_geo_key is not None:
        rejection_log.append({
            "task": task,
            "reason": f"forbidden_geometry_field_in_llm_response:{bad_geo_key}",
        })
        return None
    return resp


# ---------------------------------------------------------------------------
# Tool 1: Unknown / Obfuscated Layer Role Classifier
# ---------------------------------------------------------------------------

def _classify_layer_profile_deterministic(profile: dict[str, Any]) -> str:
    """
    Purely feature-based geometric & textual layer classifier (layer-name agnostic).
    Directly supports Random-Layer obfuscation stress tests (`OBF_L01..L40`).
    """
    if not isinstance(profile, dict) or not profile:
        return "unknown"

    line_count = int(profile.get("line_count", 0) or 0)
    poly_count = int(profile.get("polyline_count", 0) or 0)
    circle_count = int(profile.get("circle_count", 0) or 0)
    arc_count = int(profile.get("arc_count", 0) or 0)
    text_count = int(profile.get("text_count", 0) or 0)
    geom_count = line_count + poly_count + circle_count + arc_count

    parallel_pair_ratio = float(profile.get("parallel_pair_ratio", 0.0) or 0.0)
    closed_poly_ratio = float(profile.get("closed_poly_ratio", 0.0) or 0.0)
    small_square_ratio = float(profile.get("small_square_ratio", 0.0) or 0.0)
    has_bubbles = bool(profile.get("has_circle_text_bubbles", False))
    has_door_arcs = bool(profile.get("has_door_arcs", False))
    mean_seg_len = float(profile.get("mean_seg_len_mm", 0.0) or 0.0)
    median_pair_gap = float(profile.get("median_pair_gap_mm", 0.0) or 0.0)
    long_span_ratio = float(profile.get("long_span_ratio", 0.0) or 0.0)
    dashed_ratio = float(profile.get("linetype_dashed_ratio", 0.0) or 0.0)
    tread_ratio = float(profile.get("parallel_tread_cluster_ratio", 0.0) or 0.0)
    discipline = str(profile.get("discipline") or "").strip().lower()

    raw_hits = profile.get("text_regex_hits") or {}
    hits = {str(k).lower(): int(v or 0) for k, v in raw_hits.items()} if isinstance(raw_hits, dict) else {}

    beam_text_hits = hits.get("beam_pingfa", 0) + hits.get("beam_mark", 0) + hits.get("beam_section", 0)
    slab_text_hits = hits.get("slab_thick", 0) + hits.get("slab_elev", 0) + hits.get("slab_note", 0)
    axis_text_hits = hits.get("axis_label", 0) + hits.get("grid_label", 0)
    opening_text_hits = hits.get("opening_code", 0) + hits.get("door_window_mark", 0)
    stair_text_hits = hits.get("stair_note", 0)
    railing_text_hits = hits.get("railing_note", 0)

    if geom_count == 0 and text_count == 0 and not has_bubbles and not any(hits.values()):
        return "unknown"

    scores: dict[str, float] = {role: 0.0 for role in VALID_LAYER_ROLES}

    # 1. grid_bubble
    if has_bubbles:
        scores["grid_bubble"] += 8.0
    if circle_count >= 2 and axis_text_hits >= 2:
        scores["grid_bubble"] += 5.0
    if circle_count >= 2 and text_count >= 2 and parallel_pair_ratio < 0.15 and closed_poly_ratio < 0.2:
        scores["grid_bubble"] += 2.5

    # 2. beam_text
    if beam_text_hits > 0:
        scores["beam_text"] += 7.0 + min(3.0, 0.2 * beam_text_hits)
        if text_count >= geom_count:
            scores["beam_text"] += 2.0

    # 3. slab_text
    if slab_text_hits > 0:
        scores["slab_text"] += 7.0 + min(3.0, 0.2 * slab_text_hits)
        if text_count >= geom_count:
            scores["slab_text"] += 2.0

    # 4. grid_line
    if line_count >= 2 and parallel_pair_ratio < 0.25 and closed_poly_ratio < 0.2 and small_square_ratio < 0.15:
        if mean_seg_len >= 5000.0:
            scores["grid_line"] += 6.0
        if mean_seg_len >= 10000.0:
            scores["grid_line"] += 2.5
        if long_span_ratio >= 0.4:
            scores["grid_line"] += 3.5
        if dashed_ratio >= 0.5:
            scores["grid_line"] += 3.0

    # 5. column
    if small_square_ratio >= 0.35:
        scores["column"] += 6.0 + 3.0 * min(1.0, small_square_ratio)
    if closed_poly_ratio >= 0.5 and parallel_pair_ratio < 0.35 and (150.0 <= mean_seg_len <= 1800.0 or poly_count >= 4):
        scores["column"] += 3.5

    # 6. opening
    if has_door_arcs or (arc_count >= 2 and mean_seg_len <= 2200.0):
        scores["opening"] += 6.5
    if opening_text_hits > 0:
        scores["opening"] += 5.5
    if 30.0 <= median_pair_gap <= 95.0 and 400.0 <= mean_seg_len <= 2600.0 and parallel_pair_ratio >= 0.3:
        scores["opening"] += 3.5

    # 7. stair
    if tread_ratio >= 0.35:
        scores["stair"] += 8.5 + 2.5 * min(1.0, tread_ratio)
    if stair_text_hits > 0:
        scores["stair"] += 6.0
    if profile.get("repeating_treads"):
        scores["stair"] += 6.0

    # 8. railing
    if railing_text_hits > 0:
        scores["railing"] += 6.5
    if 15.0 <= median_pair_gap <= 80.0 and parallel_pair_ratio >= 0.3 and not has_door_arcs and arc_count == 0:
        scores["railing"] += 4.5

    # 9. wall vs beam (both characterized by parallel line pairs, excluding stair tread clusters)
    if parallel_pair_ratio >= 0.30 and small_square_ratio < 0.35 and tread_ratio < 0.35:
        base_pair = 4.5 + 3.0 * min(1.0, parallel_pair_ratio)
        if 90.0 <= median_pair_gap <= 450.0 or median_pair_gap == 0.0:
            scores["wall"] += base_pair
        if 150.0 <= median_pair_gap <= 800.0 or median_pair_gap == 0.0:
            scores["beam"] += base_pair

        if discipline == "arch":
            scores["wall"] += 3.0
            scores["beam"] -= 1.0
        elif discipline == "struct":
            scores["beam"] += 3.0
            scores["wall"] -= 1.0
        else:
            if 95.0 <= median_pair_gap <= 245.0:
                scores["wall"] += 2.2
            elif 250.0 <= median_pair_gap <= 750.0:
                scores["beam"] += 2.0
                if mean_seg_len >= 2800.0:
                    scores["beam"] += 1.2

        if closed_poly_ratio < 0.35 and 95.0 <= median_pair_gap <= 320.0:
            scores["wall"] += 0.6

    # Pick highest-scoring semantic role if it exceeds minimum confidence threshold
    best_role = "unknown"
    best_score = 1.5
    for role in VALID_LAYER_ROLES:
        if role == "unknown":
            continue
        sc = scores[role]
        if sc > best_score:
            best_score = sc
            best_role = role
    return best_role


def map_unknown_layers(
    layer_profiles: dict[str, dict[str, Any]],
    *,
    mode: str = "offline_deterministic",
    llm_client: Any = None,
    _rejection_log: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """
    Map unknown / obfuscated layer names to canonical semantic roles purely from
    geometric & textual feature profiles.
    """
    rej_log = _rejection_log if _rejection_log is not None else []
    det_map = {
        str(layer): _classify_layer_profile_deterministic(prof)
        for layer, prof in (layer_profiles or {}).items()
    }
    if not det_map or mode == "offline_deterministic":
        return det_map

    llm_resp = _invoke_llm_client(
        mode,
        llm_client,
        task="map_unknown_layers",
        payload={"layer_profiles": layer_profiles},
        allowed_choices=list(VALID_LAYER_ROLES),
        rejection_log=rej_log,
    )
    if llm_resp is None:
        return det_map

    # Unwrap optional {"layer_map": {...}} envelope
    raw_map = llm_resp.get("layer_map") if isinstance(llm_resp.get("layer_map"), dict) else llm_resp
    final_map: dict[str, str] = {}
    for layer, det_role in det_map.items():
        cand = raw_map.get(layer)
        if isinstance(cand, str) and cand in VALID_LAYER_ROLE_SET:
            final_map[layer] = cand
        else:
            if cand is not None:
                rej_log.append({
                    "task": "map_unknown_layers",
                    "layer": layer,
                    "reason": f"out_of_enum_role:{cand!r}",
                })
            final_map[layer] = det_role
    return final_map


# ---------------------------------------------------------------------------
# Tool 2: Schedule / Callout Candidate Binding
# ---------------------------------------------------------------------------

def _normalize_mark(mark: str) -> str:
    return str(mark or "").split("(")[0].strip().upper()


def _score_schedule_candidate(unresolved_mark: str, cand: dict[str, Any]) -> float:
    score = 0.0
    target_norm = _normalize_mark(unresolved_mark)
    cand_raw = str(cand.get("mark") or "").strip().upper()
    cand_norm = _normalize_mark(cand_raw)

    if target_norm and cand_norm:
        if cand_raw == str(unresolved_mark or "").strip().upper():
            score += 45.0
        elif cand_norm == target_norm:
            score += 40.0
        elif target_norm in cand_norm or cand_norm in target_norm:
            score += 18.0
    if cand.get("storey_match"):
        score += 15.0
    src = str(cand.get("source") or "").strip().lower()
    score += _SOURCE_PRIORITY_SCORE.get(src, 4.0)

    conf = cand.get("confidence")
    if conf is not None:
        try:
            score += 20.0 * max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            pass

    ev_cnt = cand.get("evidence_count")
    if ev_cnt is not None:
        try:
            score += min(10.0, 2.0 * max(0, int(ev_cnt)))
        except (TypeError, ValueError):
            pass

    w_diff = cand.get("width_diff_mm")
    if w_diff is not None:
        try:
            score -= 0.25 * abs(float(w_diff))
        except (TypeError, ValueError):
            pass

    dist = cand.get("distance_mm")
    if dist is not None:
        try:
            score -= min(10.0, abs(float(dist)) / 1000.0)
        except (TypeError, ValueError):
            pass
    return score


def bind_schedule_or_callout(
    unresolved_mark: str,
    candidates: list[dict[str, Any]],
    *,
    mode: str = "offline_deterministic",
    llm_client: Any = None,
    _rejection_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """
    Select the highest-evidence `(b_mm, h_mm)` candidate strictly from `candidates`.
    NEVER invents numbers outside `candidates`.
    """
    rej_log = _rejection_log if _rejection_log is not None else []
    valid_cands: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates or []):
        if not isinstance(c, dict):
            continue
        b_raw = c.get("b_mm") if c.get("b_mm") is not None else c.get("width_mm")
        h_raw = c.get("h_mm") if c.get("h_mm") is not None else c.get("height_mm")
        try:
            bf, hf = float(b_raw), float(h_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(bf) and math.isfinite(hf) and bf > 0.0 and hf > 0.0):
            continue
        copy_c = dict(c)
        copy_c["b_mm"] = round(bf, 2)
        copy_c["h_mm"] = round(hf, 2)
        copy_c.setdefault("candidate_id", f"CAND-{idx}")
        valid_cands.append(copy_c)

    if not valid_cands:
        return None

    scored = [
        (_score_schedule_candidate(unresolved_mark, c), idx, c)
        for idx, c in enumerate(valid_cands)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    det_winner = dict(scored[0][2])
    det_winner["selected_by"] = "offline_deterministic"

    if mode == "offline_deterministic":
        return det_winner

    allowed_ids = [c["candidate_id"] for c in valid_cands]
    llm_resp = _invoke_llm_client(
        mode,
        llm_client,
        task="bind_schedule_or_callout",
        payload={"unresolved_mark": unresolved_mark, "candidates": valid_cands},
        allowed_choices={"candidate_ids": allowed_ids, "candidate_indices": list(range(len(valid_cands)))},
        rejection_log=rej_log,
    )
    if llm_resp is None:
        return det_winner

    picked: dict[str, Any] | None = None
    cid = llm_resp.get("candidate_id")
    cidx = llm_resp.get("candidate_index")
    if isinstance(cid, str) and cid in allowed_ids:
        picked = next(c for c in valid_cands if c["candidate_id"] == cid)
    elif isinstance(cidx, int) and not isinstance(cidx, bool) and 0 <= cidx < len(valid_cands):
        picked = valid_cands[cidx]

    if picked is None:
        rej_log.append({
            "task": "bind_schedule_or_callout",
            "reason": f"out_of_candidate_selection:cid={cid!r},cidx={cidx!r}",
        })
        return det_winner

    # Reject if LLM tries to smuggle invented b_mm / h_mm differing from the picked candidate
    for dim_k in ("b_mm", "h_mm"):
        if dim_k in llm_resp:
            try:
                if abs(float(llm_resp[dim_k]) - float(picked[dim_k])) > 1e-3:
                    rej_log.append({
                        "task": "bind_schedule_or_callout",
                        "reason": f"invented_dimension:{dim_k}={llm_resp[dim_k]}!=cand:{picked[dim_k]}",
                    })
                    return det_winner
            except (TypeError, ValueError):
                rej_log.append({"task": "bind_schedule_or_callout", "reason": f"invalid_dim:{dim_k}"})
                return det_winner

    result = dict(picked)
    result["selected_by"] = "llm_constrained"
    return result


# ---------------------------------------------------------------------------
# Tool 3: Storey Dual-Level Disambiguator
# ---------------------------------------------------------------------------

def resolve_storey_dual_levels(
    storey_id: str,
    arch_z_mm: float | None,
    struct_z_mm: float | None,
    finish_diff_mm: float | None,
    neighbor_storeys: list[dict[str, Any]],
    *,
    mode: str = "offline_deterministic",
    llm_client: Any = None,
    _rejection_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Resolve missing `struct_top_z_mm` or verify finish-layer drop strictly from explicit
    candidate values derived from `(arch_z_mm, struct_z_mm, finish_diff_mm, neighbor_storeys)`.
    """
    rej_log = _rejection_log if _rejection_log is not None else []
    arch_f = float(arch_z_mm) if arch_z_mm is not None and math.isfinite(float(arch_z_mm)) else None
    struct_f = float(struct_z_mm) if struct_z_mm is not None and math.isfinite(float(struct_z_mm)) else None
    drop_f = abs(float(finish_diff_mm)) if finish_diff_mm is not None and math.isfinite(float(finish_diff_mm)) else None

    # Gather neighbor bounds and explicit finish drops
    lower_bound_z: float | None = None
    upper_bound_z: float | None = None
    neighbor_drops: list[float] = []

    for nb in neighbor_storeys or []:
        if not isinstance(nb, dict):
            continue
        na = nb.get("arch_finish_z_mm")
        ns = nb.get("struct_top_z_mm")
        na_f = float(na) if na is not None and math.isfinite(float(na)) else None
        ns_f = float(ns) if ns is not None and math.isfinite(float(ns)) else None
        if na_f is not None and ns_f is not None and not nb.get("struct_level_fallback"):
            d = na_f - ns_f
            if 0.0 <= d <= 300.0:
                neighbor_drops.append(d)
        if arch_f is not None and na_f is not None and ns_f is not None:
            if na_f < arch_f - 100.0:
                lower_bound_z = ns_f if lower_bound_z is None else max(lower_bound_z, ns_f)
            elif na_f > arch_f + 100.0:
                upper_bound_z = ns_f if upper_bound_z is None else min(upper_bound_z, ns_f)

    def _is_monotonic(z_val: float) -> bool:
        if lower_bound_z is not None and z_val <= lower_bound_z:
            return False
        if upper_bound_z is not None and z_val >= upper_bound_z:
            return False
        return True

    # Build finite candidate set strictly from explicit evidence
    candidates: list[dict[str, Any]] = []
    if struct_f is not None:
        candidates.append({
            "candidate_id": "EXPLICIT_STRUCT_Z",
            "struct_top_z_mm": round(struct_f, 2),
            "source": "explicit_struct_z",
            "monotonic_ok": _is_monotonic(struct_f),
            "priority": 100 if _is_monotonic(struct_f) else 20,
        })
    if arch_f is not None and drop_f is not None:
        z_cand = round(arch_f - drop_f, 2)
        candidates.append({
            "candidate_id": "ARCH_MINUS_FINISH_DIFF",
            "struct_top_z_mm": z_cand,
            "source": "arch_minus_finish_diff",
            "monotonic_ok": _is_monotonic(z_cand),
            "priority": 90 if _is_monotonic(z_cand) else 15,
        })
    if arch_f is not None and neighbor_drops:
        med_drop = float(statistics.median(neighbor_drops))
        z_cand = round(arch_f - med_drop, 2)
        candidates.append({
            "candidate_id": "NEIGHBOR_MEDIAN_DROP",
            "struct_top_z_mm": z_cand,
            "source": "neighbor_median_drop",
            "monotonic_ok": _is_monotonic(z_cand),
            "priority": 75 if _is_monotonic(z_cand) else 10,
        })
    if arch_f is not None:
        candidates.append({
            "candidate_id": "ARCH_FALLBACK",
            "struct_top_z_mm": round(arch_f, 2),
            "source": "arch_fallback",
            "monotonic_ok": _is_monotonic(arch_f),
            "priority": 40 if _is_monotonic(arch_f) else 5,
        })

    if not candidates:
        return {
            "storey_id": storey_id,
            "arch_finish_z_mm": arch_f,
            "struct_top_z_mm": None,
            "candidate_id": None,
            "source": "unresolved",
            "verified": False,
            "candidates": [],
            "selected_by": "offline_deterministic",
        }

    candidates_sorted = sorted(candidates, key=lambda c: (-int(c["priority"]), c["candidate_id"]))
    det_cand = candidates_sorted[0]
    selected_cand = det_cand
    selected_by = "offline_deterministic"

    if mode != "offline_deterministic":
        allowed_ids = [c["candidate_id"] for c in candidates]
        llm_resp = _invoke_llm_client(
            mode,
            llm_client,
            task="resolve_storey_dual_levels",
            payload={
                "storey_id": storey_id,
                "arch_finish_z_mm": arch_f,
                "struct_top_z_mm": struct_f,
                "finish_diff_mm": drop_f,
                "candidates": candidates,
            },
            allowed_choices=allowed_ids,
            rejection_log=rej_log,
        )
        if llm_resp is not None:
            cid = llm_resp.get("candidate_id")
            picked = next((c for c in candidates if c["candidate_id"] == cid), None)
            if picked is None:
                rej_log.append({
                    "task": "resolve_storey_dual_levels",
                    "reason": f"out_of_candidate_level:{cid!r}",
                })
            elif "struct_top_z_mm" in llm_resp:
                try:
                    llm_z = float(llm_resp["struct_top_z_mm"])
                    if not math.isfinite(llm_z) or abs(llm_z - picked["struct_top_z_mm"]) > 1e-3:
                        raise ValueError("mismatch")
                except (TypeError, ValueError):
                    rej_log.append({
                        "task": "resolve_storey_dual_levels",
                        "reason": f"invented_struct_z:{llm_resp['struct_top_z_mm']!r}!={picked['struct_top_z_mm']}",
                    })
                else:
                    selected_cand = picked
                    selected_by = "llm_constrained"
            else:
                selected_cand = picked
                selected_by = "llm_constrained"

    chosen_z = float(selected_cand["struct_top_z_mm"])
    verified = bool(selected_cand["monotonic_ok"])
    if arch_f is not None and drop_f is not None:
        verified = verified and (abs((arch_f - chosen_z) - drop_f) <= 20.0)

    return {
        "storey_id": storey_id,
        "arch_finish_z_mm": arch_f,
        "struct_top_z_mm": chosen_z,
        "candidate_id": selected_cand["candidate_id"],
        "source": selected_cand["source"],
        "verified": verified,
        "candidates": candidates,
        "selected_by": selected_by,
    }


# ---------------------------------------------------------------------------
# Tool 4: View Axis Cluster Adjudicator
# ---------------------------------------------------------------------------

def _extract_spacings_from_axis_map(axes_map: dict[str, Any] | None) -> list[float]:
    if not isinstance(axes_map, dict) or len(axes_map) < 2:
        return []
    coords = sorted(
        float(v) for v in axes_map.values() if isinstance(v, (int, float)) and math.isfinite(float(v))
    )
    return [round(coords[i + 1] - coords[i], 2) for i in range(len(coords) - 1) if coords[i + 1] > coords[i]]


def _compare_spacing_sequences(observed: list[float], expected: list[float]) -> tuple[int, float, float]:
    """Compare two spacing sequences (forward or reversed); return `(matched_within_10mm, mean_err, max_err)`."""
    if not observed or not expected:
        return (0, math.inf, math.inf)

    best: tuple[int, float, float] | None = None
    for obs in (observed, list(reversed(observed))):
        n = min(len(obs), len(expected))
        # Slide shorter sequence across longer sequence to tolerate missing boundary axis
        if len(obs) >= len(expected):
            big, small = obs, expected
        else:
            big, small = expected, obs
        for offset in range(len(big) - n + 1):
            errs = [abs(big[offset + i] - small[i]) for i in range(n)]
            matched = sum(1 for e in errs if e <= 10.0)
            mean_e = sum(errs) / n
            max_e = max(errs)
            cand = (matched, mean_e, max_e)
            if best is None or (cand[0], -cand[1], -cand[2]) > (best[0], -best[1], -best[2]):
                best = cand
    return best if best is not None else (0, math.inf, math.inf)


def _score_axis_cluster(cluster: dict[str, Any], spec_spacings_mm: dict[str, Any] | list[float]) -> tuple[int, float, float]:
    obs_x = (
        [float(v) for v in cluster["x_spacings_mm"]]
        if isinstance(cluster.get("x_spacings_mm"), list)
        else _extract_spacings_from_axis_map(cluster.get("v_axes_dxf_mm") or cluster.get("global_x_axes_mm"))
    )
    obs_y = (
        [float(v) for v in cluster["y_spacings_mm"]]
        if isinstance(cluster.get("y_spacings_mm"), list)
        else _extract_spacings_from_axis_map(cluster.get("h_axes_dxf_mm") or cluster.get("global_y_axes_mm"))
    )
    obs_flat = (
        [float(v) for v in cluster["spacings_mm"]]
        if isinstance(cluster.get("spacings_mm"), list)
        else (obs_x + obs_y)
    )

    if isinstance(spec_spacings_mm, list):
        exp_list = [float(v) for v in spec_spacings_mm if isinstance(v, (int, float))]
        return _compare_spacing_sequences(obs_flat, exp_list)

    if isinstance(spec_spacings_mm, dict):
        if "x" in spec_spacings_mm or "y" in spec_spacings_mm:
            exp_x = [float(v) for v in (spec_spacings_mm.get("x") or [])]
            exp_y = [float(v) for v in (spec_spacings_mm.get("y") or [])]
            mx, mean_x, max_x = _compare_spacing_sequences(obs_x, exp_x) if exp_x else (0, 0.0, 0.0)
            my, mean_y, max_y = _compare_spacing_sequences(obs_y, exp_y) if exp_y else (0, 0.0, 0.0)
            parts_mean = [m for m, e in ((mean_x, exp_x), (mean_y, exp_y)) if e]
            parts_max = [m for m, e in ((max_x, exp_x), (max_y, exp_y)) if e]
            if not parts_mean:
                return (0, math.inf, math.inf)
            return (mx + my, sum(parts_mean) / len(parts_mean), max(parts_max))

        # Named pair dict e.g. {"1-2": 3600.0, "A-B": 4800.0}
        v_map = cluster.get("v_axes_dxf_mm") or cluster.get("global_x_axes_mm") or {}
        h_map = cluster.get("h_axes_dxf_mm") or cluster.get("global_y_axes_mm") or {}
        errs: list[float] = []
        for pair_key, exp_val in spec_spacings_mm.items():
            if "-" not in str(pair_key):
                continue
            a, b = [tok.strip() for tok in str(pair_key).split("-", 1)]
            if a in v_map and b in v_map:
                errs.append(abs(abs(float(v_map[b]) - float(v_map[a])) - float(exp_val)))
            elif a in h_map and b in h_map:
                errs.append(abs(abs(float(h_map[b]) - float(h_map[a])) - float(exp_val)))
        if errs:
            matched = sum(1 for e in errs if e <= 10.0)
            return (matched, sum(errs) / len(errs), max(errs))

    return (0, math.inf, math.inf)


def adjudicate_view_axes(
    view_id: str,
    axis_clusters: list[dict[str, Any]],
    spec_spacings_mm: dict[str, Any] | list[float],
    *,
    mode: str = "offline_deterministic",
    llm_client: Any = None,
    _rejection_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select the winning axis cluster ID strictly from finite `axis_clusters`."""
    rej_log = _rejection_log if _rejection_log is not None else []
    if not axis_clusters:
        return {
            "view_id": view_id,
            "selected_cluster_id": None,
            "max_spacing_err_mm": None,
            "matched_spans": 0,
            "scores": [],
            "selected_by": "offline_deterministic",
        }

    scored_rows: list[dict[str, Any]] = []
    for idx, cl in enumerate(axis_clusters):
        cid = str(cl.get("cluster_id") or f"CLUSTER-{idx}")
        matched, mean_e, max_e = _score_axis_cluster(cl, spec_spacings_mm)
        axis_cnt = len(cl.get("v_axes_dxf_mm") or {}) + len(cl.get("h_axes_dxf_mm") or {})
        scored_rows.append({
            "cluster_id": cid,
            "matched_spans": matched,
            "mean_spacing_err_mm": round(mean_e, 2) if math.isfinite(mean_e) else None,
            "max_spacing_err_mm": round(max_e, 2) if math.isfinite(max_e) else None,
            "axis_count": axis_cnt,
            "_sort_key": (-matched, mean_e if math.isfinite(mean_e) else 1e12, max_e if math.isfinite(max_e) else 1e12, -axis_cnt, idx),
        })

    scored_rows.sort(key=lambda r: r["_sort_key"])
    det_row = scored_rows[0]
    selected_row = det_row
    selected_by = "offline_deterministic"

    clean_scores = [{k: v for k, v in r.items() if k != "_sort_key"} for r in scored_rows]

    if mode != "offline_deterministic":
        allowed_ids = [r["cluster_id"] for r in clean_scores]
        llm_resp = _invoke_llm_client(
            mode,
            llm_client,
            task="adjudicate_view_axes",
            payload={"view_id": view_id, "scores": clean_scores},
            allowed_choices=allowed_ids,
            rejection_log=rej_log,
        )
        if llm_resp is not None:
            cid = llm_resp.get("cluster_id") or llm_resp.get("selected_cluster_id")
            picked = next((r for r in clean_scores if r["cluster_id"] == cid), None)
            if picked is None:
                rej_log.append({
                    "task": "adjudicate_view_axes",
                    "reason": f"out_of_candidate_cluster:{cid!r}",
                })
            else:
                selected_row = picked
                selected_by = "llm_constrained"

    return {
        "view_id": view_id,
        "selected_cluster_id": selected_row["cluster_id"],
        "max_spacing_err_mm": selected_row["max_spacing_err_mm"],
        "matched_spans": selected_row["matched_spans"],
        "scores": clean_scores,
        "selected_by": selected_by,
    }


class Disambiguator:
    """Stateful wrapper around the 4 constrained tools with audit & rejection logging."""

    def __init__(
        self,
        *,
        mode: str = "offline_deterministic",
        llm_client: Any = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")
        self.mode = mode
        self.llm_client = llm_client
        self.rejection_log: list[dict[str, Any]] = []
        self.call_log: list[dict[str, Any]] = []

    def map_unknown_layers(self, layer_profiles: dict[str, dict[str, Any]]) -> dict[str, str]:
        res = map_unknown_layers(
            layer_profiles,
            mode=self.mode,
            llm_client=self.llm_client,
            _rejection_log=self.rejection_log,
        )
        self.call_log.append({"tool": "map_unknown_layers", "mode": self.mode, "count": len(res)})
        return res

    def bind_schedule_or_callout(
        self, unresolved_mark: str, candidates: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        res = bind_schedule_or_callout(
            unresolved_mark,
            candidates,
            mode=self.mode,
            llm_client=self.llm_client,
            _rejection_log=self.rejection_log,
        )
        self.call_log.append({
            "tool": "bind_schedule_or_callout",
            "mode": self.mode,
            "mark": unresolved_mark,
            "selected": res.get("candidate_id") if isinstance(res, dict) else None,
        })
        return res

    def resolve_storey_dual_levels(
        self,
        storey_id: str,
        arch_z_mm: float | None,
        struct_z_mm: float | None,
        finish_diff_mm: float | None,
        neighbor_storeys: list[dict[str, Any]],
    ) -> dict[str, Any]:
        res = resolve_storey_dual_levels(
            storey_id,
            arch_z_mm,
            struct_z_mm,
            finish_diff_mm,
            neighbor_storeys,
            mode=self.mode,
            llm_client=self.llm_client,
            _rejection_log=self.rejection_log,
        )
        self.call_log.append({
            "tool": "resolve_storey_dual_levels",
            "mode": self.mode,
            "storey_id": storey_id,
            "selected": res.get("candidate_id"),
        })
        return res

    def adjudicate_view_axes(
        self,
        view_id: str,
        axis_clusters: list[dict[str, Any]],
        spec_spacings_mm: dict[str, Any] | list[float],
    ) -> dict[str, Any]:
        res = adjudicate_view_axes(
            view_id,
            axis_clusters,
            spec_spacings_mm,
            mode=self.mode,
            llm_client=self.llm_client,
            _rejection_log=self.rejection_log,
        )
        self.call_log.append({
            "tool": "adjudicate_view_axes",
            "mode": self.mode,
            "view_id": view_id,
            "selected": res.get("selected_cluster_id"),
        })
        return res

    def resolve_relation(
        self,
        issue: dict[str, Any],
        candidates: list[dict[str, Any]],
        evidence: list[dict[str, Any]] | dict[str, Any] | None,
        *,
        requery_fn: Any = None,
        max_requeries: int = 1,
        max_judgments: int = 2,
        cache: dict[str, dict[str, Any]] | None = None,
        budget_state: dict[str, Any] | None = None,
        prompt_version: str = "v1",
        images: list[str | bytes] | None = None,
    ) -> dict[str, Any]:
        res = resolve_relation(
            issue,
            candidates,
            evidence,
            mode=self.mode,
            client=self.llm_client,
            requery_fn=requery_fn,
            max_requeries=max_requeries,
            max_judgments=max_judgments,
            cache=cache,
            budget_state=budget_state,
            prompt_version=prompt_version,
            images=images,
        )
        self.call_log.append({
            "tool": "resolve_relation",
            "mode": self.mode,
            "issue_id": res.get("issue_id"),
            "decision": res.get("decision"),
            "choice_id": res.get("choice_id"),
        })
        if res.get("invalid_reply"):
            self.rejection_log.append({
                "task": "resolve_relation",
                "issue_id": res.get("issue_id"),
                "reason": res.get("reason"),
            })
        return res


# ---------------------------------------------------------------------------
# Wave 2 Constrained Relation Resolution Protocol (`resolve_relation`)
# ---------------------------------------------------------------------------

def _find_forbidden_code_snippet(obj: Any) -> str | None:
    """Recursively detect forbidden code snippets or imperative IFC scripting markers."""
    if isinstance(obj, str):
        m = _FORBIDDEN_CODE_RE.search(obj)
        if m:
            return m.group(0).strip()
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).strip()
            if ks.lower() in {"code", "script", "python", "ifc_script", "ifc_code"}:
                return f"forbidden_key:{ks}"
            hit = _find_forbidden_code_snippet(ks)
            if hit is not None:
                return hit
            hit_v = _find_forbidden_code_snippet(v)
            if hit_v is not None:
                return hit_v
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            hit = _find_forbidden_code_snippet(item)
            if hit is not None:
                return hit
    return None


def _stable_json_hash(obj: Any) -> str:
    """Compute a deterministic short SHA-256 digest for cache keying."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _normalize_evidence_list(evidence: list[dict[str, Any]] | dict[str, Any] | None) -> list[dict[str, Any]]:
    if evidence is None:
        return []
    if isinstance(evidence, dict):
        return [copy.deepcopy(evidence)]
    if isinstance(evidence, list):
        out: list[dict[str, Any]] = []
        for item in evidence:
            if isinstance(item, dict):
                out.append(copy.deepcopy(item))
            elif isinstance(item, str) and item.strip():
                out.append({"evidence_id": item.strip()})
        return out
    return []


def _collect_allowed_evidence_ids(
    candidates: list[dict[str, Any]],
    evidence_list: list[dict[str, Any]],
) -> set[str]:
    allowed: set[str] = set()
    for ev in evidence_list:
        if not isinstance(ev, dict):
            continue
        for k in ("evidence_id", "id", "handle", "element_id", "note_id"):
            val = ev.get(k)
            if isinstance(val, str) and val.strip():
                allowed.add(val.strip())
        for lk in ("handles", "evidence_ids"):
            seq = ev.get(lk)
            if isinstance(seq, (list, tuple)):
                for item in seq:
                    if isinstance(item, str) and item.strip():
                        allowed.add(item.strip())
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        for ev_id in cand.get("evidence_ids") or []:
            if isinstance(ev_id, str) and ev_id.strip():
                allowed.add(ev_id.strip())
    return allowed


def validate_relation_response(
    raw_resp: Any,
    *,
    issue_id: str,
    allowed_candidate_ids: set[str] | list[str] | tuple[str, ...],
    allowed_evidence_ids: set[str] | list[str] | tuple[str, ...],
    candidates_by_id: dict[str, dict[str, Any]],
    allow_requery: bool = True,
) -> tuple[bool, str, dict[str, Any] | None]:
    """
    Strictly validate a bounded `resolve_relation` response dict.

    Enforces:
    1. JSON object type & strict whitelist key set (`ALLOWED_RELATION_RESPONSE_KEYS`);
    2. Zero forbidden geometry fields (`FORBIDDEN_GEOMETRY_FIELDS`) & zero code snippets;
    3. Exact `issue_id` match (anti cross-issue mismatch);
    4. `decision` in `{"choose", "keep", "requery", "abstain"}`;
    5. For `choose`: `choice_id` in `allowed_candidate_ids`, non-empty `evidence_ids` all in
       `allowed_evidence_ids`, and hard strong/weak gate rejecting `auto_applicable=False`
       (e.g., `weak_inference` without independent corroboration);
    6. For `requery`: `allow_requery=True` and `request` in `VALID_REQUERY_REQUESTS`.
    """
    if not isinstance(raw_resp, dict):
        return (False, "response_not_json_object", None)

    bad_geo = _find_forbidden_geometry_key(raw_resp)
    if bad_geo is not None:
        return (False, f"forbidden_geometry_field:{bad_geo}", None)

    bad_code = _find_forbidden_code_snippet(raw_resp)
    if bad_code is not None:
        return (False, f"forbidden_code_snippet:{bad_code}", None)

    extra_keys = sorted(str(k) for k in raw_resp.keys() if str(k) not in ALLOWED_RELATION_RESPONSE_KEYS)
    if extra_keys:
        return (False, f"unexpected_response_keys:{','.join(extra_keys)}", None)

    expected_issue_id = str(issue_id or "").strip()
    resp_issue_id = raw_resp.get("issue_id")
    if not isinstance(resp_issue_id, str) or resp_issue_id.strip() != expected_issue_id:
        return (False, f"issue_id_mismatch:{resp_issue_id!r}!={expected_issue_id!r}", None)

    decision = raw_resp.get("decision")
    if not isinstance(decision, str) or decision not in VALID_RELATION_DECISIONS:
        return (False, f"invalid_decision:{decision!r}", None)

    rationale = raw_resp.get("rationale")
    if rationale is not None and not isinstance(rationale, str):
        return (False, "invalid_rationale_type", None)

    cand_id_set = {str(c) for c in (allowed_candidate_ids or []) if c}
    ev_id_set = {str(e) for e in (allowed_evidence_ids or []) if e}

    raw_ev_ids = raw_resp.get("evidence_ids")
    clean_ev_ids: list[str] = []
    if raw_ev_ids is not None:
        if not isinstance(raw_ev_ids, list):
            return (False, "invalid_evidence_ids_type", None)
        for item in raw_ev_ids:
            if not isinstance(item, str) or not item.strip() or item.strip() not in ev_id_set:
                return (False, f"invalid_evidence_id:{item!r}", None)
            s_item = item.strip()
            if s_item not in clean_ev_ids:
                clean_ev_ids.append(s_item)

    if decision == "choose":
        if raw_resp.get("request") not in (None, ""):
            return (False, "unexpected_request_for_choose", None)
        choice_id = raw_resp.get("choice_id")
        if not isinstance(choice_id, str) or choice_id not in cand_id_set:
            return (False, f"invalid_choice_id:{choice_id!r}", None)
        cand = (candidates_by_id or {}).get(choice_id)
        if not isinstance(cand, dict):
            return (False, f"unknown_candidate:{choice_id!r}", None)
        # Hard strong/weak evidence gate: weak_inference / auto_applicable=False cannot be auto-chosen!
        if cand.get("auto_applicable") is False or (
            str(cand.get("evidence_strength") or "") == "weak_inference"
            and cand.get("auto_applicable") is not True
        ):
            return (False, "weak_inference_without_corroboration", None)
        if not clean_ev_ids:
            return (False, "missing_evidence_ids", None)
        return (
            True,
            "ok",
            {
                "issue_id": expected_issue_id,
                "decision": "choose",
                "choice_id": choice_id,
                "evidence_ids": clean_ev_ids,
                "request": None,
                "rationale": str(rationale or ""),
            },
        )

    if decision == "requery":
        if not allow_requery:
            return (False, "requery_budget_exhausted", None)
        if raw_resp.get("choice_id") not in (None, ""):
            return (False, "unexpected_choice_id_for_requery", None)
        req_kind = raw_resp.get("request")
        if not isinstance(req_kind, str) or req_kind not in VALID_REQUERY_REQUESTS:
            return (False, f"invalid_requery_request:{req_kind!r}", None)
        return (
            True,
            "ok",
            {
                "issue_id": expected_issue_id,
                "decision": "requery",
                "choice_id": None,
                "evidence_ids": clean_ev_ids,
                "request": req_kind,
                "rationale": str(rationale or ""),
            },
        )

    # decision in ("keep", "abstain")
    if raw_resp.get("request") not in (None, ""):
        return (False, f"unexpected_request_for_{decision}", None)
    choice_id = raw_resp.get("choice_id")
    if choice_id not in (None, ""):
        if not isinstance(choice_id, str) or choice_id not in cand_id_set:
            return (False, f"invalid_choice_id:{choice_id!r}", None)
        eff_choice: str | None = choice_id
    else:
        eff_choice = "cand_keep_baseline" if (decision == "keep" and "cand_keep_baseline" in cand_id_set) else None

    return (
        True,
        "ok",
        {
            "issue_id": expected_issue_id,
            "decision": decision,
            "choice_id": eff_choice,
            "evidence_ids": clean_ev_ids,
            "request": None,
            "rationale": str(rationale or ""),
        },
    )


def _select_deterministic_relation_candidate(
    candidates: list[dict[str, Any]],
) -> tuple[str, dict[str, Any] | None, str]:
    """
    Offline deterministic candidate selector:
    - Selects ONLY among `auto_applicable=True` non-baseline candidates with
      `evidence_strength in ("direct", "corroborated")`;
    - If two top-priority candidates disagree on value (tie), conservatively returns `keep`.
    """
    baseline = next((c for c in candidates if c.get("candidate_id") == "cand_keep_baseline"), None)
    strong = [
        c for c in candidates
        if isinstance(c, dict)
        and c.get("candidate_id")
        and c.get("candidate_id") != "cand_keep_baseline"
        and c.get("auto_applicable") is True
        and str(c.get("evidence_strength") or "") in {"direct", "corroborated"}
    ]
    if not strong:
        return ("keep", baseline, "deterministic_no_strong_evidence")

    best_rank = min(_RELATION_STRENGTH_RANK.get(str(c.get("evidence_strength") or ""), 9) for c in strong)
    top_tier = [
        c for c in strong
        if _RELATION_STRENGTH_RANK.get(str(c.get("evidence_strength") or ""), 9) == best_rank
    ]

    # Detect ties across distinct values within the same highest evidence tier
    value_buckets: dict[Any, list[dict[str, Any]]] = {}
    for c in top_tier:
        sill_v = c.get("sill_height_mm")
        if isinstance(sill_v, (int, float)) and not isinstance(sill_v, bool) and math.isfinite(float(sill_v)):
            bkt: Any = int(round(float(sill_v) / 5.0))
        else:
            bkt = str(c.get("candidate_id"))
        value_buckets.setdefault(bkt, []).append(c)

    if len(value_buckets) > 1:
        return ("keep", baseline, "deterministic_tie_keep_baseline")

    winner = sorted(top_tier, key=lambda c: str(c.get("candidate_id")))[0]
    return ("choose", winner, f"deterministic_{winner.get('evidence_strength')}")


def _merge_requery_payload(
    cur_candidates: list[dict[str, Any]],
    cur_evidence: list[dict[str, Any]],
    requery_result: Any,
) -> tuple[list[str], int]:
    """Merge bounded candidates & evidence returned by `requery_fn` in place."""
    added_cids: list[str] = []
    added_ev_cnt = 0
    if not isinstance(requery_result, dict):
        return added_cids, added_ev_cnt

    idx_by_cid = {
        str(c.get("candidate_id")): i
        for i, c in enumerate(cur_candidates)
        if isinstance(c, dict) and c.get("candidate_id")
    }
    for cand in requery_result.get("candidates") or []:
        if not isinstance(cand, dict) or not cand.get("candidate_id"):
            continue
        cid = str(cand["candidate_id"])
        clean_cand = copy.deepcopy(cand)
        if cid in idx_by_cid:
            cur_candidates[idx_by_cid[cid]] = clean_cand
        else:
            idx_by_cid[cid] = len(cur_candidates)
            cur_candidates.append(clean_cand)
        added_cids.append(cid)

    new_ev = _normalize_evidence_list(requery_result.get("evidence"))
    if new_ev:
        cur_evidence.extend(new_ev)
        added_ev_cnt = len(new_ev)
    return added_cids, added_ev_cnt


def _strip_geometry_for_llm(obj: Any) -> Any:
    """Recursively remove forbidden geometry fields before constructing an LLM prompt payload."""
    if isinstance(obj, dict):
        return {
            k: _strip_geometry_for_llm(v)
            for k, v in obj.items()
            if str(k) not in FORBIDDEN_GEOMETRY_FIELDS
        }
    if isinstance(obj, list):
        return [_strip_geometry_for_llm(x) for x in obj]
    return obj


def resolve_relation(
    issue: dict[str, Any],
    candidates: list[dict[str, Any]],
    evidence: list[dict[str, Any]] | dict[str, Any] | None,
    *,
    mode: str = "offline_deterministic",
    client: Any = None,
    requery_fn: Any = None,
    max_requeries: int = 1,
    max_judgments: int = 2,
    cache: dict[str, dict[str, Any]] | None = None,
    budget_state: dict[str, Any] | None = None,
    prompt_version: str = "v1",
    images: list[str | bytes] | None = None,
) -> dict[str, Any]:
    """
    Bounded AI relation-adjudication protocol (`choose` / `keep` / `requery` / `abstain`).

    Guarantees:
    - Never emits raw coordinates, free dimensions, code snippets, or cross-issue IDs;
    - At most `max_requeries` (default 1) local requeries and `max_judgments` (default 2) model calls;
    - Offline mode makes ZERO network calls (`real_requests == 0`);
    - Any timeout, network failure, unconfigured client, non-JSON, or schema/gate violation
      gracefully degrades to compliant baseline `keep` with zero mutation.
    """
    t0 = time.perf_counter()
    issue_dict = copy.deepcopy(issue) if isinstance(issue, dict) else {}
    issue_id = str(issue_dict.get("issue_id") or "").strip()

    cur_candidates: list[dict[str, Any]] = [
        copy.deepcopy(c) for c in (candidates or []) if isinstance(c, dict) and c.get("candidate_id")
    ]
    cur_evidence: list[dict[str, Any]] = _normalize_evidence_list(evidence)

    def _index_candidates() -> dict[str, dict[str, Any]]:
        return {str(c["candidate_id"]): c for c in cur_candidates if c.get("candidate_id")}

    candidates_by_id = _index_candidates()
    baseline_cand = candidates_by_id.get("cand_keep_baseline")
    baseline_cid = "cand_keep_baseline" if baseline_cand is not None else None

    if mode == "offline_deterministic":
        model_id = "offline_deterministic"
    else:
        raw_model: Any = None
        if images and client is not None:
            get_stack = getattr(client, "_get_stack", None)
            if callable(get_stack):
                try:
                    v_stack = get_stack("vision")
                    if isinstance(v_stack, list) and v_stack:
                        raw_model = getattr(v_stack[0], "model", None)
                except Exception:
                    raw_model = None
            if not raw_model:
                raw_model = getattr(client, "model", None) or os.environ.get("CAD2BIM_VLM_MODEL", "")
        elif client is not None:
            raw_model = getattr(client, "model", None)
        model_id = str(
            raw_model
            or (os.environ.get("CAD2BIM_VLM_MODEL", "") if images else "")
            or os.environ.get("CAD2BIM_LLM_MODEL", "")
            or "openai_compatible"
        ).strip()

    img_tag = ""
    if images:
        h_img = hashlib.sha256()
        for img in images:
            if isinstance(img, (bytes, bytearray)):
                raw_img = bytes(img)
            elif isinstance(img, Path):
                try:
                    raw_img = img.read_bytes()
                except OSError as exc:
                    raw_img = f"<unreadable_path:{img}:{type(exc).__name__}>".encode("utf-8")
            elif isinstance(img, str) and not img.startswith("data:image/"):
                try:
                    img_path = Path(img)
                    is_file = img_path.is_file()
                except (OSError, ValueError):
                    is_file = False
                if is_file:
                    try:
                        raw_img = img_path.read_bytes()
                    except OSError as exc:
                        raw_img = f"<unreadable_path:{img}:{type(exc).__name__}>".encode("utf-8")
                else:
                    raw_img = img.encode("utf-8")
            else:
                raw_img = str(img).encode("utf-8")
            h_img.update(len(raw_img).to_bytes(8, "big"))
            h_img.update(raw_img)
        img_tag = f"|img:{h_img.hexdigest()[:16]}"

    cache_key = (
        f"{model_id}|{prompt_version}|{issue_id}|"
        f"{_stable_json_hash(cur_candidates)}|{_stable_json_hash(cur_evidence)}{img_tag}"
    )

    def _finalize(
        *,
        decision: str,
        choice_id: str | None,
        selected_candidate: dict[str, Any] | None,
        evidence_ids: list[str],
        requery_history: list[dict[str, Any]],
        real_requests: int,
        cache_hit: bool,
        valid_reply: bool,
        invalid_reply: bool,
        degraded: bool,
        reason: str,
        rationale: str = "",
        store_cache: bool = False,
    ) -> dict[str, Any]:
        elapsed_s = max(0.0, time.perf_counter() - t0)
        elapsed_ms = round(elapsed_s * 1000.0, 2)
        if isinstance(budget_state, dict) and budget_state.get("remaining_s") is not None:
            try:
                budget_state["remaining_s"] = max(0.0, float(budget_state["remaining_s"]) - elapsed_s)
            except (TypeError, ValueError):
                pass
        out = {
            "issue_id": issue_id,
            "decision": decision,
            "choice_id": choice_id,
            "selected_candidate": copy.deepcopy(selected_candidate) if isinstance(selected_candidate, dict) else None,
            "evidence_ids": list(evidence_ids),
            "requery_history": list(requery_history),
            "real_requests": int(real_requests),
            "cache_hit": bool(cache_hit),
            "valid_reply": bool(valid_reply),
            "invalid_reply": bool(invalid_reply),
            "degraded": bool(degraded),
            "reason": str(reason),
            "rationale": str(rationale or ""),
            "elapsed_ms": elapsed_ms,
        }
        if store_cache and cache is not None:
            cache[cache_key] = copy.deepcopy(out)
        return out

    # 1. Response cache hit check (zero network calls)
    if cache is not None and cache_key in cache:
        cached = copy.deepcopy(cache[cache_key])
        cached["cache_hit"] = True
        cached["real_requests"] = 0
        cached["elapsed_ms"] = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
        return cached

    # 2. Budget guard
    if isinstance(budget_state, dict) and budget_state.get("remaining_s") is not None:
        try:
            if float(budget_state["remaining_s"]) <= 0.0:
                return _finalize(
                    decision="keep",
                    choice_id=baseline_cid,
                    selected_candidate=baseline_cand,
                    evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                    requery_history=[],
                    real_requests=0,
                    cache_hit=False,
                    valid_reply=False,
                    invalid_reply=False,
                    degraded=True,
                    reason="budget_exhausted",
                )
        except (TypeError, ValueError):
            pass

    if mode not in VALID_MODES:
        return _finalize(
            decision="keep",
            choice_id=baseline_cid,
            selected_candidate=baseline_cand,
            evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
            requery_history=[],
            real_requests=0,
            cache_hit=False,
            valid_reply=False,
            invalid_reply=True,
            degraded=True,
            reason=f"unsupported_mode:{mode}",
        )

    requery_history: list[dict[str, Any]] = []
    max_req = max(0, int(max_requeries))
    max_jdg = max(1, int(max_judgments))

    # 3. Offline deterministic mode (strictly zero network calls)
    if mode == "offline_deterministic":
        dec, winner, reason = _select_deterministic_relation_candidate(cur_candidates)
        if (
            dec == "keep"
            and reason == "deterministic_no_strong_evidence"
            and callable(requery_fn)
            and max_req >= 1
            and max_jdg >= 2
        ):
            try:
                rq_res = requery_fn(issue_dict, "section_through_opening")
                added_cids, added_ev = _merge_requery_payload(cur_candidates, cur_evidence, rq_res)
                requery_history.append({
                    "request": "section_through_opening",
                    "added_candidate_ids": added_cids,
                    "added_evidence_count": added_ev,
                    "ok": True,
                })
                candidates_by_id = _index_candidates()
                baseline_cand = candidates_by_id.get("cand_keep_baseline")
                baseline_cid = "cand_keep_baseline" if baseline_cand is not None else None
                dec, winner, reason = _select_deterministic_relation_candidate(cur_candidates)
            except Exception as exc:
                requery_history.append({
                    "request": "section_through_opening",
                    "added_candidate_ids": [],
                    "added_evidence_count": 0,
                    "ok": False,
                    "error": type(exc).__name__,
                })

        chosen_cid = str(winner.get("candidate_id")) if isinstance(winner, dict) and winner.get("candidate_id") else baseline_cid
        chosen_ev = list(winner.get("evidence_ids") or []) if isinstance(winner, dict) else []
        return _finalize(
            decision=dec,
            choice_id=chosen_cid,
            selected_candidate=winner if isinstance(winner, dict) else baseline_cand,
            evidence_ids=chosen_ev,
            requery_history=requery_history,
            real_requests=0,
            cache_hit=False,
            valid_reply=False,
            invalid_reply=False,
            degraded=False,
            reason=reason,
            rationale=str((winner or {}).get("rationale") or ""),
            store_cache=True,
        )

    # 4. Online constrained mode (`openai_compatible`)
    eff_client = client
    if eff_client is None:
        eff_client = OpenAICompatibleClient()
        if not eff_client.is_configured():
            return _finalize(
                decision="keep",
                choice_id=baseline_cid,
                selected_candidate=baseline_cand,
                evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                requery_history=[],
                real_requests=0,
                cache_hit=False,
                valid_reply=False,
                invalid_reply=False,
                degraded=True,
                reason="llm_client_unconfigured",
            )
    elif hasattr(eff_client, "is_configured") and callable(eff_client.is_configured):
        cfg_ok: bool
        if images:
            try:
                sig = inspect.signature(eff_client.is_configured)
                accepts_role = "role" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_role = False
            cfg_ok = bool(eff_client.is_configured(role="vision")) if accepts_role else bool(eff_client.is_configured())
        else:
            cfg_ok = bool(eff_client.is_configured())
        if not cfg_ok:
            return _finalize(
                decision="keep",
                choice_id=baseline_cid,
                selected_candidate=baseline_cand,
                evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                requery_history=[],
                real_requests=0,
                cache_hit=False,
                valid_reply=False,
                invalid_reply=False,
                degraded=True,
                reason="llm_client_unconfigured",
            )

    real_requests = 0
    requery_count = 0

    for _judgment_idx in range(max_jdg):
        if isinstance(budget_state, dict) and budget_state.get("remaining_s") is not None:
            try:
                elapsed_so_far = max(0.0, time.perf_counter() - t0)
                if float(budget_state["remaining_s"]) - elapsed_so_far <= 0.0:
                    return _finalize(
                        decision="keep",
                        choice_id=baseline_cid,
                        selected_candidate=baseline_cand,
                        evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                        requery_history=requery_history,
                        real_requests=real_requests,
                        cache_hit=False,
                        valid_reply=False,
                        invalid_reply=False,
                        degraded=True,
                        reason="budget_exhausted",
                    )
            except (TypeError, ValueError):
                pass

        candidates_by_id = _index_candidates()
        allowed_cids = sorted(candidates_by_id.keys())
        allowed_ev_ids = _collect_allowed_evidence_ids(cur_candidates, cur_evidence)
        can_requery = (requery_count < max_req) and callable(requery_fn) and (_judgment_idx + 1 < max_jdg)

        payload = _strip_geometry_for_llm({
            "prompt_version": prompt_version,
            "issue": issue_dict,
            "candidates": cur_candidates,
            "evidence": cur_evidence,
            "requery_history": requery_history,
            "allow_requery": can_requery,
            "response_schema": {
                "allowed_keys": sorted(ALLOWED_RELATION_RESPONSE_KEYS),
                "decisions": sorted(VALID_RELATION_DECISIONS),
                "requery_requests": sorted(VALID_REQUERY_REQUESTS),
            },
        })
        allowed_choices = {
            "issue_id": issue_id,
            "decisions": sorted(VALID_RELATION_DECISIONS),
            "candidate_ids": allowed_cids,
            "evidence_ids": sorted(allowed_ev_ids),
            "requery_requests": sorted(VALID_REQUERY_REQUESTS) if can_requery else [],
        }

        real_requests += 1
        try:
            proto_ok, raw_resp = _call_structured_client(
                eff_client,
                "resolve_relation",
                payload,
                allowed_choices,
                images=images,
            )
            if not proto_ok:
                is_unconf_vision = raw_resp == "client_unconfigured_for_vision"
                return _finalize(
                    decision="keep",
                    choice_id=baseline_cid,
                    selected_candidate=baseline_cand,
                    evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                    requery_history=requery_history,
                    real_requests=real_requests,
                    cache_hit=False,
                    valid_reply=False,
                    invalid_reply=not is_unconf_vision,
                    degraded=True,
                    reason="llm_client_unconfigured_for_vision" if is_unconf_vision else "invalid_llm_client_protocol",
                )
        except Exception as exc:
            return _finalize(
                decision="keep",
                choice_id=baseline_cid,
                selected_candidate=baseline_cand,
                evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                requery_history=requery_history,
                real_requests=real_requests,
                cache_hit=False,
                valid_reply=False,
                invalid_reply=True,
                degraded=True,
                reason=f"llm_client_error:{type(exc).__name__}",
            )

        if raw_resp is None:
            last_meta = getattr(eff_client, "last_meta", None)
            meta_reason = str(last_meta.get("reason") or "abstained") if isinstance(last_meta, dict) else "empty"
            return _finalize(
                decision="keep",
                choice_id=baseline_cid,
                selected_candidate=baseline_cand,
                evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                requery_history=requery_history,
                real_requests=real_requests,
                cache_hit=False,
                valid_reply=False,
                invalid_reply=False,
                degraded=True,
                reason=f"llm_abstained:{meta_reason}",
            )

        if isinstance(raw_resp, str):
            try:
                raw_resp = json.loads(raw_resp)
            except Exception:
                return _finalize(
                    decision="keep",
                    choice_id=baseline_cid,
                    selected_candidate=baseline_cand,
                    evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                    requery_history=requery_history,
                    real_requests=real_requests,
                    cache_hit=False,
                    valid_reply=False,
                    invalid_reply=True,
                    degraded=True,
                    reason="invalid_json_response",
                )

        ok, val_reason, normalized = validate_relation_response(
            raw_resp,
            issue_id=issue_id,
            allowed_candidate_ids=allowed_cids,
            allowed_evidence_ids=allowed_ev_ids,
            candidates_by_id=candidates_by_id,
            allow_requery=can_requery,
        )
        if not ok or normalized is None:
            return _finalize(
                decision="keep",
                choice_id=baseline_cid,
                selected_candidate=baseline_cand,
                evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
                requery_history=requery_history,
                real_requests=real_requests,
                cache_hit=False,
                valid_reply=False,
                invalid_reply=True,
                degraded=True,
                reason=f"validation_rejected:{val_reason}",
            )

        if normalized["decision"] == "requery":
            requery_count += 1
            req_kind = str(normalized["request"])
            try:
                rq_res = requery_fn(issue_dict, req_kind)
                added_cids, added_ev = _merge_requery_payload(cur_candidates, cur_evidence, rq_res)
                requery_history.append({
                    "request": req_kind,
                    "added_candidate_ids": added_cids,
                    "added_evidence_count": added_ev,
                    "ok": True,
                })
                candidates_by_id = _index_candidates()
                baseline_cand = candidates_by_id.get("cand_keep_baseline")
                baseline_cid = "cand_keep_baseline" if baseline_cand is not None else None
            except Exception as exc:
                requery_history.append({
                    "request": req_kind,
                    "added_candidate_ids": [],
                    "added_evidence_count": 0,
                    "ok": False,
                    "error": type(exc).__name__,
                })
            continue

        chosen_cid = normalized["choice_id"]
        chosen_cand = candidates_by_id.get(chosen_cid) if chosen_cid else None
        return _finalize(
            decision=normalized["decision"],
            choice_id=chosen_cid,
            selected_candidate=chosen_cand,
            evidence_ids=normalized["evidence_ids"],
            requery_history=requery_history,
            real_requests=real_requests,
            cache_hit=False,
            valid_reply=True,
            invalid_reply=False,
            degraded=False,
            reason="llm_constrained_valid",
            rationale=normalized["rationale"],
            store_cache=True,
        )

    # Loop ended (e.g., max_judgments exhausted after requery without terminal decision)
    return _finalize(
        decision="keep",
        choice_id=baseline_cid,
        selected_candidate=baseline_cand,
        evidence_ids=list((baseline_cand or {}).get("evidence_ids") or []),
        requery_history=requery_history,
        real_requests=real_requests,
        cache_hit=False,
        valid_reply=False,
        invalid_reply=False,
        degraded=True,
        reason="max_judgments_exhausted",
    )
