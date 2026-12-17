"""Shared strict input validation and deep-copy helpers for practical use cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
import json
import math
from typing import Any, Optional

from lossless_auditor import HostMessage


def validate_int(
    value: Any,
    name: str,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Validate an integer parameter, explicitly rejecting booleans and floats."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def validate_bool(value: Any, name: str) -> bool:
    """Validate a strict boolean flag."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def validate_non_empty_str(value: Any, name: str) -> str:
    """Validate a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty, non-whitespace string")
    return value


def materialize_sequence(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Any]:
    """Materialize an iterable (including generators) once while rejecting str/bytes/dict."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise TypeError(
            f"{name} must be a sequence or iterable of items, not {type(value).__name__}"
        )
    if not isinstance(value, Iterable):
        raise TypeError(
            f"{name} must be a sequence or iterable of items, got {type(value).__name__}"
        )
    items = list(value)
    if not allow_empty and not items:
        raise ValueError(f"{name} must not be empty")
    return items


def validate_metadata(value: Any, name: str) -> dict[str, Any]:
    """Validate and deep-copy JSON-safe metadata dictionaries (rejecting NaN/Inf)."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")

    visiting: set[int] = set()

    def _clone_json_safe(obj: Any, path: str) -> Any:
        if obj is None or isinstance(obj, (bool, int, str)):
            return obj
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"{path} contains non-finite float: {obj!r}")
            return obj
        if isinstance(obj, Mapping):
            obj_id = id(obj)
            if obj_id in visiting:
                raise ValueError(f"{path} contains a circular reference")
            visiting.add(obj_id)
            try:
                out: dict[str, Any] = {}
                for k, v in obj.items():
                    if not isinstance(k, str):
                        raise TypeError(
                            f"{path} keys must be strings, got {type(k).__name__}"
                        )
                    out[k] = _clone_json_safe(v, f"{path}[{k!r}]")
                return out
            finally:
                visiting.remove(obj_id)
        if isinstance(obj, (list, tuple)):
            obj_id = id(obj)
            if obj_id in visiting:
                raise ValueError(f"{path} contains a circular reference")
            visiting.add(obj_id)
            try:
                return [
                    _clone_json_safe(item, f"{path}[{idx}]")
                    for idx, item in enumerate(obj)
                ]
            finally:
                visiting.remove(obj_id)
        raise TypeError(
            f"{path} contains unsupported metadata type {type(obj).__name__}"
        )

    copied = _clone_json_safe(value, name)
    json.dumps(copied, allow_nan=False, sort_keys=True)
    return copied


def coerce_host_message(raw: Any, label: str) -> HostMessage:
    """Validate and defensively copy a HostMessage or message dict."""
    if isinstance(raw, HostMessage):
        role = validate_non_empty_str(raw.role, f"{label}.role")
        if not isinstance(raw.content, str):
            raise TypeError(
                f"{label}.content must be a string, got {type(raw.content).__name__}"
            )
        if raw.host_id is not None:
            validate_non_empty_str(raw.host_id, f"{label}.host_id")
        if raw.timestamp is not None:
            validate_non_empty_str(raw.timestamp, f"{label}.timestamp")
        meta = validate_metadata(raw.metadata, f"{label}.metadata")
        return HostMessage(
            role=role,
            content=raw.content,
            host_id=raw.host_id,
            timestamp=raw.timestamp,
            metadata=meta,
        )

    if isinstance(raw, Mapping):
        if "role" not in raw or "content" not in raw:
            raise ValueError(f"{label} must contain 'role' and 'content' fields")
        role = validate_non_empty_str(raw["role"], f"{label}.role")
        content = raw["content"]
        if not isinstance(content, str):
            raise TypeError(
                f"{label}.content must be a string, got {type(content).__name__}"
            )
        host_id = raw.get("host_id")
        if host_id is not None:
            validate_non_empty_str(host_id, f"{label}.host_id")
        timestamp = raw.get("timestamp")
        if timestamp is not None:
            validate_non_empty_str(timestamp, f"{label}.timestamp")
        meta = validate_metadata(raw.get("metadata"), f"{label}.metadata")
        return HostMessage(
            role=role,
            content=content,
            host_id=host_id,
            timestamp=timestamp,
            metadata=meta,
        )

    raise TypeError(
        f"{label} must be a HostMessage or mapping, got {type(raw).__name__}"
    )


def host_message_to_dict(msg: HostMessage) -> dict[str, Any]:
    """Serialize a HostMessage into a defensively copied plain dictionary."""
    return {
        "role": msg.role,
        "content": msg.content,
        "host_id": msg.host_id,
        "timestamp": msg.timestamp,
        "metadata": copy.deepcopy(msg.metadata),
    }
