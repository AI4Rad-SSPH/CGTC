# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import yaml


def dict_to_ns(value: Any) -> Any:
    if isinstance(value, dict):
        return NS(**{k: dict_to_ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [dict_to_ns(v) for v in value]
    return value


def ns_to_dict(value: Any) -> Any:
    if isinstance(value, NS):
        return {k: ns_to_dict(getattr(value, k)) for k in vars(value)}
    if isinstance(value, list):
        return [ns_to_dict(v) for v in value]
    return value


def load_config(path: Path) -> NS:
    return dict_to_ns(yaml.safe_load(path.read_text(encoding="utf-8")))


def set_cfg(obj: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = obj
    for part in parts[:-1]:
        if isinstance(cur, dict):
            cur = cur.setdefault(part, {})
        else:
            if not hasattr(cur, part):
                setattr(cur, part, NS())
            cur = getattr(cur, part)
    if isinstance(cur, dict):
        cur[parts[-1]] = value
    else:
        setattr(cur, parts[-1], value)
