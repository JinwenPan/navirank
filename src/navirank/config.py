from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    project_root = config_path.parent.parent
    config["_project_root"] = project_root
    for key in ("root", "results"):
        value = Path(config["data"][key])
        config["data"][key] = value if value.is_absolute() else project_root / value

    prompt = Path(config["llm"]["pointwise_prompt"])
    config["llm"]["pointwise_prompt"] = prompt if prompt.is_absolute() else project_root / prompt
    return config


def select_domains(config: dict[str, Any], raw: str | None) -> list[str]:
    configured = list(config["data"]["domains"])
    if raw is None:
        return configured
    selected = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(selected) - set(configured))
    if unknown:
        raise ValueError(f"Unknown domain(s): {', '.join(unknown)}")
    return selected


def domain_dir(config: dict[str, Any], domain: str) -> Path:
    return Path(config["data"]["root"]) / domain
