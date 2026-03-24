"""
File I/O utilities: save results as JSON/CSV, load batches, helpers.
"""

from __future__ import annotations

import csv
import json
import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from config.settings import settings


class ResultSerializer:
    """Saves pipeline results to JSON and/or CSV."""

    def save(
        self,
        results: list[dict[str, Any]],
        batch_id: str = "",
        format_: str | None = None,
    ) -> dict[str, Path]:
        fmt = format_ or settings.output_format
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        name = f"results_{batch_id}_{ts}" if batch_id else f"results_{ts}"
        saved: dict[str, Path] = {}

        if fmt in ("json", "both"):
            path = settings.output_dir / "json" / f"{name}.json"
            self._save_json(results, path)
            saved["json"] = path

        if fmt in ("csv", "both"):
            path = settings.output_dir / "csv" / f"{name}.csv"
            self._save_csv(results, path)
            saved["csv"] = path

        return saved

    @staticmethod
    def _save_json(results: list[dict], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"JSON saved → {path} ({len(results)} records)")

    @staticmethod
    def _save_csv(results: list[dict], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        flat = [_flatten(r) for r in results]
        if not flat:
            return
        keys = list(flat[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(flat)
        logger.info(f"CSV saved → {path} ({len(flat)} rows)")


def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    items: list = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            items.append((new_key, json.dumps(v, ensure_ascii=False, default=str)))
        else:
            items.append((new_key, v))
    return dict(items)


def collect_image_files(
    directory: Path,
    extensions: tuple[str, ...] = (".tiff", ".tif", ".png", ".jpg", ".jpeg", ".pdf", ".docx"),
    recursive: bool = True,
) -> list[Path]:
    glob_fn = directory.rglob if recursive else directory.glob
    files: list[Path] = []
    for ext in extensions:
        files.extend(glob_fn(f"*{ext}"))
        files.extend(glob_fn(f"*{ext.upper()}"))
    return sorted(set(files))


def load_results_from_json(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    flat = [_flatten(r) for r in results]
    return pd.DataFrame(flat)


serializer = ResultSerializer()
