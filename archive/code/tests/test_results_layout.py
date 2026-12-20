from __future__ import annotations

import csv
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "artifacts" / "results"
SCRIPTS_ROOT = PROJECT_ROOT / "code" / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))

from migrate_results_layout import ALLOWED_TOP_DIRS, TOP_DIR_MAP  # noqa: E402
from project_paths import (  # noqa: E402
    ARCHIVE_RESULTS_ROOT,
    CURRENT_RESULTS_ROOT,
    HUMAN_RESULTS_ROOT,
    MODEL_RESULTS_ROOT,
    SERIAL_RESULTS_ROOT,
)


def test_results_top_level_is_small_and_fixed() -> None:
    directories = {path.name for path in RESULTS_ROOT.iterdir() if path.is_dir()}
    files = {path.name for path in RESULTS_ROOT.iterdir() if path.is_file()}
    assert directories == ALLOWED_TOP_DIRS
    assert files == {"README.md"}
    assert not list(RESULTS_ROOT.rglob(".DS_Store"))
    assert not [
        path
        for path in RESULTS_ROOT.rglob("*")
        if path.is_dir() and not any(path.iterdir())
    ]


def test_project_result_roots_match_layout() -> None:
    assert CURRENT_RESULTS_ROOT == RESULTS_ROOT / "current"
    assert HUMAN_RESULTS_ROOT == RESULTS_ROOT / "human"
    assert SERIAL_RESULTS_ROOT == RESULTS_ROOT / "serial"
    assert MODEL_RESULTS_ROOT == RESULTS_ROOT / "model"
    assert ARCHIVE_RESULTS_ROOT == RESULTS_ROOT / "archive"


def test_directory_migration_catalog_is_complete_and_unique() -> None:
    with (RESULTS_ROOT / "catalog" / "paths.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = [row for row in csv.DictReader(handle) if row["kind"] == "directory"]
    assert len(rows) == len(TOP_DIR_MAP) == 115
    assert {row["old_path"] for row in rows} == set(TOP_DIR_MAP)
    assert len({row["new_path"] for row in rows}) == len(rows)
    assert {row["status"] for row in rows} <= {"moved", "removed_empty"}
    assert all(row["new_path"].split("/", 1)[0] in ALLOWED_TOP_DIRS for row in rows)


def test_human_facing_result_links_exist() -> None:
    readmes = [
        RESULTS_ROOT / "README.md",
        RESULTS_ROOT / "catalog" / "README.md",
        RESULTS_ROOT / "current" / "README.md",
        RESULTS_ROOT / "human" / "README.md",
        RESULTS_ROOT / "model" / "README.md",
        RESULTS_ROOT / "serial" / "README.md",
    ]
    link_pattern = re.compile(r"\[[^]]+\]\(([^)]+)\)")
    missing: list[str] = []
    for readme in readmes:
        for target in link_pattern.findall(readme.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            if path and not (readme.parent / path).exists():
                missing.append(f"{readme.relative_to(PROJECT_ROOT)} -> {target}")
    assert not missing


def test_active_sources_do_not_reference_legacy_result_roots() -> None:
    roots = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / "code",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "docs",
        PROJECT_ROOT / "tests",
        RESULTS_ROOT / "current",
        RESULTS_ROOT / "human",
        RESULTS_ROOT / "model",
        RESULTS_ROOT / "serial",
    ]
    suffixes = {".csv", ".html", ".json", ".md", ".py", ".sh", ".txt", ".yaml", ".yml"}
    legacy_markers = tuple(f"artifacts/results/{name}" for name in TOP_DIR_MAP)
    offenders: list[str] = []
    for root in roots:
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            relative = path.relative_to(PROJECT_ROOT)
            if "archive" in relative.parts or path.name in {
                "migrate_results_layout.py",
                "rewrite_results_references.py",
            }:
                continue
            if path.stat().st_size > 5 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if any(marker in text for marker in legacy_markers):
                offenders.append(str(relative))
    assert not offenders
