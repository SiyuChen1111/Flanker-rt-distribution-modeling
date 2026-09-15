#!/usr/bin/env python3
"""Rewrite active repository references after the results layout migration."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from migrate_results_layout import PROJECT_ROOT, TOP_DIR_MAP


RESULTS_ROOT = PROJECT_ROOT / "artifacts" / "results"
TEXT_SUFFIXES = {
    ".csv",
    ".html",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
ABSOLUTE_RESULT_REF = re.compile(r"artifacts/results/[^\s`'\"<>|)\\]+")
MARKDOWN_LINK = re.compile(r"(\[[^\]]*\]\()([^):#][^)]*)(\))")


def load_file_map() -> tuple[dict[str, str], dict[str, str]]:
    old_to_new: dict[str, str] = {}
    new_to_old: dict[str, str] = {}
    path = RESULTS_ROOT / "catalog" / "paths.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["kind"] != "file" or row["status"] == "removed_junk":
                continue
            old_to_new[row["old_path"]] = row["new_path"]
            new_to_old.setdefault(row["new_path"], row["old_path"])
    return old_to_new, new_to_old


def map_old_result_path(path: str, old_to_new: dict[str, str]) -> str:
    trailing = "/" if path.endswith("/") else ""
    clean = path.rstrip("/")
    if clean in old_to_new:
        return old_to_new[clean] + trailing
    first, separator, remainder = clean.partition("/")
    if first in TOP_DIR_MAP:
        mapped = TOP_DIR_MAP[first]
        if separator:
            mapped = f"{mapped}/{remainder}"
        return mapped + trailing
    return path


def rewrite_absolute_refs(text: str, old_to_new: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        suffix = ""
        while token and token[-1] in ".,;:":
            suffix = token[-1] + suffix
            token = token[:-1]
        relative = token.removeprefix("artifacts/results/")
        mapped = map_old_result_path(relative, old_to_new)
        return f"artifacts/results/{mapped}{suffix}"

    return ABSOLUTE_RESULT_REF.sub(replace, text)


def rewrite_result_root_literals(text: str) -> str:
    for old, new in sorted(TOP_DIR_MAP.items(), key=lambda item: -len(item[0])):
        text = text.replace(f'RESULTS_ROOT / "{old}"', f'RESULTS_ROOT / "{new}"')
        text = text.replace(f"RESULTS_ROOT / '{old}'", f"RESULTS_ROOT / '{new}'")
    return text


def rewrite_markdown_links(
    text: str,
    current_relative: str,
    old_to_new: dict[str, str],
    new_to_old: dict[str, str],
) -> str:
    old_document = new_to_old.get(current_relative)
    if old_document is None:
        return text

    def replace(match: re.Match[str]) -> str:
        target = match.group(2)
        if target.startswith(("/", "http://", "https://", "mailto:")):
            return match.group(0)
        anchor = ""
        if "#" in target:
            target, anchor = target.split("#", 1)
            anchor = "#" + anchor
        current_target = RESULTS_ROOT / Path(current_relative).parent / target
        if current_target.exists():
            return match.group(0)
        old_target = (Path(old_document).parent / target).as_posix()
        old_target = Path(old_target).as_posix()
        while old_target.startswith("../"):
            old_target = old_target[3:]
        mapped = map_old_result_path(old_target, old_to_new)
        if mapped == old_target:
            return match.group(0)
        new_parent = Path(current_relative).parent
        relative = Path(
            __import__("os").path.relpath(RESULTS_ROOT / mapped, RESULTS_ROOT / new_parent)
        ).as_posix()
        return f"{match.group(1)}{relative}{anchor}{match.group(3)}"

    return MARKDOWN_LINK.sub(replace, text)


def candidate_files() -> list[Path]:
    roots = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / "code",
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "docs",
        PROJECT_ROOT / "tests",
        RESULTS_ROOT / "catalog",
        RESULTS_ROOT / "current",
        RESULTS_ROOT / "human",
        RESULTS_ROOT / "model",
        RESULTS_ROOT / "serial",
    ]
    excluded = {
        RESULTS_ROOT / "catalog" / "paths.csv",
        RESULTS_ROOT / "catalog" / "files.csv",
    }
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        if not root.exists():
            continue
        for path in root.rglob("*"):
            result_relative = (
                path.relative_to(RESULTS_ROOT)
                if RESULTS_ROOT in path.parents
                else None
            )
            if (
                path.is_file()
                and path.suffix.lower() in TEXT_SUFFIXES
                and path not in excluded
                and path.stat().st_size <= 5 * 1024 * 1024
                and "__pycache__" not in path.parts
                and not (
                    result_relative is not None
                    and "archive" in result_relative.parts
                )
            ):
                files.append(path)
    return sorted(set(files))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    old_to_new, new_to_old = load_file_map()
    changed: list[Path] = []
    for path in candidate_files():
        if path.name in {"migrate_results_layout.py", "rewrite_results_references.py"}:
            continue
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        updated = rewrite_absolute_refs(original, old_to_new)
        updated = rewrite_result_root_literals(updated)
        if RESULTS_ROOT in path.parents and path.suffix.lower() in {".md", ".html"}:
            relative = path.relative_to(RESULTS_ROOT).as_posix()
            updated = rewrite_markdown_links(
                updated, relative, old_to_new, new_to_old
            )
        if updated != original:
            changed.append(path)
            if args.apply:
                path.write_text(updated, encoding="utf-8")
    print(f"Reference files requiring updates: {len(changed)}; apply={args.apply}")
    for path in changed:
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
