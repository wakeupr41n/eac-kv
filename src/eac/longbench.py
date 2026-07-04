#!/usr/bin/env python3
"""Utilities for LongBench-style KV capacity endpoints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        return _as_list(value.tolist())
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return [text]
            return _as_list(parsed)
        return [text]
    return [value]


def normalize_answers(value: Any) -> list[str]:
    answers = []
    for item in _as_list(value):
        text = str(item).strip()
        if text:
            answers.append(text)
    return answers


def normalize_classes(value: Any) -> list[str]:
    classes = []
    seen = set()
    for item in _as_list(value):
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            classes.append(text)
    return classes


def longbench_prompt(row: dict[str, Any]) -> str:
    """Build a stable prompt from common LongBench row fields."""

    context = str(row.get("context") or row.get("document") or row.get("passage") or "").strip()
    question = str(row.get("input") or row.get("question") or row.get("query") or row.get("prompt") or "").strip()
    if context and question:
        return f"{context}\n\nQuestion: {question}\nAnswer:"
    if question:
        return f"{question}\nAnswer:"
    if context:
        return f"{context}\n\nAnswer:"
    return "Answer:"


def normalize_longbench_row(row: dict[str, Any], *, task: str = "longbench") -> dict[str, Any] | None:
    answers = normalize_answers(row.get("answers", row.get("answer", row.get("label"))))
    if not answers:
        return None
    prompt = longbench_prompt(row)
    if not prompt.strip():
        return None
    classes = normalize_classes(row.get("all_classes", row.get("classes", row.get("options"))))
    return {
        "task": task,
        "prompt": prompt,
        "answer": answers[0],
        "answers": answers,
        "all_classes": classes,
        "context": str(row.get("context") or ""),
        "input": str(row.get("input") or row.get("question") or row.get("query") or ""),
        "length": row.get("length"),
        "raw": dict(row),
    }


def _load_json_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size < 32:
        snippet = path.read_text(errors="replace").strip()
        raise ValueError(f"LongBench data file {path} is too small to be valid: {snippet!r}")
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path) as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid JSONL in {path} at line {line_number}: {line[:80]!r}") from exc
                    if not isinstance(row, dict):
                        raise ValueError(f"LongBench JSONL rows must be objects in {path} at line {line_number}")
                    rows.append(row)
        if not rows:
            raise ValueError(f"LongBench data file {path} contained no rows")
        return rows
    with open(path) as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict):
        for key in ("data", "rows", "examples"):
            if isinstance(payload.get(key), list):
                return [dict(row) for row in payload[key]]
    raise ValueError(f"could not read LongBench rows from {path}")


def _load_json_rows_from_zip(path: Path, *, task: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    task_name = str(task).lower()
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        candidates = [
            name for name in names
            if Path(name).suffix.lower() in {".json", ".jsonl"}
            and task_name in Path(name).stem.lower()
        ]
        if not candidates:
            candidates = [
                name for name in names
                if Path(name).suffix.lower() in {".json", ".jsonl"}
                and task_name in name.lower().split("/")
            ]
        if not candidates:
            preview = ", ".join(names[:10])
            raise FileNotFoundError(f"could not locate task {task!r} inside {path}; first entries: {preview}")
        member = sorted(candidates, key=lambda name: (len(Path(name).parts), name))[0]
        with archive.open(member) as handle:
            text = handle.read().decode("utf-8")
    if Path(member).suffix.lower() == ".jsonl":
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL in {path}!{member} at line {line_number}: {line[:80]!r}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"LongBench JSONL rows must be objects in {path}!{member} at line {line_number}")
            rows.append(row)
        if not rows:
            raise ValueError(f"LongBench zip member {path}!{member} contained no rows")
        return rows
    payload = json.loads(text)
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict):
        for key in ("data", "rows", "examples"):
            if isinstance(payload.get(key), list):
                return [dict(row) for row in payload[key]]
    raise ValueError(f"could not read LongBench rows from {path}!{member}")


def load_longbench_examples(
    *,
    task: str,
    split: str = "test",
    hf_name: str = "THUDM/LongBench",
    data_file: str | None = None,
    max_examples: int | None = None,
    skip_examples: int = 0,
    min_context_chars: int = 0,
) -> list[dict[str, Any]]:
    """Load LongBench examples from HF datasets or a local json/jsonl/parquet file."""

    rows: list[dict[str, Any]]
    if data_file:
        path = Path(data_file)
        suffix = path.suffix.lower()
        if suffix in {".json", ".jsonl"}:
            rows = _load_json_rows(path)
        elif suffix == ".zip":
            rows = _load_json_rows_from_zip(path, task=task)
        elif suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            rows = [dict(row) for row in table.to_pylist()]
        else:
            raise ValueError(f"unsupported LongBench data file suffix: {suffix}")
    else:
        rows = _load_longbench_from_hf_files(hf_name=hf_name, task=task, split=split)
    examples = []
    skipped = 0
    for row in rows:
        example = normalize_longbench_row(row, task=task)
        if example is None:
            continue
        if min_context_chars and len(example.get("context", "")) < int(min_context_chars):
            continue
        if skipped < int(skip_examples):
            skipped += 1
            continue
        examples.append(example)
        if max_examples is not None and len(examples) >= int(max_examples):
            break
    if not examples:
        raise ValueError("no usable LongBench examples were loaded")
    return examples


def _load_longbench_from_hf_files(*, hf_name: str, task: str, split: str) -> list[dict[str, Any]]:
    """Load LongBench without dataset scripts, which newer datasets forbids."""

    from huggingface_hub import hf_hub_download, list_repo_files

    repo_files = list_repo_files(repo_id=hf_name, repo_type="dataset")
    candidates = [
        f"data/{task}.jsonl",
        f"data/{task}.json",
        f"{task}.jsonl",
        f"{task}.json",
        f"data/{split}/{task}.jsonl",
        f"data/{split}/{task}.json",
        f"{split}/{task}.jsonl",
        f"{split}/{task}.json",
    ]
    path_in_repo = next((path for path in candidates if path in repo_files), None)
    if path_in_repo is None:
        matches = [path for path in repo_files if Path(path).stem == task and Path(path).suffix.lower() in {".json", ".jsonl"}]
        if matches:
            path_in_repo = sorted(matches)[0]
    if path_in_repo is None:
        zip_matches = [path for path in repo_files if Path(path).suffix.lower() == ".zip"]
        if zip_matches:
            local_path = hf_hub_download(repo_id=hf_name, repo_type="dataset", filename=sorted(zip_matches)[0])
            return _load_json_rows_from_zip(Path(local_path), task=task)
        raise FileNotFoundError(f"could not locate LongBench task {task!r} in {hf_name}; checked {len(repo_files)} files")
    local_path = hf_hub_download(repo_id=hf_name, repo_type="dataset", filename=path_in_repo)
    return _load_json_rows(Path(local_path))


def longbench_texts(examples: list[dict[str, Any]]) -> list[str]:
    return [str(example["prompt"]) for example in examples]


def candidate_answers(
    example: dict[str, Any],
    pool: list[dict[str, Any]],
    *,
    n_decoys: int = 3,
    seed: int = 0,
    prefer_classes: bool = True,
) -> tuple[list[str], int]:
    """Return candidates and the correct index for a margin endpoint."""

    import numpy as np

    answers = normalize_answers(example.get("answers", example.get("answer")))
    if not answers:
        raise ValueError("example has no answer")
    correct = answers[0]
    if prefer_classes and example.get("all_classes"):
        candidates = normalize_classes(example.get("all_classes"))
        if correct not in candidates:
            candidates = [correct] + [item for item in candidates if item != correct]
        return candidates, candidates.index(correct)
    rng = np.random.default_rng(seed)
    decoys = []
    seen = {correct}
    pool_answers = []
    for item in pool:
        pool_answers.extend(normalize_answers(item.get("answers", item.get("answer"))))
    rng.shuffle(pool_answers)
    for answer in pool_answers:
        if answer in seen:
            continue
        seen.add(answer)
        decoys.append(answer)
        if len(decoys) >= int(n_decoys):
            break
    candidates = [correct] + decoys
    order = list(range(len(candidates)))
    rng.shuffle(order)
    shuffled = [candidates[idx] for idx in order]
    return shuffled, order.index(0)
