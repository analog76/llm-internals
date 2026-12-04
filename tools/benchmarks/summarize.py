#!/usr/bin/env python3
"""Print a Markdown table from saved `vllm bench serve --save-result` JSON.

Expected keys (from vllm/benchmarks/serve.py on main, 26 Nov 2026):

  request_throughput, output_throughput,
  mean_ttft_ms, median_ttft_ms, p50_ttft_ms, p99_ttft_ms,
  mean_tpot_ms, median_tpot_ms, p50_tpot_ms, p99_tpot_ms,
  max_concurrency, completed, failed, total_output_tokens,
  plus optional metadata written at the top level: engine, mix,
  input_len, output_len.

p50_* is present only when 50 is in --metric-percentiles; this script
falls back to median_* if p50_* is missing.

Usage:
  python3 summarize.py DIR
  python3 summarize.py file1.json file2.json
  python3 summarize.py DIR --jsonl     # also read *.jsonl (one object per line)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if digits == 0:
        return f"{number:.0f}"
    return f"{number:.{digits}f}"


def _first(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _from_filename(path: Path) -> dict[str, Any]:
    """Parse engine, mix, lengths, concurrency from our filename pattern.

    Example: vllm-chat-1024x1024-c16.json
    """
    parsed: dict[str, Any] = {}
    name = path.stem
    match = re.match(
        r"^(?P<engine>[^-]+)-(?P<mix>[^-]+)-(?P<inp>\d+)x(?P<out>\d+)-c(?P<c>\d+)$",
        name,
    )
    if match:
        parsed["engine"] = match.group("engine")
        parsed["mix"] = match.group("mix")
        parsed["input_len"] = int(match.group("inp"))
        parsed["output_len"] = int(match.group("out"))
        parsed["max_concurrency"] = int(match.group("c"))
    return parsed


def load_records(path: Path, jsonl: bool) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    records: list[dict[str, Any]] = []
    if path.suffix == ".jsonl" or jsonl:
        for line_no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"skip {path}:{line_no}: {exc}", file=sys.stderr)
                continue
            if isinstance(obj, dict):
                obj.setdefault("_source", str(path))
                records.append(obj)
        return records
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # A file that is actually JSONL without the .jsonl suffix.
        return load_records(path, jsonl=True)
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                item.setdefault("_source", str(path))
                records.append(item)
    elif isinstance(obj, dict):
        obj.setdefault("_source", str(path))
        records.append(obj)
    return records


def row_from(data: dict[str, Any], source: Path | None = None) -> dict[str, Any]:
    extras = _from_filename(source) if source is not None else {}
    concurrency = _first(data, "max_concurrency", "max_concurrent_requests")
    if concurrency is None:
        concurrency = extras.get("max_concurrency")
    p50_ttft = _first(data, "p50_ttft_ms", "median_ttft_ms")
    p50_tpot = _first(data, "p50_tpot_ms", "median_tpot_ms")
    return {
        "source": data.get("_source") or (str(source) if source else ""),
        "engine": _first(data, "engine") or extras.get("engine") or "",
        "mix": _first(data, "mix") or extras.get("mix") or "",
        "concurrency": concurrency,
        "req_s": _first(data, "request_throughput"),
        "out_tok_s": _first(data, "output_throughput"),
        "p50_ttft": p50_ttft,
        "p99_ttft": _first(data, "p99_ttft_ms"),
        "p50_tpot": p50_tpot,
        "p99_tpot": _first(data, "p99_tpot_ms"),
        "completed": _first(data, "completed"),
        "failed": _first(data, "failed"),
        "total_out": _first(data, "total_output_tokens"),
    }


def sort_key(row: dict[str, Any]) -> tuple:
    mix_order = {"chat": 0, "summarization": 1, "reasoning": 2}
    try:
        conc = int(row["concurrency"])
    except (TypeError, ValueError):
        conc = 10**9
    return (
        str(row.get("engine") or ""),
        mix_order.get(str(row.get("mix") or ""), 50),
        str(row.get("mix") or ""),
        conc,
        str(row.get("source") or ""),
    )


def markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "engine",
        "mix",
        "concurrency",
        "req/s",
        "output tok/s",
        "p50 TTFT (ms)",
        "p99 TTFT (ms)",
        "p50 TPOT (ms)",
        "p99 TPOT (ms)",
        "completed",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["engine"] or "—"),
                    str(row["mix"] or "—"),
                    _num(row["concurrency"], 0),
                    _num(row["req_s"], 2),
                    _num(row["out_tok_s"], 1),
                    _num(row["p50_ttft"], 1),
                    _num(row["p99_ttft"], 1),
                    _num(row["p50_tpot"], 2),
                    _num(row["p99_tpot"], 2),
                    _num(row["completed"], 0),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def collect_paths(inputs: list[str], jsonl: bool) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            patterns = ["*.json", "*.jsonl"] if jsonl else ["*.json"]
            found = []
            for pattern in patterns:
                found.extend(sorted(path.glob(pattern)))
            # Skip the pytorch companion files vLLM also writes.
            paths.extend(p for p in found if not p.name.endswith(".pytorch.json"))
        elif path.is_file():
            paths.append(path)
        else:
            print(f"not found: {path}", file=sys.stderr)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize vllm bench serve --save-result JSON as a Markdown table."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        default=["."],
        help="Result directory or JSON files (default: current directory).",
    )
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="Also read *.jsonl files (one JSON object per line).",
    )
    args = parser.parse_args(argv)

    paths = collect_paths(args.inputs, args.jsonl)
    if not paths:
        print("No JSON result files found.", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for path in paths:
        for record in load_records(path, jsonl=args.jsonl or path.suffix == ".jsonl"):
            if "request_throughput" not in record and "output_throughput" not in record:
                print(f"skip {path}: no throughput keys (not a vllm bench result?)", file=sys.stderr)
                continue
            rows.append(row_from(record, path))

    if not rows:
        print("No usable vllm bench records found.", file=sys.stderr)
        return 1

    rows.sort(key=sort_key)
    print(markdown_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
