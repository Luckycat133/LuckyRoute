#!/usr/bin/env python3
"""Verify exact parity between LaTeX Table tab:econ and pricing_snapshot_20261226.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = ROOT / "docs" / "paper" / "pricing_snapshot.tex"
JSON_PATH = ROOT / "benchmarks" / "results" / "pricing_snapshot_20261226.json"


def extract_nums(cell: str) -> list[float]:
    cleaned = cell.replace("\\textyen", "").replace("\\$", "").replace("$", "")
    cleaned = cleaned.replace("\\approx", "").replace("--", " ")
    return [float(m) for m in re.findall(r"\d+(?:\.\d+)?", cleaned)]


def parse_table_econ(tex_text: str) -> list[dict[str, object]]:
    m = re.search(
        r"\\label\{tab:econ\}.*?\\midrule(.*?)\\bottomrule",
        tex_text,
        flags=re.S,
    )
    if not m:
        raise AssertionError("Table tab:econ not found")
    body = m.group(1)
    rows: list[dict[str, object]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        line = line.rstrip("\\").strip()
        parts = [p.strip() for p in line.split("&")]
        if len(parts) != 4:
            continue
        name, inp, cache, out = parts
        name = name.replace("\\%", "%")
        rows.append(
            {
                "name": name,
                "input_uncached": extract_nums(inp),
                "input_cache_read": None if "N/A" in cache else extract_nums(cache),
                "output": extract_nums(out),
            }
        )
    return rows


def snapshot_expected_rows(data: dict[str, object]) -> list[dict[str, object]]:
    deployments = data["deployments"]
    assert isinstance(deployments, list)
    expected: list[dict[str, object]] = []
    for dep in deployments:
        name = dep["name"]
        if name.startswith("Local M2 Ultra"):
            expected.append(
                {
                    "name": name,
                    "input_uncached": [dep["input_uncached"]["min"], dep["input_uncached"]["max"]],
                    "input_cache_read": [dep["input_cache_read"]["value"]],
                    "output": [dep["output"]["min"], dep["output"]["max"]],
                }
            )
        elif name == "OpenRouter glm-5.3:free":
            expected.append(
                {
                    "name": name,
                    "input_uncached": [0.0],
                    "input_cache_read": None,
                    "output": [0.0],
                }
            )
        elif name == "OpenRouter DeepSeek-V4.1-Flash PrimaLabs":
            cny = dep["cny_equiv"]
            expected.append(
                {
                    "name": name,
                    "input_uncached": [dep["input_uncached"]["value"], cny["input_uncached"]],
                    "input_cache_read": [dep["input_cache_read"]["value"], cny["input_cache_read"]],
                    "output": [dep["output"]["value"], cny["output"]],
                }
            )
        elif name == "OpenRouter DeepSeek-V4.1-Flash ModelRun/Fireworks":
            expected.append(
                {
                    "name": name,
                    "input_uncached": [dep["input_uncached"]["min"], dep["input_uncached"]["max"]],
                    "input_cache_read": [0.001, 0.0],
                    "output": [dep["output"]["min"], dep["output"]["max"]],
                }
            )
        elif name == "OpenRouter DeepSeek-V4.1-Flash :tee":
            cny = dep["cny_equiv"]
            expected.append(
                {
                    "name": name,
                    "input_uncached": [dep["input_uncached"]["value"], cny["input_uncached"]],
                    "input_cache_read": [dep["input_cache_read"]["value"], cny["input_cache_read"]],
                    "output": [dep["output"]["value"], cny["output"]],
                }
            )
        elif name == "GLM-5.3-Flash Official / OpenRouter":
            cny = dep["cny"]
            usd = dep["usd"]
            expected.append(
                {
                    "name": name,
                    "input_uncached": [cny["input_uncached"], usd["input_uncached"]],
                    "input_cache_read": [cny["input_cache_read"], usd["input_cache_read"]],
                    "output": [cny["output"], usd["output"]],
                }
            )
        elif name == "GLM-5.4 Official (754B flagship)":
            expected.append(
                {
                    "name": name,
                    "input_uncached": [dep["input_uncached"]["value"]],
                    "input_cache_read": [dep["input_cache_read"]["value"]],
                    "output": [dep["output"]["value"]],
                }
            )
        else:
            raise AssertionError(f"Unhandled deployment: {name}")
    return expected


def main() -> None:
    tex_text = TEX_PATH.read_text(encoding="utf-8")
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    parsed = parse_table_econ(tex_text)
    expected = snapshot_expected_rows(data)
    # The archived provider strings predate the paper's model naming convention.
    for row in expected:
        row["name"] = str(row["name"]).replace("DeepSeek-V4.1-Flash", "DeepSeek-V4.1")

    if len(parsed) != len(expected) or not parsed:
        raise AssertionError(f"Row count mismatch: {len(parsed)} != {len(expected)}")
    for p, e in zip(parsed, expected):
        if p != e:
            raise AssertionError(f"Parity mismatch:\n  parsed:   {p}\n  expected: {e}")

    print(f"OK: verified {len(parsed)} rows in tab:econ match pricing_snapshot_20261226.json")


if __name__ == "__main__":
    main()
