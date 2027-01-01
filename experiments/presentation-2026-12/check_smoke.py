"""Fail unless every config of a smoke run dir answered all its questions.

Usage: python check_smoke.py <run_dir> <expected_configs> [--needs-mcp-calls]
"""

import glob
import gzip
import json
import sys

run_dir, expected = sys.argv[1], int(sys.argv[2])
needs_mcp_calls = "--needs-mcp-calls" in sys.argv[3:]
paths = sorted(glob.glob(f"{run_dir}/configs/*.samples.json.gz"))
problems = []
if len(paths) != expected:
    problems.append(f"{len(paths)} configs with samples, expected {expected}")

mcp_calls = 0
for path in paths:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        results = json.load(handle)["results"]
    rows = results[0] if isinstance(results[0], list) else results
    bad = [
        r for r in rows
        if not (r.get("answer") or "").strip() or r.get("answer_valid") is False
    ]
    if bad:
        problems.append(f"{path}: {len(bad)} of {len(rows)} without a valid answer")
        print(json.dumps(bad[0].get("adapter_diagnostics"))[:600])
    with open(path.removesuffix(".samples.json.gz") + ".json", encoding="utf-8") as handle:
        metrics = json.load(handle)["results"][0]
    adapter = dict(metrics.get("adapter_metrics") or {})
    adapter.update(
        {k.removeprefix("adapter_"): v for k, v in metrics.items() if k.startswith("adapter_")}
    )
    shown = (
        "call_count", "call_success_rate", "answer_match_rate", "failed_sample_count",
    )
    print(path.rsplit("/", 1)[-1])
    print("  answers:", [(r.get("answer") or "")[:60] for r in rows[:2]])
    print("  adapter:", {k: adapter.get(k) for k in shown})
    mcp_calls += adapter.get("call_count") or 0
    if adapter.get("failed_sample_count"):
        problems.append(f"{path}: {adapter['failed_sample_count']} failed samples")

if needs_mcp_calls and not mcp_calls:
    problems.append("no MCP tool call in any config")
for problem in problems:
    print("PROBLEM:", problem)
sys.exit(1 if problems else 0)
