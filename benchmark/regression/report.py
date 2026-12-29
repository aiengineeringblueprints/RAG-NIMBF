"""Markdown rendering of a regression comparison."""

from __future__ import annotations

from typing import Any, Mapping

from benchmark.regression.compare import gap_reason
from benchmark.regression.metrics import MIN_DRIFT_PAIRS


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return str(value) if isinstance(value, int) else f"{value:.{digits}f}"


def _coverage_lines(coverage: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not coverage:
        return []
    lines = ["RAGAS coverage:"]
    for name, info in coverage.items():
        line = (
            f"- `{name}`: {info['scored']} of {info['judgeable']} judgeable samples scored in both runs, "
            f"{info['left_out']} left out"
        )
        if info["empty"]:
            line += f"; {info['empty']} not judgeable (empty answer)"
        lines.append(line + ("" if info["used"] else "; **metric not used**"))
    return [*lines, ""]


def _drift_lines(comparison: Mapping[str, Any]) -> list[str]:
    drift = comparison.get("judge_drift") or {}
    if not drift:
        return []
    lines = ["Judge drift:"]
    for name, info in drift.items():
        if info["drift"] is None:
            lines.append(
                f"- `{name}`: not estimated ({info['identical']} pairs with identical "
                f"judge input, {MIN_DRIFT_PAIRS} needed)"
            )
            continue
        corrected = comparison["metrics"][name]["drift_corrected"]
        low, high = corrected["ci95"]
        lines.append(
            f"- `{name}`: {info['identical']} pairs with identical judge input, scored "
            f"{info['drift']:+.4f} apart (one judgment used); delta without drift "
            f"{corrected['delta']:+.4f} (95% CI {low:+.4f}..{high:+.4f})"
        )
    return [*lines, ""]


def render_report(report: Mapping[str, Any]) -> str:
    lines = [f"# Blueprint regression report ({report['split']} split)", ""]
    for name, path in report["runs"].items():
        lines.append(f"- **{name}**: `{path}`")
    lines.append("")
    check = report.get("config_check")
    if check:
        lines.append(f"Config check: **{check['status']}**")
        if check["missing"]:
            lines.append(f"- no recorded config for: {', '.join(check['missing'])}")
        for field, values in check["mismatches"].items():
            lines.append(f"- evaluation setting `{field}` differs: {values}")
        for ref, changed in check["changed"].items():
            components = ", ".join(f"`{field}`" for field in changed) or "none"
            lines.append(f"- candidate changes vs {ref}: {components}")
        lines.append("")
    rescore = report.get("ragas_rescore")
    if rescore:
        lines.append("RAGAS rescore sidecars: " + ", ".join(
            f"{name} **{info['status']}**" for name, info in rescore.items()))
        lines += [f"- {name}: {info['reason']}" for name, info in rescore.items() if info["status"] != "absent"]
        lines.append("")
    for ref, comparison in report["comparisons"].items():
        verdict = comparison["verdict"]
        coverage = comparison.get("ragas_coverage", {})
        lines += [
            f"## Candidate vs {ref}: **{verdict['decision']}**",
            "",
            f"Primary metric: `{verdict['primary']}`" + (" (fallback)" if verdict.get("primary_fallback") else ""),
            "",
            *[f"- {reason}" for reason in verdict["reasons"]],
            *[f"- guardrail `{g}` breached" for g in verdict.get("breached_guardrails", [])],
            *[f"- guardrail `{g}` skipped: {gap_reason(g, coverage)}" for g in verdict["skipped_guardrails"]],
            "",
            *_coverage_lines(coverage),
            *_drift_lines(comparison),
            f"| metric | {ref} | candidate | delta | 95% CI | sign test p | n |",
            "|---|---|---|---|---|---|---|",
        ]
        for metric, entry in comparison["metrics"].items():
            p_value = entry.get("mcnemar", {}).get("p_value")
            low, high = entry["ci95"]
            lines.append(
                f"| {metric} | {_fmt(entry['baseline'])} | {_fmt(entry['candidate'])} | "
                f"{_fmt(entry['delta'])} | {_fmt(low)}..{_fmt(high)} | {_fmt(p_value, 3)} | {entry['n']} |"
            )
        lines.append("")
    lines += ["## Dimensions per run", ""]
    for name, summary in report["summaries"].items():
        lines.append(f"### {name} (n={summary['n']})")
        for dim, info in summary["dimensions"].items():
            if info["status"] == "ok":
                values = ", ".join(f"{k}={_fmt(v)}" for k, v in info["metrics"].items())
                lines.append(f"- {dim}: {values}")
            else:
                lines.append(f"- {dim}: unavailable — {info['reason']}")
        lines.append("")
    return "\n".join(lines)
