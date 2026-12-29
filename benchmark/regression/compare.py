"""Paired comparison of two runs and the accept / reject / inconclusive verdict."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Mapping, Sequence

import numpy as np

from benchmark.regression.criteria import RegressionCriteria, as_criteria
from benchmark.regression.metrics import (
    MIN_DRIFT_PAIRS,
    LOWER_IS_BETTER,
    RAGAS_METRICS,
    coverage_threshold,
    covers,
    is_judgeable,
    sample_metrics,
)
from benchmark.regression.question_set import SampleKey, question_categories, sample_keys


@dataclass(frozen=True)
class Paired:
    """One metric's values on the samples both runs scored.

    ``clusters`` names the question of each sample. TechQA repeats each
    question with a second reference answer; both copies share documents and
    retrieval, so they are not independent evidence. Statistics resample and
    count whole clusters, never single rows.
    """

    baseline: np.ndarray
    candidate: np.ndarray
    clusters: tuple[str, ...]

    @classmethod
    def from_triples(cls, triples: Sequence[tuple[float, float, str]]) -> "Paired":
        return cls(
            baseline=np.array([b for b, _, _ in triples], dtype=float),
            candidate=np.array([c for _, c, _ in triples], dtype=float),
            clusters=tuple(q for _, _, q in triples),
        )

    @property
    def diffs(self) -> np.ndarray:
        return self.candidate - self.baseline

    @cached_property
    def groups(self) -> list[np.ndarray]:
        index: dict[str, list[int]] = {}
        for i, cluster in enumerate(self.clusters):
            index.setdefault(cluster, []).append(i)
        return [np.array(ix) for ix in index.values()]

    @property
    def is_binary(self) -> bool:
        return set(np.unique(np.concatenate([self.baseline, self.candidate]))) <= {0.0, 1.0}

    def bootstrap_ci(self, n_boot: int, seed: int) -> tuple[float, float]:
        """Paired cluster bootstrap 95% CI of the mean delta."""
        diffs = self.diffs
        sums = np.array([diffs[ix].sum() for ix in self.groups])
        counts = np.array([len(ix) for ix in self.groups])
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.groups), size=(n_boot, len(self.groups)))
        boot_means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        low, high = np.percentile(boot_means, [2.5, 97.5])
        return float(low), float(high)

    def sign_test(self) -> dict[str, Any]:
        """Exact two-sided sign test over questions (McNemar for 0/1 rows).

        Each question counts once: it favours the candidate when its mean
        outcome is higher there, the baseline when lower; ties drop out. With
        one row per question this is the exact McNemar test.
        """
        only_candidate = only_baseline = 0
        for ix in self.groups:
            delta = self.candidate[ix].mean() - self.baseline[ix].mean()
            only_candidate += int(delta > 0)
            only_baseline += int(delta < 0)
        n = only_candidate + only_baseline
        k = min(only_candidate, only_baseline)
        p_value = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
        return {"only_candidate": only_candidate, "only_baseline": only_baseline, "p_value": p_value}


def _metric_comparison(paired: Paired, criteria: RegressionCriteria) -> dict[str, Any]:
    delta = float(paired.diffs.mean())
    base_mean = float(paired.baseline.mean())
    entry: dict[str, Any] = {
        "n": len(paired.clusters),
        "n_questions": len(paired.groups),
        "baseline": base_mean,
        "candidate": float(paired.candidate.mean()),
        "delta": delta,
        "delta_pct": (delta / base_mean * 100) if base_mean else None,
        "ci95": paired.bootstrap_ci(criteria.n_boot, criteria.seed),
    }
    if paired.is_binary:
        entry["mcnemar"] = paired.sign_test()
    return entry


def _worsening(name: str, value: float) -> float:
    """Signed change in the *worse* direction (positive = worse)."""
    return value if name in LOWER_IS_BETTER else -value


def _ragas_coverage(
    base: Mapping[SampleKey, Mapping[str, Any]], cand: Mapping[SampleKey, Mapping[str, Any]], name: str
) -> dict[str, Any] | None:
    """How many judgeable samples have a ``name`` score in both runs.

    ``None`` when neither run attempted the metric; attempted without a single
    score is a gap like any other. Scores a rescore sidecar did not get merged
    for (``ragas_scores_unused``) count here, so the gap is reported, but a
    metric resting on them is not used. A pair with an empty answer in either
    run is not judgeable, whether or not a judge scored it (in-run RAGAS does).
    """
    if not any(
        name in (result.get(field) or {})
        for result in (*base.values(), *cand.values())
        for field in ("ragas_scores", "ragas_scores_unused")
    ):
        return None

    def score(result: Mapping[str, Any]) -> tuple[Any, bool]:
        value = sample_metrics(result)[name]
        if value is not None:
            return value, False
        value = (result.get("ragas_scores_unused") or {}).get(name)
        return value, value is not None

    judgeable = empty = scored = scored_base = scored_cand = 0
    unmerged = False
    for key, base_result in base.items():
        (b, b_unused), (c, c_unused) = score(base_result), score(cand[key])
        unmerged |= b_unused or c_unused
        if not (is_judgeable(base_result) and is_judgeable(cand[key])):
            empty += 1
            continue
        judgeable += 1
        scored_base += b is not None
        scored_cand += c is not None
        scored += b is not None and c is not None
    return {
        "judgeable": judgeable,
        "scored": scored,
        "left_out": judgeable - scored,
        "empty": empty,
        "scored_baseline": scored_base,
        "scored_candidate": scored_cand,
        "used": covers(scored, judgeable) and not unmerged,
    }


def gap_reason(name: str, coverage: Mapping[str, Mapping[str, Any]]) -> str:
    """Why ``name`` is missing from the comparison."""
    info = coverage.get(name)
    if info is None or info["used"]:
        return "not scored in both runs"
    if not info["scored_baseline"] or not info["scored_candidate"]:
        return (
            f"not scored in both runs: baseline {info['scored_baseline']}, candidate "
            f"{info['scored_candidate']} of {info['judgeable']} judgeable samples"
        )
    shared = f"scored in both runs for {info['scored']} of {info['judgeable']} judgeable samples"
    if covers(info["scored"], info["judgeable"]):
        return f"{shared}, but the rescore of one run covers less than {coverage_threshold()} of its own answers"
    return f"{shared}, below {coverage_threshold()}"


def _identical_input(
    base: Mapping[str, Any], cand: Mapping[str, Any], name: str
) -> bool:
    """Whether the judge of ``name`` saw the same input in both runs.

    Question and reference answer are equal for every pair (the sample key).
    ``faithfulness`` also judges the retrieved contexts, so it needs them
    recorded and equal. An empty list is not evidence of that: a run without
    stored contexts is rescored on contexts rebuilt from the corpus.
    """
    if base.get("answer") != cand.get("answer"):
        return False
    if name != "faithfulness":
        return True
    return bool(base.get("contexts")) and base.get("contexts") == cand.get("contexts")


def _require_drift_robust(
    verdict: dict[str, Any], corrected: Mapping[str, Any]
) -> dict[str, Any]:
    """``verdict``, or inconclusive when it does not survive the judge drift."""
    if corrected["decision"] == verdict["decision"]:
        return verdict
    return {
        **verdict,
        "decision": "inconclusive",
        "reasons": [
            *verdict["reasons"],
            f"not robust to judge drift: the verdict is {verdict['decision']} as scored, but "
            f"{corrected['decision']} with the drift measured on identical answers subtracted "
            "from the changed ones",
            *(r for r in corrected["reasons"] if r not in verdict["reasons"]),
        ],
        "breached_guardrails": sorted(
            set(verdict["breached_guardrails"]) & set(corrected["breached_guardrails"])
        ),
    }


def decide(
    metrics: Mapping[str, Mapping[str, Any]],
    criteria: RegressionCriteria,
    coverage: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Accept / reject / inconclusive from per-metric comparisons and criteria.

    ``coverage`` (``ragas_coverage`` of the comparison) only words the reasons;
    metrics below the threshold are already absent from ``metrics``.
    """
    coverage = coverage or {}
    primary = next((m for m in criteria.primary if m in metrics), None)
    reasons: list[str] = []
    skipped: list[str] = []

    breached_guardrails: list[str] = []
    for name, limits in criteria.guardrails.items():
        entry = metrics.get(name)
        if entry is None:
            skipped.append(name)
            continue
        worse = _worsening(name, entry["delta"])
        if limits.max_worsening is not None and worse > limits.max_worsening:
            breached_guardrails.append(name)
            reasons.append(f"{name} worsened by {worse:.4f} (> {limits.max_worsening})")
        if limits.max_worsening_pct is not None and entry["delta_pct"] is not None:
            worse_pct = _worsening(name, entry["delta_pct"])
            if worse_pct > limits.max_worsening_pct:
                breached_guardrails.append(name)
                reasons.append(f"{name} worsened by {worse_pct:.1f}% (> {limits.max_worsening_pct}%)")

    breached = bool(breached_guardrails)
    if primary is None:
        return {
            "decision": "reject" if breached else "inconclusive",
            "primary": None,
            "primary_fallback": False,
            "reasons": [
                *reasons,
                "no primary metric available in both runs",
                *(f"{m} {gap_reason(m, coverage)}" for m in criteria.primary if m in coverage),
            ],
            "skipped_guardrails": skipped,
            "breached_guardrails": sorted(set(breached_guardrails)),
        }
    primary_fallback = primary != criteria.primary[0]
    if primary_fallback:
        reasons.append(
            f"primary metric fell back to {primary} "
            f"({criteria.primary[0]} {gap_reason(criteria.primary[0], coverage)})"
        )

    entry = metrics[primary]
    # Orient delta and CI so that positive = better; a CI entirely above
    # zero is a significant gain, entirely below a significant loss.
    sign = -1.0 if primary in LOWER_IS_BETTER else 1.0
    gain = sign * entry["delta"]
    gain_low, gain_high = sorted(sign * bound for bound in entry["ci95"])

    if breached:
        decision = "reject"
    elif gain_high < 0:
        decision = "reject"
        reasons.append(f"{primary} significantly worse (gain {gain:.4f}, 95% CI {gain_low:.4f}..{gain_high:.4f})")
    elif gain_low > 0 and gain >= criteria.min_improvement:
        decision = "accept"
        reasons.append(f"{primary} improved by {gain:.4f} (95% CI {gain_low:.4f}..{gain_high:.4f})")
    else:
        decision = "inconclusive"
        reasons.append(
            f"{primary} gain {gain:.4f} (95% CI {gain_low:.4f}..{gain_high:.4f}) "
            f"not a significant improvement of at least {criteria.min_improvement}"
        )
    return {
        "decision": decision,
        "primary": primary,
        "primary_fallback": primary_fallback,
        "reasons": reasons,
        "skipped_guardrails": skipped,
        "breached_guardrails": sorted(set(breached_guardrails)),
    }


def compare_runs(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    criteria: RegressionCriteria | Mapping[str, Any],
    question_set: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Paired comparison of ``candidate`` against ``baseline`` plus a verdict.

    Both runs must cover the same questions; a comparison on different
    question sets is not fair and raises. Each metric is compared on the
    samples both runs scored: mean delta (candidate - baseline), paired
    cluster-bootstrap 95% CI, and an exact per-question sign test (McNemar)
    for 0/1 metrics. A RAGAS metric is used only when both runs scored at
    least 95 % of the judgeable samples (``ragas_coverage``); pairs with an
    empty answer in either run are not judgeable and stay out of it.

    RAGAS scores drift between judging sessions. A pair with identical judge
    input gets one judgment (the reference run's score for both). From
    ``MIN_DRIFT_PAIRS`` such pairs on, the mean difference the judge gave them
    is the run's ``judge_drift``, and the verdict holds only if it is the same
    with and without that drift subtracted from the other pairs.
    """
    criteria = as_criteria(criteria)
    base_keys, cand_keys = sample_keys(baseline), sample_keys(candidate)
    if set(base_keys) != set(cand_keys):
        missing = len(set(base_keys) - set(cand_keys))
        extra = len(set(cand_keys) - set(base_keys))
        raise ValueError(
            f"runs cover different question sets: candidate lacks {missing} "
            f"and adds {extra} baseline questions; rerun on the frozen set"
        )

    if question_set is not None:
        frozen_keys = sample_keys(question_set)
        if set(frozen_keys) != set(base_keys):
            raise ValueError(
                "runs do not cover the frozen question set "
                f"({len(base_keys)} run questions vs {len(frozen_keys)} frozen); "
                "rerun on the frozen dev or holdout split"
            )

    categories = question_categories(question_set)

    def by_key(results: Sequence[Mapping[str, Any]], keys: list[SampleKey]) -> dict:
        return {
            key: sample_metrics(result, categories.get(key, "unlabeled"))
            for key, result in zip(keys, results)
        }

    base, cand = by_key(baseline, base_keys), by_key(candidate, cand_keys)
    names = sorted({name for m in base.values() for name in m})
    base_results, cand_results = dict(zip(base_keys, baseline)), dict(zip(cand_keys, candidate))
    coverage = {
        name: info
        for name in sorted(RAGAS_METRICS)
        if (info := _ragas_coverage(base_results, cand_results, name)) is not None
    }
    judgeable = {key for key in base_keys if is_judgeable(base_results[key]) and is_judgeable(cand_results[key])}
    metrics: dict[str, dict[str, Any]] = {}
    corrected: dict[str, dict[str, Any]] = {}
    judge_drift: dict[str, dict[str, Any]] = {}
    for name in names:
        if name in coverage and not coverage[name]["used"]:
            continue
        # Per-sample metrics differ by category (no retrieval scores on
        # unanswerable questions), so compare on the samples both scored.
        keys = [
            key
            for key in base_keys
            if base[key].get(name) is not None and cand[key].get(name) is not None
            and (name not in RAGAS_METRICS or key in judgeable)
        ]
        if not keys:
            continue
        triples = [(base[key][name], cand[key][name], key[0]) for key in keys]
        if name not in RAGAS_METRICS:
            metrics[name] = corrected[name] = _metric_comparison(Paired.from_triples(triples), criteria)
            continue
        same = [_identical_input(base_results[key], cand_results[key], name) for key in keys]
        differences = [c - b for (b, c, _), identical in zip(triples, same) if identical]
        drift = float(np.mean(differences)) if len(differences) >= MIN_DRIFT_PAIRS else None
        judge_drift[name] = {"identical": len(differences), "drift": drift}
        shared = [(b, b if identical else c, q) for (b, c, q), identical in zip(triples, same)]
        without_drift = [
            (b, c if identical else c - (drift or 0.0), q)
            for (b, c, q), identical in zip(shared, same)
        ]
        metrics[name] = _metric_comparison(Paired.from_triples(shared), criteria)
        corrected[name] = _metric_comparison(Paired.from_triples(without_drift), criteria)
        if drift is not None:
            metrics[name]["drift_corrected"] = {
                key: corrected[name][key] for key in ("delta", "ci95")
            }

    return {
        "n": len(base_keys),
        "metrics": metrics,
        "ragas_coverage": coverage,
        "judge_drift": judge_drift,
        "verdict": _require_drift_robust(
            decide(metrics, criteria, coverage), decide(corrected, criteria, coverage)
        ),
    }
