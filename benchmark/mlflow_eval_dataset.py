"""MLflow GenAI evaluation dataset registration (issue #50).

Registers the benchmark dataset once as an MLflow GenAI evaluation dataset
(``mlflow.genai.datasets``) so per-sample scores stay comparable between
config runs in the UI: every sample becomes a record with the question as
input and the #43 ground truth (``sample_expectations``) as expectations.
The dataset is versioned and tagged by dataset name, subset and sample
size; repeated registrations reuse the existing dataset.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from config import BenchmarkConfig

logger = logging.getLogger(__name__)

# Tag keys under which the dataset identity stays visible in the UI.
TAG_DATASET = "benchmark.dataset_name"
TAG_SUBSET = "benchmark.dataset_subset"
TAG_SAMPLE_SIZE = "benchmark.dataset_sample_size"
TAG_DIGEST = "benchmark.samples_digest"


def evaluation_dataset_name(config: BenchmarkConfig) -> str:
    """Dataset identity as an MLflow-safe name: what was benchmarked."""
    size = config.dataset_sample_size or "all"
    raw = f"benchmark_{config.dataset_name}_{config.dataset_subset}_n{size}"
    return re.sub(r"[^A-Za-z0-9\-_.]", "_", raw)


def _samples_digest(samples: Sequence[dict[str, Any]]) -> str:
    """Stable digest of the sample selection, for version comparison."""
    hasher = hashlib.sha256()
    for sample in samples:
        hasher.update(str(sample.get("question")).encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()[:16]


def _records(samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    from benchmark.tracing import sample_expectations

    return [
        {
            "inputs": {"question": str(sample.get("question") or "")},
            "expectations": sample_expectations(sample),
        }
        for sample in samples
    ]


def register_eval_dataset(
    config: BenchmarkConfig,
    samples: Sequence[dict[str, Any]],
    *,
    experiment_id: str | None = None,
) -> str | None:
    """Register (once) and return the GenAI evaluation dataset's name.

    Disabled configs, empty sample lists and registration failures are
    non-fatal: the benchmark run itself must never fail because of this.
    Returns ``None`` when nothing was registered.
    """
    if not config.mlflow_eval_dataset_enabled or not samples:
        return None
    from mlflow.genai.datasets import (
        create_dataset,
        get_dataset,
        set_dataset_tags,
    )

    name = evaluation_dataset_name(config)
    tags = {
        TAG_DATASET: config.dataset_name,
        TAG_SUBSET: config.dataset_subset,
        TAG_SAMPLE_SIZE: str(config.dataset_sample_size or "all"),
        TAG_DIGEST: _samples_digest(samples),
    }
    try:
        try:
            dataset = get_dataset(name)
            logger.info("Reusing existing MLflow evaluation dataset %s", name)
        except Exception:
            dataset = create_dataset(
                name=name,
                experiment_id=[experiment_id] if experiment_id else None,
                tags=dict(tags),
            )
            dataset.merge_records(_records(samples))
            logger.info(
                "Registered MLflow evaluation dataset %s (%d samples)", name, len(samples)
            )
        set_dataset_tags(dataset.dataset_id, dict(tags))
        return name
    except Exception as exc:
        logger.warning("MLflow evaluation dataset registration failed (non-fatal): %s", exc)
        return None
