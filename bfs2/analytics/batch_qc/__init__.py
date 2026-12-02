"""Batch-effect QC for feature tables pooled from several projects.

Detects, grades and attributes batch effects with effect sizes (never
p-values), separating technical shifts from differences between the samples
each batch imaged by using bridge units (the same well in two batches).

- :mod:`.types` -- frozen, JSON-round-trippable contracts and the editable
  :class:`SeverityRubric`.
- :mod:`.metrics` -- feature grouping, per-batch sampling, cell-level and
  unit-level effect sizes, data completeness, segmentation drift.
- :mod:`.mixing` -- multivariate mixing (PCA batch R2, iLISI, classifier skill).
- :mod:`.design` -- bridge units, bridge residuals, confounding, controls.
- :mod:`.severity` -- grades, attribution and the overall verdict.

Pure numpy/pandas/scipy/scikit-learn; names are imported lazily so reading
the contracts does not load scikit-learn.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_IMPORTS = {
    # types
    "BatchQCReport": ".types",
    "BridgeStat": ".types",
    "BridgeUnit": ".types",
    "CompletenessStat": ".types",
    "ConfoundingStat": ".types",
    "CorrectionOutcome": ".types",
    "DesignInfo": ".types",
    "FeatureStat": ".types",
    "GroupStat": ".types",
    "MixingStat": ".types",
    "Recommendation": ".types",
    "SegmentationDrift": ".types",
    "SeverityRubric": ".types",
    "UnitOutlier": ".types",
    "UnitStat": ".types",
    # metrics
    "channels_with_differing_settings": ".metrics",
    "completeness": ".metrics",
    "feature_groups": ".metrics",
    "numeric_batch_covariates": ".metrics",
    "processing_suspects": ".metrics",
    "sample_per_batch": ".metrics",
    "segmentation_drift": ".metrics",
    "select_qc_features": ".metrics",
    "summarize_groups": ".metrics",
    "unit_profiles": ".metrics",
    "unit_stats": ".metrics",
    "univariate_stats": ".metrics",
    # mixing
    "batch_classifier_skill": ".mixing",
    "ilisi_scaled": ".mixing",
    "mixing_metrics": ".mixing",
    "pca_batch_variance": ".mixing",
    "silhouette_profiles": ".mixing",
    # design
    "bridge_residuals": ".design",
    "confounding": ".design",
    "controls_in_every_batch": ".design",
    "detect_design": ".design",
    "find_bridge_units": ".design",
    # severity
    "assess_groups": ".severity",
    "attribute_group": ".severity",
    "grade": ".severity",
    "grade_group": ".severity",
    "overall_verdict": ".severity",
}

if TYPE_CHECKING:
    from .design import bridge_residuals, confounding, controls_in_every_batch, detect_design, find_bridge_units
    from .metrics import (
        channels_with_differing_settings,
        completeness,
        feature_groups,
        numeric_batch_covariates,
        processing_suspects,
        sample_per_batch,
        segmentation_drift,
        select_qc_features,
        summarize_groups,
        unit_profiles,
        unit_stats,
        univariate_stats,
    )
    from .mixing import batch_classifier_skill, ilisi_scaled, mixing_metrics, pca_batch_variance, silhouette_profiles
    from .severity import assess_groups, attribute_group, grade, grade_group, overall_verdict
    from .types import (
        BatchQCReport,
        BridgeStat,
        BridgeUnit,
        CompletenessStat,
        ConfoundingStat,
        CorrectionOutcome,
        DesignInfo,
        FeatureStat,
        GroupStat,
        MixingStat,
        Recommendation,
        SegmentationDrift,
        SeverityRubric,
        UnitOutlier,
        UnitStat,
    )


def __getattr__(name: str) -> Any:
    module = _LAZY_IMPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


__all__ = sorted(_LAZY_IMPORTS)
