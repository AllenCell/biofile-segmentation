#!/usr/bin/env python
"""Classifier accuracy and false-negative rate against preprocessing stage and depth.

Extracts features from every preprocessing variant of one project USING A SINGLE
COMMON MASK SET, classifies each variant, and reports per-class recall and
false-negative rate stratified by depth. Holding the masks fixed is what makes
the comparison attributable: labels and objects are then identical across
variants and the only thing that differs is the voxel data the features are
measured from. With each variant's own segmentation you would be measuring
segmentation and classification confounded -- run that separately (--own-masks)
as an end-to-end arm, not as the primary.

One classifier per variant, each trained on that variant's own features from the
SAME ground-truth labels, so every input is represented by its own best model
and a difference cannot be dismissed as domain shift.

The split is computed ONCE and shared: the objects are identical across variants,
so the comparison is paired. That is what licenses McNemar's test, which uses
only the discordant pairs -- cases where one model is right and the other wrong.
An unpaired test would throw that structure away, costing power exactly where a
rare class needs it.

Splits are by STACK, never by object: cells in one acinus are spatially
correlated, so an object-level split leaks neighbours between train and test and
inflates every variant equally. ``--test-slab`` restricts the test set to one
depth band, which tests depth transfer directly.

Reported per condition, per depth slab and per class: support, recall with a
Wilson interval, false-negative rate, precision, balanced accuracy, macro F1,
overall accuracy, a full confusion matrix, and McNemar against the reference
condition. Recall and its complement lead, because mitotic phases are a small
minority and a model that never predicts one still scores above 95% overall.

Usage::

    python scripts/classifier_ablation.py \\
        --project-root /path/project --labels labels.csv \\
        --models "raw=raw.pkl,BR_only=br.pkl,BR_atten=atten.pkl,BR_atten_denoise=denoised.pkl" \\
        --out-dir /path/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: Cumulative preprocessing ladder, relative to the project root.
_CONDITION_DIR = {
    "raw": "preprocessed/Raw_Crop",
    "BR_only": "preprocessed/BROffsetCorrected_Crop",
    "BR_atten": "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop",
    "BR_atten_denoise": "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
_GT_DIR = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"


def parse_class_groups(spec: str) -> dict[str, str]:
    """``"mitotic=prophase,metaphase;dead=apoptotic"`` -> {member: group}.

    Individual mitotic phases are each well under 1% of objects, so per-phase
    recall in the deepest slab rests on single digits even in a 300-stack
    dataset. Pooling them into one class keeps the depth-stratified claim
    powered; the per-phase breakdown stays available wherever n supports it.
    """
    mapping: dict[str, str] = {}
    for group_spec in spec.split(";"):
        group, _, members = group_spec.partition("=")
        group = group.strip().lower()
        if not group or not members.strip():
            continue
        for member in members.split(","):
            if member.strip():
                mapping[member.strip().lower()] = group
    return mapping


def apply_class_groups(values, mapping: dict[str, str]):
    """Map labels onto their group, leaving ungrouped labels untouched."""
    return [mapping.get(str(v).lower(), str(v).lower()) for v in values]


def depth_slab(z_um: float, bands: list[float]) -> int | None:
    """Index of the depth band containing ``z_um``, or None if outside all bands."""
    for i in range(len(bands) - 1):
        if bands[i] <= z_um < bands[i + 1]:
            return i
    return None


def per_class_metrics(y_true, y_pred, classes):
    """Recall, false-negative rate, precision and support for each class.

    Recall (and its complement, the false-negative rate) is the headline rather
    than accuracy: mitotic phases are a small minority, so a classifier that
    never predicts one still scores above 95% overall while being useless. A
    class with no support returns None rather than a fabricated 0.0.
    """
    out = {}
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
        support = tp + fn
        out[cls] = {
            "support": support,
            "recall": (tp / support) if support else None,
            "fn_rate": (fn / support) if support else None,
            "precision": (tp / (tp + fp)) if (tp + fp) else None,
        }
    return out


def balanced_accuracy(y_true, y_pred, classes) -> float | None:
    """Mean per-class recall, so a dominant class cannot carry the score.

    Classes absent from ``y_true`` are skipped rather than counted as zero,
    which would penalise a variant for a class the test split never contained.
    """
    recalls = [m["recall"] for m in per_class_metrics(y_true, y_pred, classes).values() if m["recall"] is not None]
    return (sum(recalls) / len(recalls)) if recalls else None


def wilson_ci(successes: int, n: int, z: float = 1.96):
    """Wilson score interval for a proportion.

    Not the normal approximation: recall for a rare class is estimated from few
    objects and often sits near 0 or 1, where the normal interval runs outside
    [0, 1] and understates uncertainty.
    """
    if n == 0:
        return (None, None)
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * ((phat * (1 - phat) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test on the discordant pairs of two models.

    The models classify the SAME objects, so the comparison is paired and an
    unpaired test would ignore that -- discarding the pairing costs power and
    can call a real difference insignificant. Only the discordant counts carry
    information: b, where a is right and b wrong, against c, the reverse.
    Two-sided exact binomial, so it stays valid when discordant counts are small,
    which is the regime for a rare class.
    """
    from math import comb

    b = sum(1 for t, x, y in zip(y_true, pred_a, pred_b, strict=True) if x == t and y != t)
    c = sum(1 for t, x, y in zip(y_true, pred_a, pred_b, strict=True) if x != t and y == t)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return {"b": b, "c": c, "p_value": min(1.0, 2 * tail)}


def macro_f1(y_true, y_pred, classes):
    """Unweighted mean F1 over classes PRESENT in the truth.

    A class the model never predicts has undefined precision, and skipping it
    would hand a free pass to exactly the failure this metric exists to catch --
    a classifier that ignores the rare class. Undefined precision counts as 0
    when the class has support, so its F1 is 0. Classes absent from the truth are
    skipped, since the test split simply never contained them.
    """
    f1s = []
    for m in per_class_metrics(y_true, y_pred, classes).values():
        if not m["support"]:
            continue
        recall = m["recall"] or 0.0
        precision = m["precision"] or 0.0
        denom = recall + precision
        f1s.append((2 * recall * precision / denom) if denom else 0.0)
    return (sum(f1s) / len(f1s)) if f1s else None


def confusion(y_true, y_pred, classes):
    """Confusion counts as ``{(true, predicted): n}``, for the per-condition matrices."""
    import collections

    return dict(collections.Counter(zip(y_true, y_pred, strict=True)))


def split_by_stack(stacks, test_fraction: float, seed: int = 0):
    """Deterministic train/test split at STACK level.

    Cells within an acinus are spatially correlated and share illumination
    history, so splitting objects would put neighbours on both sides and inflate
    every variant's score equally -- hiding the difference being measured.
    """
    import random

    ordered = sorted(set(stacks))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_test = max(1, int(round(len(ordered) * test_fraction)))
    test = set(ordered[:n_test])
    return [s for s in ordered if s not in test], sorted(test)


def assert_matched_feature_sets(loaded: dict) -> list[str]:
    """Every classifier must have been fitted on the SAME features.

    The feature set is the one parameter held fixed across the ablation. If one
    model carries more features, or different ones, its score reflects that
    difference as much as the input it was trained on, and the comparison stops
    being about preprocessing. Which features the forest RELIES on is free to
    vary -- that is a result, and the importances are reported alongside.

    Compared as an ordered list, not a count: two models can agree on the number
    and still have been fitted on different measurements.
    """
    sets = {cond: list(getattr(bc.trainer, "feature_names", []) or []) for cond, bc in loaded.items()}
    empty = [c for c, f in sets.items() if not f]
    if empty:
        raise SystemExit(
            f"classifier(s) {empty} carry no feature_names, so the feature sets cannot be verified as "
            f"matched. Re-save them from a trainer that records feature names."
        )
    reference_cond, reference = next(iter(sets.items()))
    for cond, feats in sets.items():
        if feats == reference:
            continue
        missing = sorted(set(reference) - set(feats))
        extra = sorted(set(feats) - set(reference))
        raise SystemExit(
            f"feature sets differ: {cond!r} has {len(feats)} features against {len(reference)} in "
            f"{reference_cond!r}. Missing here: {missing[:8]}{'...' if len(missing) > 8 else ''}. "
            f"Only here: {extra[:8]}{'...' if len(extra) > 8 else ''}. Every model must be fitted on the "
            f"same measurements or the comparison confounds feature set with input quality."
        )
    return reference


def features_for_condition(project: Path, cond: str, masks_dir: Path, out_root: Path, args) -> Path:
    """Run feature extraction for one variant against the shared masks.

    Cached on disk: extraction is the expensive step and the ablation is
    expected to be re-run as the classifier changes.
    """
    from bfs2.api import run_features
    from bfs2.types.requests import FeatureRequest

    dest = out_root / f"features_{cond}"
    csv_path = dest / "features.csv"
    if csv_path.exists() and not args.force:
        print(f"  {cond}: reusing {csv_path}", flush=True)
        return csv_path
    dest.mkdir(parents=True, exist_ok=True)
    request = FeatureRequest(
        output_dir=dest,
        masks_dir=masks_dir,
        raw_dir=project / _CONDITION_DIR[cond],
        compartments=[args.compartment],
        channels=[args.channel_name] if args.channel_name else [],
    )
    print(f"  {cond}: extracting features -> {dest}", flush=True)
    run_features(request)
    return csv_path


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--labels", required=True, help="CSV of ground-truth class per object")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--models",
        required=True,
        help='"label=PATH.pkl,..." -- one classifier per preprocessing variant, each trained on that '
        "variant's own features from the SAME ground-truth labels. Every input then gets its own best "
        "model, so a difference is attributable to the representation and not to domain shift",
    )
    ap.add_argument(
        "--reference",
        default="BR_atten_denoise",
        help="condition the others are compared against in the paired tests",
    )
    ap.add_argument("--masks-dir", default="", help="common mask set; default = the project's GT segmentation")
    ap.add_argument("--conditions", default="", help='"label=SUBDIR,..."; default = the four-stage ladder')
    ap.add_argument("--compartment", default="nuclei")
    ap.add_argument("--channel-name", default="")
    ap.add_argument("--depth-bands", default="0,40,80,120,160")
    ap.add_argument(
        "--class-groups",
        default="",
        help='pool rare classes, e.g. "mitotic=prophase,prometaphase,metaphase,anaphase,telophase". '
        "Each phase is well under 1% of objects, so per-phase recall in the deepest slab rests on "
        "single digits even at 300 stacks; pooling keeps the depth-stratified claim powered",
    )
    ap.add_argument("--label-col", default="predicted_class")
    ap.add_argument("--id-col", default="object_id")
    ap.add_argument("--scene-col", default="scene_id")
    ap.add_argument("--z-col", default="", help="depth column in features.csv; default = auto-detect a centroid-z")
    ap.add_argument("--test-fraction", type=float, default=0.3)
    ap.add_argument("--test-slab", type=int, default=-1, help="test only on this slab index (-1 = all)")
    ap.add_argument(
        "--min-support", type=int, default=20, help="classes below this in the test split are reported, not plotted"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="re-extract features even if cached")
    args = ap.parse_args(argv)

    bands = [float(b) for b in args.depth_bands.split(",") if b.strip()]
    if len(bands) < 2 or any(b <= a for a, b in zip(bands, bands[1:], strict=False)):
        ap.error(f"--depth-bands needs two or more increasing edges, got {bands}")

    if args.conditions.strip():
        _CONDITION_DIR.clear()
        for entry in args.conditions.split(","):
            label, _, sub = entry.partition("=")
            if not label.strip() or not sub.strip():
                ap.error(f"--conditions entry {entry!r} must be label=SUBDIR")
            _CONDITION_DIR[label.strip()] = sub.strip()

    project = Path(args.project_root)
    if not project.is_dir():
        ap.error(f"--project-root {project} is not a directory")
    masks_dir = Path(args.masks_dir) if args.masks_dir else project / _GT_DIR
    if not masks_dir.is_dir():
        ap.error(f"common mask set {masks_dir} not found; pass --masks-dir")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    labels = pd.read_csv(args.labels)
    for col in (args.label_col, args.id_col, args.scene_col):
        if col not in labels.columns:
            ap.error(f"--labels {args.labels} lacks column {col!r}; columns are {list(labels.columns)}")
    labels[args.label_col] = labels[args.label_col].astype(str).str.lower()
    groups = parse_class_groups(args.class_groups)
    if groups:
        before = sorted(labels[args.label_col].unique())
        labels[args.label_col] = apply_class_groups(labels[args.label_col], groups)
        print(f"class grouping: {before} -> {sorted(labels[args.label_col].unique())}", flush=True)
    classes = sorted(labels[args.label_col].unique())
    counts = labels[args.label_col].value_counts()
    print(f"labels: {len(labels)} objects across {len(classes)} classes", flush=True)
    for cls in classes:
        n = int(counts.get(cls, 0))
        print(f"    {cls:>16}: {n:>7}  ({100 * n / len(labels):.2f}%)", flush=True)

    models = {}
    for entry in args.models.split(","):
        label, _, path = entry.partition("=")
        if not label.strip() or not path.strip():
            ap.error(f"--models entry {entry!r} must be label=PATH.pkl")
        if not Path(path.strip()).exists():
            ap.error(f"--models {label.strip()}: {path.strip()} not found")
        models[label.strip()] = path.strip()
    missing = [c for c in _CONDITION_DIR if c not in models]
    if missing:
        ap.error(f"--models is missing a classifier for {missing}; every condition needs its own")

    # ONE split for every condition. The objects are identical across variants
    # (shared masks), so the comparison is paired and the same held-out stacks
    # must be used everywhere -- otherwise a difference could be a difference in
    # test sets, and the paired tests below would be invalid.
    all_stacks = sorted(labels[args.scene_col].astype(str).unique())
    train_stacks, test_stacks = split_by_stack(all_stacks, args.test_fraction, args.seed)
    print(f"split: {len(train_stacks)} train / {len(test_stacks)} test stacks (shared across conditions)", flush=True)

    from bfs2.classification.batch_classifier import BatchClassifier

    loaded = {cond: BatchClassifier.from_model_file(path) for cond, path in models.items()}
    feature_set = assert_matched_feature_sets(loaded)
    print(f"feature set verified identical across {len(loaded)} classifiers: {len(feature_set)} features", flush=True)

    importance_rows = []
    for cond, bc in loaded.items():
        imps = getattr(bc.trainer, "feature_importances", None)
        if imps is None:
            continue
        importance_rows += [
            {"condition": cond, "feature": name, "importance": float(v)}
            for name, v in zip(feature_set, list(imps), strict=False)
        ]

    results, per_object = [], {}
    for cond in _CONDITION_DIR:
        csv_path = features_for_condition(project, cond, masks_dir, out_root, args)
        feats = pd.read_csv(csv_path)
        z_col = args.z_col or next(
            (c for c in feats.columns if "centroid" in c.lower() and c.lower().endswith(("z", "z_um"))), ""
        )
        if not z_col:
            ap.error(f"no depth column found in {csv_path}; pass --z-col (columns: {list(feats.columns)[:20]})")

        merged = feats.merge(labels, on=[args.scene_col, args.id_col], how="inner", suffixes=("", "_label"))
        if merged.empty:
            print(f"  {cond}: no objects joined to labels; check --id-col/--scene-col", flush=True)
            continue
        merged["_slab"] = [depth_slab(float(z), bands) for z in merged[z_col]]
        merged = merged[merged["_slab"].notna()].copy()
        test = merged[merged[args.scene_col].astype(str).isin(test_stacks)].copy()
        if args.test_slab >= 0:
            test = test[test["_slab"] == args.test_slab]
        if test.empty:
            print(f"  {cond}: empty test split; skipping", flush=True)
            continue

        missing_feats = [f for f in feature_set if f not in test.columns]
        if missing_feats:
            ap.error(
                f"{cond}: features.csv lacks {len(missing_feats)} of the classifier's features "
                f"(e.g. {missing_feats[:5]}); extraction settings must match how the model was trained"
            )
        bc = loaded[cond]
        pred_df = bc.predict(test, id_col=args.id_col, scene_id_col=args.scene_col)
        test["_pred"] = pred_df["predicted_class"].astype(str).str.lower().to_numpy()
        test["_key"] = test[args.scene_col].astype(str) + "|" + test[args.id_col].astype(str)
        per_object[cond] = test.set_index("_key")[["_pred", args.label_col, "_slab"]]
        print(f"  {cond}: {len(test)} test objects classified", flush=True)

    if not per_object:
        print("no predictions; nothing to report", flush=True)
        return 2

    # Restrict every condition to the objects ALL of them scored, so the paired
    # tests and the per-class deltas compare like with like.
    common = set.intersection(*(set(v.index) for v in per_object.values()))
    print(f"objects scored by every condition: {len(common)}", flush=True)
    for cond in per_object:
        per_object[cond] = per_object[cond].loc[sorted(common)]

    ref = args.reference if args.reference in per_object else next(iter(per_object))
    for cond, tbl in per_object.items():
        y_true = tbl[args.label_col].to_numpy()
        y_pred = tbl["_pred"].to_numpy()
        slabs = tbl["_slab"].to_numpy()
        for slab in [None, *sorted({int(x) for x in slabs})]:
            m = slice(None) if slab is None else (slabs == slab)
            yt, yp = y_true[m], y_pred[m]
            if len(yt) == 0:
                continue
            slab_name = "all" if slab is None else f"{bands[slab]:g}-{bands[slab + 1]:g}"
            ba = balanced_accuracy(yt, yp, classes)
            mf1 = macro_f1(yt, yp, classes)
            overall = sum(1 for t, pp in zip(yt, yp, strict=True) if t == pp) / len(yt)
            pcm = per_class_metrics(yt, yp, classes)
            # Paired test against the reference condition on the SAME objects.
            ref_pred = per_object[ref]["_pred"].to_numpy()[m]
            mc = mcnemar(yt, yp, ref_pred) if cond != ref else {"b": 0, "c": 0, "p_value": None}
            for cls, vals in pcm.items():
                lo, hi = wilson_ci(int(round((vals["recall"] or 0) * vals["support"])), vals["support"])
                results.append(
                    {
                        "condition": cond, "slab": slab_name, "class": cls,
                        "support": vals["support"], "recall": vals["recall"], "fn_rate": vals["fn_rate"],
                        "precision": vals["precision"], "recall_ci_lo": lo, "recall_ci_hi": hi,
                        "balanced_accuracy": ba, "macro_f1": mf1, "overall_accuracy": overall,
                        "n_test": len(yt), "reference": ref,
                        "mcnemar_b_cond_right": mc["b"], "mcnemar_c_ref_right": mc["c"],
                        "mcnemar_p": mc["p_value"],
                    }
                )
        cm = confusion(y_true, y_pred, classes)
        pd.DataFrame(
            [{"true": t, "predicted": pp, "n": n} for (t, pp), n in sorted(cm.items())]
        ).to_csv(out_root / f"confusion_{cond}.csv", index=False)


    df = pd.DataFrame(results)
    df.to_csv(out_root / "classifier_ablation.csv", index=False)
    if importance_rows:
        imp = pd.DataFrame(importance_rows)
        imp.to_csv(out_root / "feature_importance_by_condition.csv", index=False)
        _plot_importance(imp, out_root)
    _plot(df, out_root, args)
    print(f"wrote {out_root / 'classifier_ablation.csv'} and figures", flush=True)
    (out_root / "classifier_ablation_run.json").write_text(json.dumps(vars(args), indent=2, default=str))
    return 0


def _plot(df, out_root: Path, args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = list(dict.fromkeys(df["condition"]))
    colours = plt.get_cmap("viridis")([i / max(len(conds) - 1, 1) * 0.85 for i in range(len(conds))])

    # 1. false-negative rate against depth, one panel per class. The headline:
    #    a missed mitotic figure is the failure that matters.
    plot_classes = sorted({c for c in df["class"] if (df[df["class"] == c]["support"] >= args.min_support).any()})
    if plot_classes:
        ncol = min(4, len(plot_classes))
        nrow = (len(plot_classes) + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.2 * nrow), squeeze=False)
        for ax in axes.ravel()[len(plot_classes) :]:
            ax.axis("off")
        for i, cls in enumerate(plot_classes):
            ax = axes[i // ncol][i % ncol]
            for ci, cond in enumerate(conds):
                sub = df[(df["condition"] == cond) & (df["class"] == cls) & df["fn_rate"].notna()]
                sub = sub[sub["support"] >= args.min_support]
                if sub.empty:
                    continue
                ax.plot(sub["slab"], 100 * sub["fn_rate"], marker="o", color=colours[ci], label=cond)
            ax.set_title(cls, fontsize=10)
            ax.set_xlabel("depth slab (um)")
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.3)
            if i % ncol == 0:
                ax.set_ylabel("false-negative rate (%)")
        axes[0][ncol - 1].legend(fontsize=7)
        fig.suptitle(
            "Missed objects by class, preprocessing stage and depth\n"
            f"classes with fewer than {args.min_support} test objects in a slab are omitted"
        )
        fig.tight_layout()
        fig.savefig(out_root / "classifier_fn_rate_by_depth.png", dpi=150)
        plt.close(fig)

    # 2. balanced accuracy against depth: one number per (variant, slab), so a
    #    dominant interphase class cannot carry the comparison.
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for ci, cond in enumerate(conds):
        sub = df[df["condition"] == cond].drop_duplicates(subset=["slab"])
        sub = sub[sub["balanced_accuracy"].notna()]
        if sub.empty:
            continue
        ax.plot(sub["slab"], sub["balanced_accuracy"], marker="o", color=colours[ci], label=cond)
    ax.set_xlabel("depth slab (um)")
    ax.set_ylabel("balanced accuracy (mean per-class recall)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Classifier stability with depth, by preprocessing stage")
    fig.tight_layout()
    fig.savefig(out_root / "classifier_balanced_accuracy_by_depth.png", dpi=150)
    plt.close(fig)

    # 3. the power audit, plotted rather than buried: a recall computed on four
    #    objects should not be read as a result.
    fig, ax = plt.subplots(figsize=(7, 4.6))
    piv = df.pivot_table(index="slab", columns="class", values="support", aggfunc="max").fillna(0)
    piv.plot(kind="bar", ax=ax, width=0.85)
    ax.set_ylabel("test objects available")
    ax.set_xlabel("depth slab (um)")
    ax.axhline(args.min_support, color="0.4", ls="--", lw=1)
    ax.set_title(f"Test-set support per class and depth (dashed = --min-support {args.min_support})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_root / "classifier_support_by_depth.png", dpi=150)
    plt.close(fig)


def _plot_importance(imp, out_root: Path) -> None:
    """Which measurements each forest relies on, side by side.

    The feature SET is held fixed; what the forest does with it is not. A shift
    of importance toward intensity and texture on the denoised input, and away
    from them where those measurements are noise-dominated, is the mechanism
    showing up in the model rather than only in the score.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = (
        imp.groupby("feature")["importance"].max().sort_values(ascending=False).head(15).index.tolist()
    )
    sub = imp[imp["feature"].isin(top)]
    piv = sub.pivot_table(index="feature", columns="condition", values="importance").reindex(top)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 2.4))
    piv.plot(kind="barh", ax=ax, width=0.82)
    ax.invert_yaxis()
    ax.set_xlabel("random-forest feature importance")
    ax.set_ylabel("")
    ax.set_title("What each forest relies on (same feature set, one model per preprocessing stage)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(out_root / "feature_importance_by_condition.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
