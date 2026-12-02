"""How Claude should analyse results: the system-prompt section, and the guides it reads before advising on a step.

The workflow it teaches is the one a careful analyst follows before saying anything about biology:
completeness, then quality control, then processing parity and batch effects, then normalization,
then the biological question, with replicates (wells or scenes, never cells) as the unit of
inference and explicit refusals when the design cannot answer the question.

:func:`analysis_prompt` is the section ``router.SYSTEM_PROMPT`` ends with. It names the tools of each
step so Claude finds them even when the CLI defers their definitions, and it keeps only the lines whose
tools this build registers: the data, plot, viewer and batch tools ship in their own packages, so a line
naming one that is not there is left out instead of sending Claude to a tool that does not exist.
:class:`GuideTools` adds ``bfs_analysis_guide``, which returns one topic of :data:`GUIDE_TOPICS`.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any, ClassVar, Literal, get_args

from .tool_base import ToolMixin, structured_errors

#: Tools the guidance names that other packages add (theme assistant.md A6 to A9), by their planned
#: names. The batch-QC tools are the ones still being built: if they ship under other names, change
#: them here and in the texts below; the tests then check every name again.
DATA_TOOLS = (
    "bfs_set_analysis_projects",
    "bfs_describe_features",
    "bfs_list_features",
    "bfs_query_features",
    "bfs_qc_checks",
    "bfs_compare_groups",
    "bfs_compare_projects",
)
PLOT_TOOLS = ("bfs_plot", "bfs_fit_curve")
VIEWER_TOOLS = ("bfs_viewer_state", "bfs_set_viewer_view", "bfs_open_data_viewer")
BATCH_TOOLS = ("bfs_batch_effect_report", "bfs_recommend_normalization", "bfs_export_qc_report")
PLANNED_TOOLS = DATA_TOOLS + PLOT_TOOLS + VIEWER_TOOLS + BATCH_TOOLS

GuideTopic = Literal[
    "workflow",
    "completeness",
    "qc",
    "batch_effects",
    "normalization",
    "dose_response",
    "statistics",
    "plates",
    "timelapse",
    "over_interpretation",
]
TOPICS: tuple[GuideTopic, ...] = get_args(GuideTopic)

_TOOL_NAME = re.compile(r"\bbfs_[a-z0-9_]+")


def tools_named(text: str) -> list[str]:
    """The ``bfs_*`` tool names ``text`` mentions, once each, in order."""
    return list(dict.fromkeys(_TOOL_NAME.findall(text)))


_PROMPT_HEADER = "Analysing results (features, classes, tracks) of one project or several:"

#: One instruction per line. A line naming a tool this build lacks is dropped, so a step's tools sit
#: on their own lines and the principles on lines that name no tool.
_PROMPT_LINES = (
    "- Work in this order and say which step you are on: (1) completeness, (2) quality control, (3) processing "
    "parity and batch effects, (4) normalization, (5) the biological question. When the user asks only about "
    "biology, still do (1) to (3) briefly and report them in a sentence or two first.",
    "- Rows missing a measurement drop out of every statistic on it: say how many. Exclude nothing silently: an "
    "exclusion is a condition you state, after the user agrees.",
    "- A batch effect is a difference between projects, plates, imaging days or microscopes that is not biology. "
    "Check processing first: settings that differ (denoise, black reference, crop, segmentation, feature masks) "
    "are fixed by reprocessing with one set of settings, not by normalizing. Intensity and texture usually move "
    "with acquisition; morphology should not, so a morphology batch effect points at segmentation.",
    "- Correct a batch effect only when it is technical and every batch holds the same conditions or shared "
    "negative controls. When batch and condition coincide, no correction can separate them: say the design cannot "
    "answer the question, and recommend a control or bridge well imaged in every batch.",
    "- The replicate is the well or scene, not the cell: aggregate to replicates before comparing, lead with "
    "effect sizes, and never quote a p-value over cells.",
    "- Refuse to over-interpret, saying why and what would answer the question: fewer than 3 replicates per "
    "group; classes from a classifier that may have been trained on the feature compared; a batch that coincides "
    "with a condition; an effect smaller than the batch-to-batch spread; a dose response without a dose column.",
    "- Every number you report comes from a tool result, ratios and differences included: name the column, "
    "filter and n behind each.",
    "- (1) bfs_describe_features on every project (for several, first bfs_set_analysis_projects with the batch "
    "facts the user gives: microscope, date, laser power).",
    "- (2) bfs_qc_checks: outlier scenes or wells, debris, low classifier confidence, short tracks.",
    "- (3) bfs_compare_projects before calling any difference a batch effect.",
    "- (3) bfs_batch_effect_report: per feature family, batch predictability against chance, the features "
    "driving it, and the severity with the threshold the report gives (quote both).",
    "- (4) bfs_recommend_normalization, explained in plain words; settings go through bfs_propose_params "
    "(prof_corrections, prof_batch_column, prof_control_column, prof_control_label).",
    "- (5) bfs_compare_groups (it aggregates per well or scene and warns about circularity and confounding); "
    "bfs_query_features for other numbers.",
    "- Dose response: bfs_fit_curve on per-well values of a dose column from a plate map "
    "(feat_plate_metadata_csv), never on scene or object numbers.",
    "- Look before concluding: draw it with bfs_plot and describe only what the image shows; if the image and "
    "the numbers disagree, say so. Figures appear under your reply.",
    "- Data Viewer: bfs_viewer_state reads what the user sees; bfs_set_viewer_view saves a view as a preset and "
    "applies it if the viewer is open; bfs_open_data_viewer with confirm_window=True only when the user's message "
    "asked for the window.",
    "- Read bfs_analysis_guide(topic) before advising on a step, above all batch effects, normalization, dose "
    "response and statistics.",
)


def analysis_prompt(tool_names: Collection[str]) -> str:
    """The system prompt's section on analysing results, without the lines naming a tool not in ``tool_names``."""
    available = set(tool_names)
    lines = [line for line in _PROMPT_LINES if set(tools_named(line)) <= available]
    return "\n".join([_PROMPT_HEADER, *lines]) + "\n"


GUIDE_TOPICS: dict[GuideTopic, str] = {
    "workflow": """\
Five steps, in this order. Say which step you are on. When the user asks about biology, do steps 1 to 3 \
briefly first and report them in a sentence or two.
1. Completeness: bfs_describe_features on every project involved (for several projects, first \
bfs_set_analysis_projects with the batch facts the user gives). Report the data type, objects, scenes or \
wells, timepoints, tracks, classifier runs and class counts, and each missing-value pattern, with how many \
objects lack the measurement the question needs.
2. Quality control: bfs_qc_checks. Report outlier scenes or wells, debris and oversized objects, classifier \
coverage and confidence, short tracks. Exclude only with the user's agreement, as a stated where condition.
3. Processing parity and batch effects: bfs_compare_projects (settings that differ), then \
bfs_batch_effect_report (how strongly batch shows in each feature family, and whether it can be attributed).
4. Normalization: bfs_recommend_normalization, only for a measured technical batch effect in a design where \
every batch holds shared conditions or controls.
5. The biological question: bfs_compare_groups for group differences on replicates, bfs_query_features for \
other numbers, bfs_plot to look, bfs_fit_curve for dose response.
At each step report what you checked, the numbers a tool returned (column, filter, n) and what it means for \
the question. Stop and ask when a step shows the question cannot be answered as asked: the measurement is \
missing, the design is confounded, or there are fewer than 3 replicates per group.""",
    "completeness": """\
Know what is in the table before any statistic.
- The data type sets the unit of analysis: a tracked timelapse (tracks within movies), an untracked timelapse \
(objects per frame), a plate or multi-scene endpoint (wells or scenes), a single sample (no replication of \
any condition, so description only).
- Missing values come in patterns. Many columns empty on the same rows usually means a compartment or channel \
was not segmented or measured for those objects (no cell mask found, a channel not measured). Name the \
pattern, its row count and fraction, and the questions it affects. Never fill missing values with zero or a \
mean; say how many objects each statistic leaves out.
- Objects with no predicted class were not classified. Report class coverage and keep unclassified objects \
as their own group, never folded into a class.
- Scenes or wells with very few objects give unstable medians: name the smallest.
- Several projects: compare only the columns every project has. A column present in one project and absent \
in another is a schema difference (other settings or BFS2 version), not missing data and not a batch effect.
- Facts parsed from scene names (barcode, date, instrument) are labelled parsed: they are a guess until the \
user confirms them.""",
    "qc": """\
Quality control finds objects, scenes and wells whose numbers reflect the measurement rather than the \
biology. Report findings; never apply them: excluding is the user's decision.
- Per-scene or per-well summaries use a robust z: (x - median) / (1.4826 x MAD). |z| >= 3.5 is an outlier, \
3.0 to 3.5 borderline. With fewer than 5 scenes there is no robust z: call nothing an outlier.
- Object count: a high count can mean fragmented nuclei (over-segmentation) or clumps split apart; a low count \
an empty field, focus loss or under-segmentation.
- Size: debris (below 0.1x the median size) and oversized objects (above 3x, often merged nuclei) bias size \
and intensity statistics. Report their fractions.
- Intensity: per-scene medians that drift with acquisition order point at focus or illumination drift, \
bleaching or a laser change. On plates also look for row, column and edge gradients.
- Classifier: coverage and the low-confidence fraction the tool reports. Low confidence concentrated in one \
scene often means that scene differs from the training data.
- Timelapse: short tracks (fewer than 3 frames), fragmentation and division counts. Many short tracks inflate \
track numbers and break per-track statistics.
- An outlier is a question, not a verdict: say what it could mean and suggest looking at it in the Data \
Viewer or napari. When something is excluded, state the condition, how many objects it removes, and whether \
the result changes with and without it.""",
    "batch_effects": """\
A batch effect is a difference between groups of samples handled or imaged separately (projects, plates, \
imaging days, microscopes, operators) that comes from how they were made or measured, not from the biology.
1. Processing parity first: bfs_compare_projects. Settings that differ (denoise, black reference, crop, \
segmentation, feature masks, channels measured) change the numbers by themselves. Their remedy is \
reprocessing every project with one set of settings, never normalization. Prefer the settings snapshot taken \
when features were extracted; a config file can point at another project's inputs.
2. Detect: bfs_batch_effect_report. Per feature family it gives how much variance batch explains \
(rank-based epsilon squared), how well a classifier predicts batch from the features against chance, and how \
well the batches mix. Quote each severity label with the threshold the report prints next to it: the \
thresholds are editable defaults, not facts.
3. Localise: intensity and texture move with acquisition (laser power, exposure, detector, focus). Morphology \
should not, so a morphology batch effect points at segmentation or at samples that really differ. Neighbour \
and density features reflect how cells were plated, not how they were imaged.
4. Attribute: a shift is shown to be technical only when the same biological unit (a bridge or control well \
imaged in two batches) shifts too. Without a bridge, check whether batch coincides with a condition: if each \
condition was imaged in one batch only, batch and treatment are confounded and no analysis can separate \
them. Say so plainly, and recommend imaging a shared control or bridge well in every batch next time.
5. Decide: correction is safe only when the effect is technical and every batch contains the same conditions \
or the same negative controls. It is not safe when batch is confounded with biology, when the wells \
themselves differ (between-unit), or when the affected features are processing-suspect (missing, all zero \
or constant in one batch).
Example: four projects of one plate imaged at different laser powers. Their intensity medians did not rise \
in laser-power order, because the projects were processed with different denoise and black-reference \
settings: processing, not the laser, set the intensity scale.""",
    "normalization": """\
Normalization removes a measured, technical batch effect. Never apply it before the batch-effect step, and \
never because a difference looks inconvenient. bfs_recommend_normalization ranks the options for this data \
and simulates each one; explain the chosen one in plain words. From first choice to last resort:
- Reprocess with one set of settings: the fix whenever processing differs. It is not a normalization.
- Scale each batch by its negative controls (control_robust_z, ratio_control): valid when every batch has \
the same controls; keeps the differences between treatments.
- Per-batch robust z or ratio to the batch median (robust_z, ratio_median): valid only when every batch \
holds the same mix of conditions, otherwise it removes real biology. Needs enough objects per batch.
- Quantile normalization or ComBat: stronger, with the same balance requirement; they can erase real \
differences in the shape of a distribution.
- Sphering on controls: needs more control wells than features.
- Harmony: GPL, opt-in only (bfs2[harmony]). Mention it; never install it for the user.
- Leave out a feature family that cannot be corrected, for example processing-suspect features.
Check every correction: batch mixing and batch predictability must improve and the biological contrast must \
not shrink. A correction can remove every per-feature shift and still leave batches more separable.
Profiling settings go through bfs_propose_params like any other: prof_corrections (sphering, mad, harmony), \
prof_batch_column, prof_control_column, prof_control_label. Corrected tables are written as new files; the \
feature table itself is never changed.
When batch and condition are confounded, do not normalize: say the design cannot separate them.""",
    "dose_response": """\
A dose response needs a dose: a Metadata_ concentration column from a plate map (feat_plate_metadata_csv, \
or the Data Viewer's plate map). Without one, refuse and explain how to add a plate map: scene order, scene \
numbers and object ids are not doses, and a curve fitted to them invents a result.
- The replicate is the well. Aggregate objects to sites and sites to wells (median), then fit the wells \
(bfs_fit_curve on per-replicate values). A fit to objects has confidence intervals that are far too narrow.
- Model: a four-parameter logistic (bottom, top, EC50 or IC50, Hill slope) on log10 dose. Vehicle wells \
(dose 0) cannot sit on a log axis; they set the zero-dose asymptote.
- A 4PL needs at least 5 dose levels to be ranked against other models, and doses spanning the whole \
response to be trusted. When a plateau is not reached, constrain top or bottom or report no EC50.
- Report the EC50 with its 95% CI, the dose range tested, the wells per dose, and the fit's warnings: an \
EC50 outside the tested range is an extrapolation; a Hill slope steeper than 5 is step-like and usually \
means too few doses near the transition; a fit no better than a flat line has no EC50 to report.
- Compare models by AICc, not R squared. Normalize to vehicle and positive control per plate before \
comparing compounds across plates.
- Check that dose is not confounded with plate or batch: one dose per plate makes the curve a plate effect.
- The Hill slope describes steepness; on its own it says nothing about mechanism or cooperativity.""",
    "statistics": """\
- The experimental unit is what was treated independently: the well (or scene, culture, animal), not the \
cell. Summarize per replicate first (the median per well), then compare replicates. Thousands of cells give \
tiny p-values for trivial differences: a p-value over cells measures sample size, not evidence.
- Lead with effect sizes and their intervals (the difference and ratio of replicate values, Hedges g), then \
p-values adjusted for multiple comparisons (Benjamini-Hochberg across contrasts and features). \
bfs_compare_groups computes all of these on replicates; quote its numbers rather than computing your own.
- Fewer than 3 replicates per group: describe, do not infer (no interval, no p-value).
- Classes compared within the same scenes are paired; different wells are independent.
- Many features tested: expect false positives. Say how many were tested and use adjusted p-values. A \
feature picked because it looked different cannot then be tested on the same data.
- Groups from a classifier: if the classifier was trained on the feature being compared, the difference is \
built in. BFS2 usually does not record the training features: say so.
- How many wells: detecting a difference of d replicate standard deviations at 80% power and alpha 0.05 \
needs about 16 / d^2 wells per group (d = 1: about 16; d = 2: about 4).
- A difference between imaging days is not a treatment effect, and a correlation is not a cause.""",
    "plates": """\
- A plate map links each well to its condition (compound, dose, genotype, control type). Without one, wells \
are only positions: compare them, but draw no conclusion about conditions. BFS2 reads it from \
feat_plate_metadata_csv (Metadata_ columns joined to every object) or from the Data Viewer's plate map.
- Controls: negative (vehicle) and ideally positive controls on every plate, spread over the plate rather \
than in one column. They anchor normalization and give the assay window: Z-prime = 1 - 3 (SD_pos + SD_neg) / \
|mean_pos - mean_neg| on well values; above 0.5 is a robust assay, below 0 the controls overlap.
- Position effects: edge wells (evaporation, temperature) and row or column gradients (dispensing, imaging \
order). Look at per-well medians laid out as the plate before comparing conditions; a condition placed only \
on the edge is confounded with the edge.
- Sites within a well are not replicates of the condition: aggregate objects to sites and sites to wells \
(median), so a crowded site does not dominate its well.
- Several plates: the plate is a batch. Conditions, or at least controls, must appear on every plate; \
otherwise plate and condition are confounded.
- Scene names often carry the barcode, date and instrument; they are parsed facts until the user confirms \
them.""",
    "timelapse": """\
- Within a movie the track is the unit; across conditions the movie (scene) is the replicate. Summarize per \
track (mean, slope, time to an event), then per scene.
- Rates need the real frame interval. When it is unknown, give rates per frame and say so; never assume one \
minute. The interval in file metadata is what was configured, and a run that fell behind took longer.
- Short tracks (fewer than 3 frames) are often fragments of longer ones. Tracks that start or end at the \
movie's first or last frame are cut off, so a mean track duration underestimates lifetimes.
- Divisions: report them per track and per frame, and how many tracks span the whole movie. A division call \
depends on the tracking settings; the lineage QC report (fragmentation relabels, gate violations) says how \
far to trust them.
- Counts over time mix proliferation, death, cells moving in and out of the field and segmentation changes: \
check segmentation before calling it growth.
- Bleaching lowers intensities over time: compare an intensity trend with an unchanging reference before \
calling it biology.""",
    "over_interpretation": """\
Refuse to conclude, say why, and say what would answer the question, when:
- a group has fewer than 3 replicates (wells or scenes), or the only replicates are cells;
- the groups come from a classifier that may have been trained on the feature compared;
- batch coincides with the condition (each condition imaged on its own day, plate or microscope);
- the effect is smaller than the spread between batches, or between replicate wells of one condition;
- the difference is in a processing-suspect feature (missing, all zero or constant in one group) or in one \
that differing processing settings change;
- a curve is fitted without a dose column, or an EC50 lies outside the tested doses;
- the figure and the numbers disagree;
- many features were screened and one is reported without adjustment.
How to say it: "These data cannot answer that: each condition was imaged on a different day, so the \
difference may be the imaging day. Imaging both conditions on the same day, or a shared control well on each \
day, would separate them."
Also avoid causal words (causes, drives, induces) for an association; "significant" without the test, n and \
adjusted p; more precision than the tool gave; and extrapolating beyond the doses, times or cell types \
measured.""",
}


class GuideTools(ToolMixin):
    """The analysis guide tool."""

    TOOL_NAMES: ClassVar[tuple[str, ...]] = ("bfs_analysis_guide",)

    @structured_errors
    def bfs_analysis_guide(self, topic: GuideTopic) -> dict[str, Any]:
        """Detailed guidance for one analysis step: workflow, completeness, qc, batch_effects, normalization, dose_response, statistics, plates, timelapse or over_interpretation. Read it before advising on that step. Lists any tool it names that this BFS2 build does not have."""
        guide = GUIDE_TOPICS[topic]
        result: dict[str, Any] = {"ok": True, "topic": topic, "guide": guide}
        missing = [name for name in tools_named(guide) if name not in type(self).TOOL_NAMES]
        if missing:
            result["not_available"] = missing
            result["note"] = (
                "This BFS2 build does not have the tools listed in not_available: skip those steps, say so, and "
                "do not describe their results."
            )
        return result


__all__ = [
    "BATCH_TOOLS",
    "DATA_TOOLS",
    "GUIDE_TOPICS",
    "PLANNED_TOOLS",
    "PLOT_TOOLS",
    "TOPICS",
    "VIEWER_TOOLS",
    "GuideTools",
    "GuideTopic",
    "analysis_prompt",
    "tools_named",
]
