"""Apply the diagnosed-empty-prediction registry to the figures repo (PR #8), together with the v5 Figure 4 data.

usage: python3 apply_fig4_empty_registry.py /home/derekt/bfs_wt/figures-review
"""

import sys
from pathlib import Path

repo = Path(sys.argv[1])
mod = repo / "src/bfs_figures/library/visualize/matched_ablation.py"
s = mod.read_text(encoding="utf-8")

anchor = "POWERS = {2: (1820, 224), 3: (1120, 140)}\n"
registry = (
    anchor
    + """# Empty predictions that were diagnosed and are scored as AP 0 (an empty mask matches no
# reference nucleus). Every empty prediction must be listed here, and a listed case that is
# present in the data must be empty.
DIAGNOSED_EMPTY_PREDICTIONS = {
    (2, "F2-L-S01", "cpsam", "raw"): (
        "Fine-tuned CPSAM finds no nuclei in this low-irradiance raw stack: PyTorch FP32 "
        "and the BFS #864 TensorRT engine both return 0 objects from the published network "
        "input. The 24 objects in the originally published mask came from an FP16 overflow "
        "in the TensorRT 10 engine."
    ),
}
"""
)
assert s.count(anchor) == 1
s = s.replace(anchor, registry)

old = """        assert summary.n_prediction_scored.gt(0).all(), "Empty masks require diagnosis"
"""
new = """        keys = {(int(r.figure), r.stack, r.model, r.input) for r in summary.itertuples()}
        empty = {
            (int(r.figure), r.stack, r.model, r.input)
            for r in summary[summary.n_prediction_scored.eq(0)].itertuples()
        }
        undiagnosed = empty - set(DIAGNOSED_EMPTY_PREDICTIONS)
        assert not undiagnosed, f"Empty masks require diagnosis: {sorted(undiagnosed)}"
        stale = (set(DIAGNOSED_EMPTY_PREDICTIONS) & keys) - empty
        assert not stale, f"Diagnosed empty predictions are no longer empty: {sorted(stale)}"
"""
assert s.count(old) == 1
s = s.replace(old, new)
mod.write_text(s, encoding="utf-8")

test = repo / "tests/test_figure4_ablation_scoring.py"
t = test.read_text(encoding="utf-8")
t += """

def test_coverage_accepts_only_diagnosed_empty_predictions():
    import itertools

    from bfs_figures.library.visualize import matched_ablation

    rows = [
        dict(figure=f, power=p, model=m, input=s, stack=f"F{f}-{p}-{i}", n_prediction_scored=1)
        for f, p, m, s, i in itertools.product(
            [2, 3],
            ["high", "low"],
            ["cpsam", "cpdino"],
            ["raw", "br", "br_atten", "restored"],
            range(25),
        )
    ]
    frame = pd.DataFrame(rows)
    figure, stack, model, stage = next(iter(matched_ablation.DIAGNOSED_EMPTY_PREDICTIONS))
    power = "low" if "-L-" in stack else "high"
    cohort = (frame["figure"] == figure) & (frame["power"] == power)
    frame.loc[cohort & frame["stack"].eq(f"F{figure}-{power}-0"), "stack"] = stack
    diagnosed = (
        cohort & frame["stack"].eq(stack) & frame["model"].eq(model) & frame["input"].eq(stage)
    )
    assert diagnosed.sum() == 1

    # A registered case that is not empty is stale.
    with pytest.raises(AssertionError, match="no longer empty"):
        matched_ablation.check_coverage(frame)
    # Empty and registered: accepted.
    frame.loc[diagnosed, "n_prediction_scored"] = 0
    assert matched_ablation.check_coverage(frame) is True
    # Any other empty prediction still needs a diagnosis.
    other = frame.copy()
    other.loc[other.index[~diagnosed][0], "n_prediction_scored"] = 0
    with pytest.raises(AssertionError, match="require diagnosis"):
        matched_ablation.check_coverage(other)
"""
test.write_text(t, encoding="utf-8")
print("applied to", mod, "and", test)
