"""Count where the 800 scored predictions and 100 references of Figure 4 live (stack_scores.csv paths).

Run from a workspace built by make_workspace.sh: verification/run.sh mask_locations.py
"""

import pandas as pd

s = pd.read_csv("src/data_figure4_ablation_2026-09-23_stack_scores.csv")


def where(path):
    p = path.replace("\\", "/")
    for key in ("BFS_CAAX_z_smoothing_20260919", "BFS_final_figures_20260921/diagnostics",
                "BFS_final_figures_20260921/jobs", "BFS_figure4_ablation_20260923/repairs",
                "BFS_figure4_ablation_20260923/diagnostics", "BFS_figure4_ablation_20260923/jobs"):
        if key in p:
            return key
    return "OTHER: " + p


s["pred_root"] = s.prediction_path.map(where)
s["ref_root"] = s.reference_path.map(where)
s["arm"] = s["input"].map(lambda x: "br/br_atten" if x in ("br", "br_atten") else "raw/restored")
print(s.groupby(["arm", "pred_root"]).size().to_string())
refs = s.drop_duplicates("stack")
print("references (one per scene):")
print(refs.groupby("ref_root").size().to_string())
for root in ("BFS_CAAX_z_smoothing_20260919", "BFS_final_figures_20260921/diagnostics"):
    print(root, "scenes:", sorted(refs[refs.ref_root == root]["stack"]))
print("F3-H-S10 rows:", s[s["stack"] == "F3-H-S10"][["model", "input", "pred_root"]].to_dict("records"))
