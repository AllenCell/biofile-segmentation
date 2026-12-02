"""compare_all.py <run dir>: per-sequence CLB of a run vs the frozen BFS run and HOCT; flags regressions."""
import glob, sys
import pandas as pd
B = "/mnt/f/BFS_tracking_figure"
def load(pat, method):
    fs = glob.glob(pat)
    if not fs: return pd.DataFrame(columns=["dataset", "sequence", "OP_CLB(0)"])
    d = pd.concat(pd.read_csv(f, dtype={"sequence": str}) for f in fs)
    return d[d.method == method].drop_duplicates(["dataset", "sequence"], keep="last")
run = load(f"{sys.argv[1]}/scores*.csv", "bfs")
frozen = load(f"{B}/final_frozen/bfs/scores*.csv", "bfs")
hoct = pd.concat([load(f"{B}/final/hoct/scores*.csv", "hoct"), load(f"{B}/dev2d/hoct/scores*.csv", "hoct"),
                  load(f"{B}/final_heldout/hoct_clean/scores*.csv", "hoct")]).drop_duplicates(["dataset", "sequence"], keep="last")
k, c = ["dataset", "sequence"], "OP_CLB(0)"
m = (run[k + [c]].rename(columns={c: "run"}).merge(frozen[k + [c]].rename(columns={c: "frozen"}), on=k, how="outer")
     .merge(hoct[k + [c]].rename(columns={c: "HOCT"}), on=k, how="left"))
m["vs_frozen"] = m["run"] - m["frozen"]; m["vs_HOCT"] = m["run"] - m["HOCT"]
m["flag"] = ["REGRESSION" if d < -0.002 else ("MISSING/INVALID" if pd.isna(r) else "") for d, r in zip(m["vs_frozen"].fillna(0), m["run"])]
print(m.round(4).sort_values(k).to_string(index=False))
ok = m.dropna(subset=["run", "HOCT"])
print(f"\nmean run {ok['run'].mean():.4f}  HOCT {ok['HOCT'].mean():.4f}  run>=HOCT {int((ok['vs_HOCT'] >= -1e-9).sum())}/{len(ok)}  "
      f"regressions {int((m['flag'] == 'REGRESSION').sum())}  missing {int(m['run'].isna().sum())}")
m.to_csv(f"{sys.argv[1]}/compare_all.csv", index=False)
