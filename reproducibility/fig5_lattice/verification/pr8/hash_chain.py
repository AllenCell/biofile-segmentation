"""Check the PR #8 Figure 5 chain from the run folders on D: to the archive in bfs-paper-figures.

    python hash_chain.py <figrepo> [<the tracking folder; default its VAST copy, CTC_Tracking_Data/BFS_tracking_figure>]

1. The archived BFS candidate (rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz, decompressed)
   equals the tracking_data.json of its run of record: the 2026-11-11 rerun on main 1f79d49aa (Table S3 T3_1,
   republish_v5/tables3/T3_1_rejoin_fix_main on VAST), which replaced exp/rerun_rejoin_lineage_fix_20261022_v2.
2. The archived HOCT JSON equals lattice_hoct/beadfilt/hoct/.../tracking_data.json (PR #841's arm).
3. The archived 2.37.2 rerun JSON (review_update_2026-10-21) equals exp/rerun_2.37.2_dualgpu's.
4. All 200 input masks in run_receipt.json hash to the receipt, both in the 2.37.2 source project
   and in the copy the tracking run read.
5. Those masks are NOT the published ruleE_bridgefix_merged masks (first 5 frames compared).
Read-only; about 1 min (200 x 3 MB masks, twice). Exit 1 if any of 1-4 fails.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    fig = Path(sys.argv[1])
    # D:\BFS_tracking_figure moved whole to the VAST archive on 2026-11-09: its archive copy is the default
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else repro_settings.vast("CTC_Tracking_Data/BFS_tracking_figure")
    data = fig / "data/lattice_tracking_2026-10-06"
    rec = json.loads((data / "rejoin_fix_full_2026-10-22/run_receipt.json").read_text())
    run = root / "exp/rerun_rejoin_lineage_fix_20261022_v2"
    src = root / "exp/rerun_2.37.2_dualgpu"
    seg = "segmented/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0"
    pairs = [
        (
            # the run of record since the 2026-11-11 restage (main 1f79d49aa, run_receipt.json's code_sha)
            "BFS candidate",
            data / "rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz",
            repro_settings.vast(
                "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/regen_run_outputs/BFS_repro_main_20261027/"
                "republish_v5/tables3/T3_1_rejoin_fix_main/tracked/stitched_with_metadata_S0/tracking_data.json"
            ),
        ),
        (
            "HOCT bead-filtered",
            data / "hoct_tracking_data.json.gz",
            root / "lattice_hoct/beadfilt/hoct/stitched_with_metadata_S0/tracking_data.json",
        ),
        (
            "BFS 2.37.2 rerun",
            data / "review_update_2026-10-21/rerun_tracking_data.json.gz",
            src / "tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked"
            "/stitched_with_metadata_S0/tracking_data.json",
        ),
    ]
    bad = 0
    for name, archived, on_disk in pairs:
        a, b = sha(gzip.decompress(archived.read_bytes())), sha(on_disk.read_bytes())
        bad += a != b
        print(f"{'OK  ' if a == b else 'DIFF'} {name}: archive {a}  run folder {b}")
    miss_src = miss_cp = 0
    for m in rec["input_masks"]:
        miss_src += sha((src / seg / m["name"]).read_bytes()) != m["sha256"]
        miss_cp += sha((run / seg / m["name"]).read_bytes()) != m["sha256"]
    bad += miss_src + miss_cp
    print(f"input masks: {len(rec['input_masks'])} in receipt; mismatches 2.37.2 project={miss_src} run copy={miss_cp}")
    pub = repro_settings.to_vast("/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/testing/ruleE_bridgefix_merged")
    if pub.is_dir():
        same = sum(sha((pub / m["name"]).read_bytes()) == m["sha256"] for m in rec["input_masks"][:5])
        print(f"first 5 input masks byte-equal to the published ruleE_bridgefix_merged masks: {same}/5")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
