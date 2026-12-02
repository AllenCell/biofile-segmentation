#!/bin/bash
# Where each GUI control and code fact that the "Run it yourself" sections cite is defined in a BFS checkout.
# Read-only (git grep). Prints the commit, then file:line for every item; "MISSING" if one is not found.
#   BFS=<BFS checkout> bash gui_labels.sh
set -u
cd "${BFS:?set BFS}" || exit 1
echo "BFS $(git rev-parse HEAD)"
miss=0
look() {  # look <fixed string> <path>
  hit=$(git grep -n -F -e "$1" -- "$2" | head -1 | cut -d: -f1,2)
  [ -n "$hit" ] || { hit=MISSING; miss=$((miss + 1)); }
  printf '%-58s %s\n' "$1" "$hit"
}
A=bfs2/ui/streamlit_app; P=$A/pages
look '"Change project"' $A/app.py
look '"Project Root"' $A/app.py
look '"Create Project Dir"' $A/app.py
look '"Import Parameters CSV"' $A/app.py
look '"Import CSV…"' $A/app.py
look '_SESSION_OWNED_PARAMS = frozenset({"project_root"' $A/state.py  # 1f79d49aa also lists "stages_completed"
look '"CSV File of Paths"' $P/load_data.py
look '"Input Mode"' $P/load_data.py
look '"Upload CSV with file paths"' $P/load_data.py
look '"Save & Mark Complete"' $P/load_data.py
look '"Skip if exists"' $P/preprocessing.py
look 'run_label="Save & Run Preprocessing"' $P/preprocessing.py
look '"Segmentation Input Source"' $P/segment.py
look '"Nuclei Input Source"' $P/segment.py
look '"Cell Input Source"' $P/segment.py
look '"Skip if Exists"' $P/segment.py
look 'run_label="Save & Run Segmentation"' $P/segment.py
look 'run_label="Save & Run Tracking"' $P/track.py
look '"Skip if exists"' $P/track.py
look 'PIPELINE_TABS = ("Data Selection", "Pipeline Steps", "Run Pipeline", "Progress")' $P/pipeline.py
look '("pipeline_run_preprocess", "Preprocessing"' $P/pipeline.py
look '("pipeline_run_segment", "Segmentation"' $P/pipeline.py
look '("pipeline_run_track", "Tracking"' $P/pipeline.py
look '"Force Rerun All"' $P/pipeline.py
look '"Save & Run Pipeline"' $P/pipeline.py
look 'migrate_params_csv(params_path)' bfs2/cli.py
look 'Honor the filelist `selected` column' bfs2/cli.py
look 'per_row_columns = [' bfs2/cli.py
look '    "br_path",' bfs2/cli.py
look '_source_to_folder = {' bfs2/cli.py
look '"Raw (no preprocessing)": "Raw",' bfs2/cli.py
look '"Black Ref Subtracted": "BROffsetCorrected",' bfs2/cli.py
look '"Black Ref + Attenuation Corrected": "BROffsetCorrected_AttenuationCorrected",' bfs2/cli.py
look '"Label-Free": "LabelFree",' bfs2/cli.py
look 'seg_output_dir = output_path / "segmented" / seg_folder_name' bfs2/cli.py
look 'tracking_request = params_to_tracking_request(' bfs2/cli.py
look 'params_to_tracking_request(params, masks_dir=project_root / masks_folder' $P/track.py
look 'def analyze(' bfs2/cli.py
echo "missing: $miss"
[ "$miss" = 0 ]
