cd /mnt/c/dev/bfs-paper-figures
R=origin/feat/performance-scaling-supplements
D=data/figure3_reference_options_2026-09-23/matched_cpdino
for f in ap_per_stack.csv figure_3_cell_by_nuclei_expand_ap.csv figure_3_cell_by_nuclei_expand_cnr_depth_facets.csv figure_3_cell_by_nuclei_expand_depth_and_cnr.csv model_summary.csv reference_object_scores.csv.gz stack_scores.csv; do
 a=$(git show $R:$D/$f | sha256sum | cut -c1-64); b=$(sha256sum "/mnt/f/BFS_figure3_reference_options_20260923/tables/$f" 2>/dev/null | cut -c1-64); echo "$f branch=$a F=$b"; done
for f in data/figure3_matched_review/high_sections.npz data/figure3_matched_review/low_sections.npz data/figure3_matched_review/metadata.json figures/figure_3.pdf figures/figure_3.ai figures/figure_3_montage.pdf; do echo "$f $(git show $R:$f | sha256sum | cut -c1-64)"; done
git log -1 --format='%h %ad %s' --date=short $R -- figures/figure_3.pdf
git log -1 --format='%h %ad %s' --date=short $R -- data/figure3_reference_options_2026-09-23
ls /mnt/f/BFS_figure3_reference_options_20260923/
cat /mnt/f/BFS_figure3_reference_options_20260923/study_provenance.json
sha256sum /mnt/f/BFS_final_figures_20260921/study.json
git show $R:scripts/score_figure3_reference_options.py | sha256sum
git show $R:scripts/score_matched_benchmark.py | sha256sum
sha256sum /mnt/f/BFS_final_figures_20260921/score_matched_benchmark.py
git log --format='%h %ad' --date=short $R -- scripts/score_matched_benchmark.py | head -3
