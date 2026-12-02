# Size and presence of every raw ND2 in the preprocessing run's file list (read-only stat over \\allen).
param([string]$List = 'C:\dev\BFS2_repro_fig7\reproducibility\fig7_mitotic\paper_params\file_lists\file_list_20260808_213231.csv')
$rows = Import-Csv -LiteralPath $List
$present = 0; $bytes = [int64]0; $missing = @()
foreach ($r in $rows) {
  if (Test-Path -LiteralPath $r.path) { $present++; $bytes += (Get-Item -LiteralPath $r.path).Length } else { $missing += $r.path }
}
"rows $($rows.Count)  present $present  total_bytes $bytes  missing $($missing.Count)"
$missing | ForEach-Object { "missing: $_" }
$br = ($rows | Select-Object -ExpandProperty br_path -Unique)
"black reference: $br  present $(Test-Path -LiteralPath $br)  bytes $((Get-Item -LiteralPath $br).Length)"
