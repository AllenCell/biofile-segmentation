param([string]$ListFile)
# For each UNC path: the deepest existing folder on the way to it, and how many entries that folder lists.
Get-Content -LiteralPath $ListFile | ForEach-Object {
  $p = $_.Trim(); if ($p -eq '') { return }
  $parts = $p.TrimStart('\').Split('\')
  $cur = '\\' + $parts[0] + '\' + $parts[1]
  $last = $cur
  for ($k = 2; $k -lt $parts.Length; $k++) {
    $cand = $cur + '\' + $parts[$k]
    if (Test-Path -LiteralPath $cand) { $cur = $cand; $last = $cand } else { break }
  }
  $n = 0
  try { $n = @(Get-ChildItem -LiteralPath $last -Force -ErrorAction Stop).Count } catch { $n = -1 }
  "{0}`tdeepest_existing={1}`tentries={2}" -f $p, $last, $n
}
