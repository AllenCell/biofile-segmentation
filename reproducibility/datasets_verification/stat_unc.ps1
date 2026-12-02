param([string]$ListFile)
Get-Content -LiteralPath $ListFile | ForEach-Object {
  $p = $_.Trim()
  if ($p -eq '') { return }
  try {
    $i = Get-Item -LiteralPath $p -ErrorAction Stop
    if ($i.PSIsContainer) { "{0}`tdir`t`t{1}" -f $p, $i.LastWriteTimeUtc.ToString('o') }
    else { "{0}`tfile`t{1}`t{2}" -f $p, $i.Length, $i.LastWriteTimeUtc.ToString('o') }
  } catch { "{0}`tERROR`t`t{1}" -f $p, $_.Exception.Message }
}
