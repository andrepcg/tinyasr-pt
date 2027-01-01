# bench.ps1 NAME BATCHES MAX_DURATION: train on the cloud's schedule, stop this run (only this run) after BATCHES, log memory and load.
param([string]$Name, [int]$Batches, [int]$Dur)
$d = $PSScriptRoot; $stop = "$d\tmp\stop-$Name"; $env:PYTHONUTF8 = '1'
Remove-Item $stop -ErrorAction SilentlyContinue
$w = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$d\watch_gpu.ps1`" -Out `"$d\logs\$Name-gpu.txt`" -Stop `"$stop`""
$log = "$d\logs\$Name.log"
$p = Start-Process cmd -PassThru -WindowStyle Hidden -ArgumentList "/c `"$d\train-local.bat $Name 9000 3000 $Dur > $log 2>&1`""
$t0 = Get-Date
while (-not $p.HasExited -and ((Get-Date) - $t0).TotalMinutes -lt 15) {
  Start-Sleep 2
  if (Select-String -Path $log -Pattern "batch $Batches, loss" -Quiet) { break }
}
Start-Sleep 3
if (-not $p.HasExited) { & taskkill /PID $p.Id /T /F | Out-Null }
New-Item -ItemType File $stop -Force | Out-Null
$w.WaitForExit(10000) | Out-Null
Select-String -Path $log -Pattern 'batch \d+, loss|validation: loss|Maximum memory|Error|Traceback|out of memory|Dropped' | ForEach-Object { $_.Line.Substring(0,[math]::Min(260,$_.Line.Length)) }
$rows = Get-Content "$d\logs\$Name-gpu.txt" | Select-Object -Skip 1 | ForEach-Object { ,($_ -split ' ') }
"card memory: first $($rows[0][1]) MB, peak $(($rows | ForEach-Object {[int]$_[1]} | Measure-Object -Maximum).Maximum) MB; shared: first $($rows[0][3]) MB, peak $(($rows | ForEach-Object {[int]$_[3]} | Measure-Object -Maximum).Maximum) MB"
$u = $rows | ForEach-Object {[int]$_[2]} | Where-Object { $_ -gt 0 }
"load while busy: average $([math]::Round(($u | Measure-Object -Average).Average)) %"
