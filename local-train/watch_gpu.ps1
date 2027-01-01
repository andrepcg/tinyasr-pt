# Logs graphics memory (whole card, MB), load, and shared (spilled) memory of all processes every 2 s until the file $Stop exists.
param([string]$Out, [string]$Stop)
"time used_mb util_pct shared_mb" | Out-File $Out -Encoding ascii
while (-not (Test-Path $Stop)) {
  $n = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) -replace ',',''
  $s = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum
  "$(Get-Date -Format HH:mm:ss) $n $([math]::Round($s.Sum/1MB))" | Out-File $Out -Append -Encoding ascii
  Start-Sleep 2
}
