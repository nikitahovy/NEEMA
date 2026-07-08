<#
.SYNOPSIS
  NEEMA demo job — burns CPU and allocates memory so a Job Object cap is visibly
  enforced when run through the agent on real Windows hardware.

.DESCRIPTION
  Run it via the dashboard's "Run task" with e.g. a 1 GB memory cap and a 50% CPU
  cap. Without the cap it would peg a core and climb past 1 GB; inside the Job
  Object the CPU hard-cap holds it near the limit and the memory cap kills it (or
  its allocation fails) when it tries to exceed the ceiling.

.PARAMETER Seconds
  How long to burn CPU (default 60).

.PARAMETER AllocateMB
  How much memory to try to allocate, in MB (default 1500 — above a 1 GB cap).

  Example (what the agent runs):
    powershell -ExecutionPolicy Bypass -File demo-burn.ps1 -Seconds 60 -AllocateMB 1500
#>
param(
    [int]$Seconds = 60,
    [int]$AllocateMB = 1500
)

Write-Host "[demo] starting: burn ${Seconds}s CPU, allocate ${AllocateMB} MB"

# --- Memory: allocate in 50 MB chunks and keep references so it isn't GC'd. ---
$chunks = New-Object System.Collections.ArrayList
$chunkBytes = 50MB
$allocatedMB = 0
try {
    while ($allocatedMB -lt $AllocateMB) {
        $buffer = New-Object byte[] $chunkBytes
        # Touch every page so the pages are actually committed (not lazy).
        for ($i = 0; $i -lt $buffer.Length; $i += 4096) { $buffer[$i] = 1 }
        [void]$chunks.Add($buffer)
        $allocatedMB += 50
        Write-Host "[demo] allocated ${allocatedMB} MB"
    }
} catch {
    Write-Host "[demo] allocation stopped at ~${allocatedMB} MB: $($_.Exception.Message)"
}

# --- CPU: spin tight loops until the deadline. ---
$deadline = (Get-Date).AddSeconds($Seconds)
$counter = [double]0
while ((Get-Date) -lt $deadline) {
    for ($i = 0; $i -lt 1000000; $i++) { $counter += [math]::Sqrt($i) }
}

Write-Host "[demo] done (counter=$counter, held ~${allocatedMB} MB)"
exit 0
