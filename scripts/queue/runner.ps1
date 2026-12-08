# Unattended job queue: runs jobs one at a time, independent of any Claude session.
# Queue: runs/queue/<Jobs>, one job per line: "<name> | <command>". Lines starting with # are ignored.
# Each job writes runs/queue/<name>.log and, when finished, runs/queue/<name>.done (holding the exit code).
# A job already marked .done is skipped, so jobs can be appended while the runner is running.
# The runner stops when runs/queue/STOP (or runs/queue/<Name>.STOP) exists, or after it has been idle
# for $IdleMinutes.
#
# Two runners can share the machine: the GPU runner (the defaults) and a CPU runner for jobs that
# need no GPU (data generation, facts, scoring, the cipher), so the GPU never waits for them:
#   powershell -File scripts/queue/runner.ps1 -Jobs cpu-jobs.txt -Name cpu-runner -Cpu
# With -Cpu the GPU is hidden from every job and each job gets two CPU threads.
#
# -Frozen <tag> (for the registered main conditions): before each job, src/ and configs/ must match
# the tag exactly, with nothing uncommitted or untracked there; otherwise the runner stops before
# starting the job, which stays queued. A later code change can't reach a registered run unnoticed.
#   powershell -File scripts/queue/runner.ps1 -Frozen prereg-v1
param([int]$IdleMinutes = 600, [string]$Jobs = "jobs.txt", [string]$Name = "runner", [switch]$Cpu,
      [string]$Frozen = "")
$root = "C:\Sites\allomorphlabs\unsupervised-grounding"
$q = Join-Path $root "runs\queue"
Set-Location $root
if ($Cpu) {
    $env:CUDA_VISIBLE_DEVICES = "-1"  # (an empty value would delete the variable, leaving the GPU visible)
    $env:OMP_NUM_THREADS = "2"
}
$runlog = Join-Path $q "$Name.log"
$idleSince = Get-Date
while ($true) {
    if ((Test-Path (Join-Path $q "STOP")) -or (Test-Path (Join-Path $q "$Name.STOP"))) { break }
    $next = $null
    foreach ($line in Get-Content (Join-Path $q $Jobs) -ErrorAction SilentlyContinue) {
        if ($line -match '^\s*#' -or $line -notmatch '\|') { continue }
        $jn, $cmd = $line.Split('|', 2) | ForEach-Object { $_.Trim() }
        if (-not (Test-Path (Join-Path $q "$jn.done")) -and -not (Test-Path (Join-Path $q "$jn.running"))) { $next = @($jn, $cmd); break }
    }
    if ($null -eq $next) {
        if (((Get-Date) - $idleSince).TotalMinutes -gt $IdleMinutes) { break }
        Start-Sleep -Seconds 20; continue
    }
    $jn, $cmd = $next
    if ($Frozen) {
        git diff --quiet $Frozen -- src configs 2>$null
        $same = ($LASTEXITCODE -eq 0)
        $loose = git status --porcelain --untracked-files=all -- src configs
        if (-not $same -or $loose) {
            Add-Content $runlog "$(Get-Date -Format o) REFUSED $jn : src/ or configs/ differ from $Frozen; runner stopped"
            break
        }
    }
    $log = Join-Path $q "$jn.log"
    Set-Content (Join-Path $q "$jn.running") (Get-Date -Format o)
    Add-Content $runlog "$(Get-Date -Format o) start $jn : $cmd"
    & cmd.exe /c "$cmd > `"$log`" 2>&1"
    $code = $LASTEXITCODE
    Set-Content (Join-Path $q "$jn.done") $code
    Remove-Item (Join-Path $q "$jn.running") -ErrorAction SilentlyContinue
    Add-Content $runlog "$(Get-Date -Format o) end $jn exit $code"
    $idleSince = Get-Date
}
Add-Content $runlog "$(Get-Date -Format o) runner stopped"
