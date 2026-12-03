# Suspend (or resume) every Python process whose command line matches a pattern, so a short timing
# can have the GPU to itself; the paused job (deterministic training) gives the same result.
#   powershell -ExecutionPolicy Bypass -File scripts/queue/pause.ps1 -Pattern "models.train" -Action suspend|resume
param([string]$Pattern = "grounding.models.train", [string]$Action = "suspend")
Add-Type -Name Nt -Namespace Win -MemberDefinition @'
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr h);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr h);
'@
# -Pattern may list several literal patterns separated by commas.
$pats = $Pattern.Split(',') | ForEach-Object { [regex]::Escape($_.Trim()) }
$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $c = $_.CommandLine; ($pats | Where-Object { $c -match $_ }).Count -gt 0 }
foreach ($p in $procs) {
    $h = (Get-Process -Id $p.ProcessId).Handle
    if ($Action -eq "suspend") { [void][Win.Nt]::NtSuspendProcess($h) } else { [void][Win.Nt]::NtResumeProcess($h) }
    Write-Output "$Action $($p.ProcessId)"
}
