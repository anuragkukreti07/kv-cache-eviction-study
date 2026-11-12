<#
.SYNOPSIS
  One-command runner for the KV-cache eviction study on the Turing cluster (L40S, node13).

.DESCRIPTION
  Run from the repository folder in PowerShell:
      powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1

  What it does:
    1. Asks for your Turing username (default cs3.406-c). The first time, it creates an SSH key and installs it;
       you type your Turing password ONCE into ssh's own prompt. This script never sees, stores or sends it.
    2. Uploads the code (no results, caches or venv) to ~/kv_evict on Turing.
    3. Submits one SLURM job (sbatch). The job keeps running even if you close this window or lose Wi-Fi.
    4. Waits, showing progress, then downloads everything to .\turing_results\<date-time>\.
  Every job continues where the last one stopped. Run the script again until the summary says complete=True.

  Other modes:
      .\turing\turing_run.ps1 -Status      show the queue, the job log and how far each run is
      .\turing\turing_run.ps1 -Download    download results now (works while a job is running too)
      .\turing\turing_run.ps1 -Cancel      cancel your queued/running kv_evict job (results so far are kept)
      .\turing\turing_run.ps1 -NoWait      submit and return; download later with -Download
      .\turing\turing_run.ps1 -Time 03:00:00   ask for a shorter job (default 6 h, the cluster maximum)
      .\turing\turing_run.ps1 -NoReservation   submit without --reservation=cs3406 (if the reservation has expired)
#>
param(
    [string]$User = "",
    [string]$Server = "turing.iiit.ac.in",
    [string]$Time = "06:00:00",
    [string]$RemoteDir = "kv_evict",
    [string]$Partition = "u22",
    [string]$Reservation = "cs3406",
    [string]$Node = "node13",
    [string]$Account = "cs3406",
    [switch]$Status,
    [switch]$Download,
    [switch]$Cancel,
    [switch]$NoWait,
    [switch]$NoReservation
)
$ErrorActionPreference = "Continue"   # native tools report through exit codes
$OutputEncoding = New-Object System.Text.UTF8Encoding $false
$Root = Split-Path -Parent $PSScriptRoot
$Key = Join-Path $env:USERPROFILE ".ssh\turing_kv_ed25519"

function Say($msg) { Write-Host "`n==== $msg ====" -ForegroundColor Cyan }
function Fail($msg) { Write-Host "[FAIL] $msg" -ForegroundColor Red; exit 1 }

foreach ($tool in "ssh", "scp", "ssh-keygen", "tar") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Fail "'$tool' not found. Install 'OpenSSH Client' (Settings > Apps > Optional features) and use Windows 10 1803+ or 11."
    }
}
if (-not $User) {
    $User = Read-Host "Turing username [cs3.406-c]"
    if (-not $User) { $User = "cs3.406-c" }
}
$Target = "$User@$Server"
$SshOpts = @("-i", $Key, "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new",
             "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20")

function Remote([string]$cmd) {
    # Runs bash code on the login node via stdin (avoids Windows argument-quoting problems); returns output lines.
    $cmd | & ssh @SshOpts -o BatchMode=yes $Target "tr -d '\r' | bash -s"
}

# ---------- 1. SSH key (password typed once, into ssh itself) ----------
if (-not (Test-Path $Key)) {
    Say "Creating an SSH key for Turing (no passphrase) at $Key"
    New-Item -ItemType Directory -Force -Path (Split-Path $Key) | Out-Null
    Start-Process -FilePath "ssh-keygen" -ArgumentList "-t ed25519 -q -f `"$Key`" -N `"`" -C kv_evict_turing" -NoNewWindow -Wait
    if (-not (Test-Path $Key)) { Fail "ssh-keygen did not create the key" }
}
$null = & ssh @SshOpts -o BatchMode=yes $Target "echo ok" 2>&1
if ($LASTEXITCODE -ne 0) {
    Say "Installing the key on Turing: type your Turing password when ssh asks (only this once)"
    Get-Content "$Key.pub" | & ssh -o StrictHostKeyChecking=accept-new -o PubkeyAuthentication=no $Target `
        "umask 077; mkdir -p ~/.ssh && tr -d '\r' >> ~/.ssh/authorized_keys && echo key-installed"
    $null = & ssh @SshOpts -o BatchMode=yes $Target "echo ok" 2>&1
    if ($LASTEXITCODE -ne 0) { Fail "Key login still fails. Check the username/password, or that you can 'ssh $Target'." }
    Write-Host "[ok] key installed; no more passwords needed from this PC" -ForegroundColor Green
}
Write-Host "[ok] connected to $Target" -ForegroundColor Green

# ---------- helpers ----------
function Get-JobId {
    $id = Remote "squeue -h -u `$USER -n kv_evict -o %i | head -1"
    if ($id) { return ($id | Select-Object -First 1).Trim() } else { return "" }
}
function Show-Progress {
    Remote @"
cd ~/$RemoteDir 2>/dev/null || { echo 'nothing uploaded yet'; exit 0; }
squeue -u `$USER -n kv_evict -o '%.10i %.9T %.10M %.10L %R' 2>/dev/null
for f in results/*/completion.json; do [ -f "`$f" ] || continue
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); e=d.get('expected',{}); r=d.get('recorded',{}); print('%-24s complete=%s  %s  errors=%s' % (sys.argv[1].split('/')[1], d.get('complete'), '  '.join('%s %s/%s' % (k, r.get(k,0), v) for k,v in e.items()), d.get('unexpected_errors')))" "`$f"
done
[ -f results/profile/.done ] && echo 'profiling: done' || echo 'profiling: not yet'
[ -f results/server_qwen_l40s/.done ] && echo 'qwen baseline: done' || echo 'qwen baseline: not yet'
L=`$(ls -t logs/job_*.out 2>/dev/null | head -1); [ -n "`$L" ] && { echo "--- last lines of `$L ---"; tail -n 15 "`$L"; }
"@
}
function Get-Results {
    Say "Packing results on Turing"
    Remote "cd ~/$RemoteDir && rm -f ~/kv_results.tgz && mkdir -p results logs && tar -czf ~/kv_results.tgz --exclude='*.sqlite' results logs model_revision.lock && ls -lh ~/kv_results.tgz | awk '{print `$5}'"
    if ($LASTEXITCODE -ne 0) { Fail "could not pack results on Turing (home folder full? check 'quota -s' / 'df -h ~' there)" }
    $stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
    $dest = Join-Path $Root "turing_results\$stamp"
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Say "Downloading to $dest"
    & scp @SshOpts "${Target}:kv_results.tgz" (Join-Path $dest "kv_results.tgz")
    if ($LASTEXITCODE -ne 0) { Fail "download failed; run again with -Download" }
    & tar -xzf (Join-Path $dest "kv_results.tgz") -C $dest
    Remove-Item (Join-Path $dest "kv_results.tgz")
    Remote "rm -f ~/kv_results.tgz" | Out-Null
    Write-Host "[ok] results in $dest" -ForegroundColor Green
    $ov = Join-Path $dest "results\combined\overview.md"
    if (Test-Path $ov) { Write-Host "Start with: $ov" }
}

# ---------- modes ----------
if ($Status)   { Show-Progress; exit 0 }
if ($Download) { Get-Results; exit 0 }
if ($Cancel) {
    Remote "scancel -u `$USER -n kv_evict && echo cancelled"
    exit 0
}

# ---------- 2. upload (skipped while a job is queued/running, so code never changes under a job) ----------
$JobId = Get-JobId
if ($JobId) {
    Write-Host "A kv_evict job ($JobId) is already queued or running; not submitting another. Waiting for it." -ForegroundColor Yellow
} else {
    Say "Uploading code"
    $tgz = Join-Path $env:TEMP "kv_evict_code.tgz"
    $excludes = @(".git", ".venv", "venv", ".hf_cache", ".pip_cache", ".cache", "results", "experiment_results", "turing_results",
                  "logs", "__pycache__", ".pytest_cache", "tiny_llama", "*.zip", "*.tgz", "*.tar.gz", ".setup_done", ".prefetch_ok")
    $tarArgs = @("-czf", $tgz) + ($excludes | ForEach-Object { "--exclude=$_" }) + @("-C", $Root, ".")
    & tar @tarArgs
    if ($LASTEXITCODE -ne 0) { Fail "could not pack the code" }
    Write-Host ("code archive: {0:N1} MB" -f ((Get-Item $tgz).Length / 1MB))
    & scp @SshOpts $tgz "${Target}:kv_evict_code.tgz"
    if ($LASTEXITCODE -ne 0) { Fail "upload failed" }
    Remote "mkdir -p ~/$RemoteDir && tar -xzf ~/kv_evict_code.tgz -C ~/$RemoteDir && rm ~/kv_evict_code.tgz && cd ~/$RemoteDir && find . -name '*.sh' -not -path './.venv/*' -exec sed -i 's/\r`$//' {} + && chmod +x setup_server.sh turing/*.sh && mkdir -p logs && echo uploaded to ~/$RemoteDir"
    if ($LASTEXITCODE -ne 0) { Fail "could not unpack the code on Turing" }

    # ---------- 3. submit ----------
    $p = $Time.Split("-")
    $days = 0; $hms = $p[-1]
    if ($p.Count -eq 2) { $days = [int]$p[0] }
    $t = $hms.Split(":") | ForEach-Object { [int]$_ }
    switch ($t.Count) { 3 { $min = $t[0] * 60 + $t[1] } 2 { $min = $t[0] } default { $min = $t[0] } }
    $min += $days * 1440
    if ($min -lt 30) { Fail "Time $Time is too short; use at least 00:30:00 (first job also installs everything)" }
    $res = if ($NoReservation) { "" } else { "--reservation=$Reservation" }
    $sb = "cd ~/$RemoteDir && sbatch --parsable --job-name=kv_evict --time=$Time --partition=$Partition $res " +
          "--nodelist=$Node --gres=gpu:1 --mem-per-cpu=2G -c 15 --account=$Account " +
          "--export=ALL,JOB_MINUTES=$min turing/job_eviction.sh"
    Say "Submitting ($Time on $Node)"
    $out = Remote $sb
    if ($LASTEXITCODE -ne 0 -or -not $out) {
        Fail "sbatch refused the job: $out`nIf the time limit is too long, try e.g. -Time 04:00:00; if the reservation is gone, add -NoReservation."
    }
    $JobId = ($out | Select-Object -Last 1).Trim().Split(";")[0]
    Write-Host "[ok] job $JobId submitted. It runs on Turing even if you close this window." -ForegroundColor Green
}
if ($NoWait) { Write-Host "Check later with -Status; download with -Download."; exit 0 }

# ---------- 4. wait, then download ----------
Say "Waiting for job $JobId (Ctrl+C stops waiting only; the job keeps running)"
$lastLine = ""
while ($true) {
    $state = Remote "squeue -h -j $JobId -o '%T %M %L %R'"
    if ($LASTEXITCODE -ne 0) {     # network/ssh hiccup or slurm busy: do not mistake it for "job finished"
        Write-Host ("{0}  (could not reach Turing/SLURM; retrying in 60 s)" -f (Get-Date -Format "HH:mm")) -ForegroundColor DarkYellow
        Start-Sleep -Seconds 60; continue
    }
    if (-not $state) { break }
    $tail = Remote "tail -n 1 ~/$RemoteDir/logs/job_$JobId.out 2>/dev/null"
    $line = "{0}  {1}" -f (Get-Date -Format "HH:mm"), ($state | Select-Object -First 1)
    Write-Host $line
    if ($tail -and "$tail" -ne $lastLine) { Write-Host "    $tail" -ForegroundColor DarkGray; $lastLine = "$tail" }
    Start-Sleep -Seconds 60
}
Say "Job $JobId ended"
Remote "sacct -n -X -j $JobId -o State,ExitCode,Elapsed,MaxRSS 2>/dev/null | head -1 | sed 's/^/slurm state: /'; tail -n 25 ~/$RemoteDir/logs/job_$JobId.out 2>/dev/null | tr '\r' '\n' | tail -n 25; echo '--- disk ---'; quota -s 2>/dev/null | tail -n 3; df -h ~ | tail -1"
Get-Results
Write-Host "`nIf any run above says complete=False, run this script again to continue." -ForegroundColor Yellow
