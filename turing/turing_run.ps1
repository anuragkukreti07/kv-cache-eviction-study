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
      .\turing\turing_run.ps1 -Phase2           phase 2 study (tiered cache + kernel), 5 chained 6-hour jobs
      .\turing\turing_run.ps1 -Phase2 -Chain 6  ... or any number of chained jobs (each starts when the last ends)
      .\turing\turing_run.ps1 -Phase2b          phase 2b (question-aware tiers, hybrids, kernel v2), 5 chained jobs
      .\turing\turing_run.ps1 -Phase2c          phase 2c (query-agnostic compression), 3 chained jobs
      .\turing\turing_run.ps1 -Phase3           phase 3 (kernel inside the model; self-recall), 3 chained jobs
      .\turing\turing_run.ps1 -Phase4           phase 4 (feedback: INT3 kernel, register sweep, full-step CUDA graph, longer recall), 3 jobs
      .\turing\turing_run.ps1 -Phase4Energy     phase 4 add-on: energy per token (NVML), FP16 vs INT4/INT3, 1 job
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
    [switch]$NoReservation,
    [switch]$Phase2,
    [switch]$Phase2b,
    [switch]$Phase4,
    [switch]$Phase4Energy,
    [switch]$Phase2c,
    [switch]$Phase3,
    [int]$Chain = 0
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
function Get-Results([switch]$Soft) {
    Say "Packing results on Turing"
    Remote "cd ~/$RemoteDir && rm -f /tmp/kv_res_team20.tgz && mkdir -p results logs && { tar -czf /tmp/kv_res_team20.tgz --warning=no-file-changed --exclude='*.sqlite' --exclude='*.png' --exclude='*.nsys-rep' --exclude='*.ncu-rep' results logs model_revision.lock; [ `$? -le 1 ]; } && ls -lh /tmp/kv_res_team20.tgz | awk '{print `$5}'"
    if ($LASTEXITCODE -ne 0) {
        if ($Soft) { Write-Host "[warn] could not pack results now; will retry later" -ForegroundColor DarkYellow; return }
        Fail "could not pack results on Turing (home folder full? check 'quota -s' / 'df -h ~' there)"
    }
    $stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
    $dest = Join-Path $Root "turing_results\$stamp"
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    Say "Downloading to $dest"
    & scp @SshOpts "${Target}:/tmp/kv_res_team20.tgz" (Join-Path $dest "kv_results.tgz")
    if ($LASTEXITCODE -ne 0) {
        if ($Soft) { Write-Host "[warn] download failed; will retry later" -ForegroundColor DarkYellow; return }
        Fail "download failed; run again with -Download"
    }
    & tar -xzf (Join-Path $dest "kv_results.tgz") -C $dest
    Remove-Item (Join-Path $dest "kv_results.tgz")
    Remote "rm -f /tmp/kv_res_team20.tgz" | Out-Null
    Write-Host "[ok] results in $dest" -ForegroundColor Green
    $bundle = Join-Path $dest "results\p2_bundle.tgz"
    if (Test-Path $bundle) {
        & tar -xzf $bundle -C (Join-Path $dest "results")
        Write-Host "[ok] phase 2 raw results unpacked to $(Join-Path $dest 'results\p2')"
    }
    $bundle2b = Join-Path $dest "results\p2b_bundle.tgz"
    if (Test-Path $bundle2b) {
        & tar -xzf $bundle2b -C (Join-Path $dest "results")
        Write-Host "[ok] phase 2b raw results unpacked to $(Join-Path $dest 'results\p2b')"
    }
    $bundle2c = Join-Path $dest "results\p2c_bundle.tgz"
    if (Test-Path $bundle2c) {
        & tar -xzf $bundle2c -C (Join-Path $dest "results")
        Write-Host "[ok] phase 2c raw results unpacked to $(Join-Path $dest 'results\p2c')"
    }
    $bundle3 = Join-Path $dest "results\p3_bundle.tgz"
    if (Test-Path $bundle3) {
        & tar -xzf $bundle3 -C (Join-Path $dest "results")
        Write-Host "[ok] phase 3 raw results unpacked to $(Join-Path $dest 'results\p3')"
    }
    $bundle4 = Join-Path $dest "results\p4_bundle.tgz"
    if (Test-Path $bundle4) {
        & tar -xzf $bundle4 -C (Join-Path $dest "results")
        Write-Host "[ok] phase 4 raw results unpacked to $(Join-Path $dest 'results\p4')" -ForegroundColor Green
    }
    $bundle4e = Join-Path $dest "results\p4_energy_bundle.tgz"
    if (Test-Path $bundle4e) {
        & tar -xzf $bundle4e -C (Join-Path $dest "results")
        Write-Host "[ok] energy results unpacked to $(Join-Path $dest 'results\p4\energy')" -ForegroundColor Green
        $es = Join-Path $dest "results\p4\energy\energy_summary.md"
        if (Test-Path $es) { Write-Host "Energy summary: $es" -ForegroundColor Green }
    }
    $p2b = Join-Path $dest "results\phase2b_report\phase2_overview.md"
    if (Test-Path $p2b) { Write-Host "Phase 2b summary: $p2b" -ForegroundColor Green }
    $p2r = Join-Path $dest "results\phase2_report\phase2_overview.md"
    if (Test-Path $p2r) { Write-Host "Phase 2 summary: $p2r" -ForegroundColor Green }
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
    $script = if ($Phase4Energy) { "turing/job_phase4_energy.sh" } elseif ($Phase4) { "turing/job_phase4.sh" } elseif ($Phase3) { "turing/job_phase3.sh" } elseif ($Phase2c) { "turing/job_phase2c.sh" } elseif ($Phase2b) { "turing/job_phase2b.sh" } elseif ($Phase2) { "turing/job_phase2.sh" } else { "turing/job_eviction.sh" }
    $count = if ($Chain -gt 0) { $Chain } elseif ($Phase4Energy) { 1 } elseif ($Phase4) { 3 } elseif ($Phase3) { 3 } elseif ($Phase2c) { 3 } elseif ($Phase2b) { 5 } elseif ($Phase2) { 5 } else { 1 }
    Say "Submitting $count job(s) of $Time on $Node ($script)"
    $prev = ""
    for ($i = 1; $i -le $count; $i++) {
        $dep = if ($prev) { "--dependency=afterany:$prev" } else { "" }
        $sb = "cd ~/$RemoteDir && sbatch --parsable --job-name=kv_evict --time=$Time --partition=$Partition $res $dep " +
              "--nodelist=$Node --gres=gpu:1 --mem-per-cpu=2G -c 15 --account=$Account " +
              "--export=ALL,JOB_MINUTES=$min $script"
        $out = Remote $sb
        if ($LASTEXITCODE -ne 0 -or -not $out) {
            Fail "sbatch refused job ${i}: $out`nIf the time limit is too long, try e.g. -Time 04:00:00; if the reservation is gone, add -NoReservation."
        }
        $prev = ($out | Select-Object -Last 1).Trim().Split(";")[0]
        if ($i -eq 1) { $JobId = $prev }
        Write-Host "[ok] job $i of $count submitted: $prev" -ForegroundColor Green
    }
    Write-Host "Jobs run one after another on Turing even if you close this window." -ForegroundColor Green
}
if ($NoWait) { Write-Host "Check later with -Status; download with -Download."; exit 0 }

# ---------- 4. wait for every queued kv_evict job; download after each one finishes ----------
Say "Waiting for the job chain (Ctrl+C stops waiting only; the jobs keep running)"
$lastLine = ""; $running = ""; $lastJob = $JobId
while ($true) {
    $q = Remote "squeue -h -u `$USER -n kv_evict -o '%i %T %M %L %R'"
    if ($LASTEXITCODE -ne 0) {     # network/ssh hiccup or slurm busy: do not mistake it for "jobs finished"
        Write-Host ("{0}  (could not reach Turing/SLURM; retrying in 60 s)" -f (Get-Date -Format "HH:mm")) -ForegroundColor DarkYellow
        Start-Sleep -Seconds 60; continue
    }
    if (-not $q) { break }
    $lines = @($q)
    $run = ($lines | Where-Object { $_ -match "RUNNING" } | Select-Object -First 1)
    $now = if ($run) { ($run -split "\s+")[0] } else { "" }
    if ($running -and $now -ne $running) {
        Write-Host "Job $running finished; downloading what is ready so far" -ForegroundColor Cyan
        Get-Results -Soft
    }
    if ($now) { $running = $now; $lastJob = $now }
    Write-Host ("{0}  {1} job(s) left; {2}" -f (Get-Date -Format "HH:mm"), $lines.Count, ($lines | Select-Object -First 1))
    if ($running) {
        $tail = Remote "tail -n 1 ~/$RemoteDir/logs/job_$running.out 2>/dev/null"
        if ($tail -and "$tail" -ne $lastLine) { Write-Host "    $tail" -ForegroundColor DarkGray; $lastLine = "$tail" }
    }
    Start-Sleep -Seconds 60
}
Say "All jobs ended"
Remote "sacct -n -X -j $lastJob -o State,ExitCode,Elapsed,MaxRSS 2>/dev/null | head -1 | sed 's/^/slurm state: /'; tail -n 25 ~/$RemoteDir/logs/job_$lastJob.out 2>/dev/null | tr '\r' '\n' | tail -n 25; echo '--- disk ---'; df -h ~ | tail -1"
Get-Results
Write-Host "`nIf any run above says complete=False, run this script again to continue." -ForegroundColor Yellow
