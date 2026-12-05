# Running the eviction study on Turing (L40S) from Windows

## What runs

| Part | Models | Grid |
|---|---|---|
| Eviction | Llama-3.2-3B, Qwen2.5-3B | full_fp16 reference + 6 policies (recent, sink_window, h2o_style, random, knorm, snapkv_style) × 4 budgets (50/25/10/5%) = 25 methods |
| Needle | both | 1K, 2K, 4K, 8K, 16K, 30K × 5 depths × 10 samples |
| Perplexity | both | 4K, 16K, 32K × 4 segments (WikiText-2) |
| Speed/memory sweep | both | 4K, 16K, 30K × batch 1 and 8 × 3 trials |
| Full-cache baseline | Qwen (Llama's L40S baseline already exists) | one-pass prefill, 1K–30K |
| Profiling | both | Nsight Systems (kernel + NVTX prefill/decode summaries), Nsight Compute if allowed, torch.profiler kernel groups |

30K (not 32K) is the top prompt length because Qwen2.5's limit is 32,768 tokens including the answer.

## One-time preparation (2 minutes)

1. Windows 10 (1803 or newer) or 11. Check that `ssh -V` works in PowerShell. If not, install it from
   Settings → Apps → Optional features → **OpenSSH Client**.
2. Unzip the package, then open PowerShell **inside the unzipped folder** (the one that has `turing\`, `kvstudy\`, `scripts\`).

## Every run: one command

```powershell
powershell -ExecutionPolicy Bypass -File .\turing\turing_run.ps1
```

- It asks for your **username**; press Enter to use `cs3.406-c`.
- **First run only:** ssh asks for your **Turing password** once, to install a key. You type it into ssh itself.
  The script never stores the password. After that, this PC logs in without one.
- Then the script uploads the code, submits the job, prints progress every minute and, when the job ends,
  downloads everything to `.\turing_results\<date_time>\`.
- **Closing the window does not stop the job.** Run the script again later and it will pick up where you left off.

**Run it again until every line says `complete=True`.** Each job continues from the last one without repeating any finished case.
If a job is already queued or running, the script waits for that job and does not submit a second one.

## Other commands

| Command | What it does |
|---|---|
| `.\turing\turing_run.ps1 -Status` | Shows the queue, progress per run (needle 120/1500 …) and the last log lines |
| `.\turing\turing_run.ps1 -Download` | Downloads the results now; this works while a job is running |
| `.\turing\turing_run.ps1 -NoWait` | Submits the job and returns at once |
| `.\turing\turing_run.ps1 -Cancel` | Cancels the job; finished cases are kept |
| `.\turing\turing_run.ps1 -Time 03:00:00` | Requests a shorter job. The default is 6 h, the cluster's maximum |
| `.\turing\turing_run.ps1 -NoReservation` | Submits without `--reservation=cs3406`, for when the reservation has ended |

Jobs request 6 hours by default, which is the longest Turing allows.

**Where things are stored.** The shared home folder of `cs3.406-c` is nearly full, so the venv and the two models (~20 GB) are kept on node13's local disk, `/scratch/cs3.406-c_kv_evict`. `~/kv_evict/.venv` and `~/kv_evict/.hf_cache` are links to it. Results stay in `~/kv_evict/results`, which is small, so they can be downloaded. If `/scratch` is ever cleaned, the next job notices and repeats setup on its own.
If sbatch rejects the time, the script prints SLURM's message. Retry with a shorter `-Time`.

## Order of work (so short jobs still give results)

1. First job only, about 15–25 min: venv, PyTorch, packages, both models (~12.5 GB), and a GPU correctness check.
2. Round 1 for both models. Every policy × budget × context gets needle sample 0, perplexity segment 0 and sweep trial 0, with 16K and 30K first.
3. Profiling for both models (resumable per case).
4. Rounds 2–3 for both models.
5. The Qwen full-cache baseline.
6. All remaining samples, segments and trials.

After step 2 you have a first complete picture. Later steps add samples, which narrows the error bars.
The total is several GPU-hours per model. That is only an estimate, because the 30K H2O-style and SnapKV-style cases are the slowest.

## What you get (`turing_results\<date_time>\`)

- `results\combined\overview.md`: start here. Needle accuracy and the perplexity ratio vs full cache, for each policy × budget × context, per model.
- `results\combined\*.csv`:
  - all summaries, matched comparisons and needle-by-depth tables;
  - `needle_answer_types.csv`, which breaks down misses into wrong number, "not found" and other.
- `results\eviction_llama_l40s\`, `results\eviction_qwen_l40s\`:
  - raw `measurements.jsonl` (every case);
  - `manifest.json`;
  - `completion.json`;
  - `report\`, with report.md, CSVs and charts.
- `results\server_qwen_l40s\`: the Qwen full-cache baseline with its report.
- `results\profile\`:
  - `kernel_groups_summary.csv` (share of GPU time in attention / matmul / copies / elementwise);
  - per case `*.nsys-rep`, which opens in the Nsight Systems GUI;
  - `*_kern_sum.csv` and `*_nvtx_sum.csv` (prefill vs decode time);
  - torch.profiler tables;
  - `ncu_*` files, if Nsight Compute was permitted (if not, a `.failed` marker; this is normal on shared nodes);
  - `tools.txt`, which records which Nsight versions were found.
- `logs\job_<id>.out`: the full log of every job.

## If something goes wrong

| Symptom (in the job log or the script output) | Fix |
|---|---|
| `setup failed … no internet on the node` | The compute node can't download. Log in with `ssh cs3.406-c@turing.iiit.ac.in`, then run `cd ~/kv_evict && bash setup_server.sh` on the login node (it may refuse because there is no GPU; tell me and I'll give you a download-only command). |
| `Output contains incompatible configuration/code…` | Code or config changed between jobs. Keep the same package for the whole study. If you must change it, delete or rename that run's folder on Turing first. |
| `Disk quota exceeded` / log stops suddenly | The shared home is full. Run `df -h ~`. Results need under 1 GB. If home has less than 1.5 GB free, the large `.nsys-rep` files are left on node13's `/scratch` and a `.moved` note gives their path; their CSV summaries are still downloaded. |
| `nsys: not found` in `results\profile\tools.txt` | Nsight isn't installed on node13. torch.profiler results are still produced. Ask the TA for the Nsight path or module name. |
| Job stays `PENDING` for a long time | The GPU is busy (no guarantee of availability). Leave it queued, or `-Cancel` and try later. |

Security: never put the password in any file. If it has been shared in chat or elsewhere, change it with `passwd` on Turing.
