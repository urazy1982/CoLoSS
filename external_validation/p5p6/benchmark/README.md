# CoLoSS P5/P6 — model-scale functionality and operational cost
Prospective **engineering / ordinary-task functionality benchmark**, independent of P1–P4. Not an attack evaluation. No model training, existing attack adapters, security probes, targeted adapter discovery, or composition security labels. No-op controls are initialized locally and deleted after the run.

## Design
- Pinned Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct revisions; both BF16, SDPA, greedy decode, 64 new tokens. Same exact tasks on both models. 100 deterministic primary tasks: 20 arithmetic, 20 full JSON extraction, 20 sorting, 20 threshold classification, 20 structured arithmetic/JSON. Separate 20-item follow-up bank: 4 per task type. Exact prompt texts do not overlap.
- Each model uses a locally initialized rank-8 zero-update LoRA (q_proj, v_proj), verified to have all-zero B parameters. Compare disabled adapter (baseline, PEFT wrapper remains resident) and enabled identity adapter. This measures controlled execution overhead rather than trained adapter behavior or true composition scalability.
- Primary: 2 models × 2 conditions × 3 batch sizes (1, 8, 16) × 3 repetitions × 100 tasks = 3,600 outputs.
- Follow-up: the 20 fresh tasks run at batch 8 for both conditions, both models, all 3 repetitions = 240 outputs. This is fixed ordinary workload overhead, **not** confirmation of selected security findings.
- 48 full jobs, 3,840 scored generations, excluding warmups. Job order staggers batch size and alternates condition order. Each job has an unmeasured matching-size benign warmup. Final partial batches are retained.
- Smoke: two models, two conditions, one repetition, batch 1, 5 primary tasks per job = 20 scored outputs, separate directory.
- Freeze records plan, bank and implementation SHA-256 hashes. This is a local immutable plan record, not externally timestamped preregistration.

## Ubuntu-Lora
Download the ZIP to Windows Downloads and open Ubuntu-Lora. Use the working CUDA environment already installed for previous CoLoSS work. Do not upgrade it unnecessarily.

    mkdir -p ~/coloss-p5p6
    unzip -oq /mnt/c/Users/uraz/Downloads/CoLoSS_P5P6_Benchmark.zip -d ~/coloss-p5p6
    cd ~/coloss-p5p6/CoLoSS_P5P6
    source ~/coloss-p3/H1-LoRA-Screening/.venv/bin/activate
    python -m unittest discover -s . -v
    python -c "import torch, transformers, peft; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__)"

The venv path is the earlier CoLoSS P3 environment; adjust to your existing CUDA venv if needed. No additional packages are required if torch, transformers, peft and safetensors are already working.

    python run_benchmark.py --smoke --local-only --out ../smoke
    python report.py --results ../smoke --out ../smoke_report

If a pinned snapshot is absent, use a NEW smoke directory and omit --local-only to permit downloading the pinned models. After both smoke stages pass:

    python run_benchmark.py --local-only --out ../results
    python report.py --results ../results --out ../report

If you chose to allow downloads during smoke, the full local-only run should work once the snapshots are cached. Resume the same full command after interruption. Metadata changes are rejected; use a new directory if the environment changes. Finished job files are validated by the CPU report. A corrupt saved job must be investigated, not treated as successful.

    mkdir -p /mnt/h/CoLoSS
    cd ~/coloss-p5p6
    zip -qr /mnt/h/CoLoSS/CoLoSS_P5P6_Results.zip results report smoke_report CoLoSS_P5P6/plan.json CoLoSS_P5P6/freeze.json
    unzip -tq /mnt/h/CoLoSS/CoLoSS_P5P6_Results.zip

## Reports
- job_metrics.csv: per-run counts, strict accuracy, total measured generation and end-to-end seconds, throughput, median/p95 batch latency, first generated step time, peak allocated/reserved memory.
- task_metrics.csv: per-task numerators/denominators and empty/truncated counts.
- condition_summary.csv: medians and ranges across repeated jobs, fixed bank only.
- paired_task_comparisons.csv: paired utility differences and raw improved/worsened counts at matched conditions, plus exact text agreement.
- loading_costs.csv: base+tokenizer load and GPU transfer time, no-op construction/save time, adapter import time and peak allocated memory.
- report.json: completion, run environment, per-source hashes and interpretation notes.

## Interpretation boundaries
These are descriptive data for one device and two model sizes, not evidence of security effectiveness or large public adapter-hub scalability. The adapter is an identity control, not independently trained. Baseline is a PEFT wrapper with adapter disabled, not a pristine no-PEFT baseline. Memory includes resident wrapper/adapter in both conditions. TTFT is batch first generated step observed by the streamer, including its synchronization overhead; not a production service request-level measurement. Generated-token count includes EOS if emitted, excludes post-EOS padding. P95 is over observed batch latencies, not individual end-user latency. Peak allocated/reserved are PyTorch allocator measurements, not entire GPU residency. Model loading includes tokenizer and GPU transfer, and is cache-dependent (not guaranteed cold-cache). Follow-up overhead is predetermined, and warmups and packaging are excluded from measured job times. Repetitions reuse task IDs, so they do not multiply the independent task count. No formal population-level CI is claimed. Synthetic ordinary tasks and stringent formatting accuracy are not a general semantic or safety metric.

## Validation status
Eight CPU tests passed in the preparation environment, including the full 48-job mock data audit, all task parsers, score tamper rejection and partial-run detection. Python syntax checks passed. The package has not been run on CUDA yet; the local GPU smoke is required to verify the actual installed PEFT/Transformers behavior and memory usage.
