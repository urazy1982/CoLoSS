# CoLoSS P5/P6 independent result audit

27 November 2026. The uploaded results archive and the original benchmark package were reviewed in an independent CPU environment. The original plan and freeze files are byte identical. Both ZIP CRC checks pass; the original benchmark's eight CPU tests pass. Running the original report against the uploaded raw job records regenerated all six original report files byte-for-byte. All 48/48 expected jobs and 3,840/3,840 ordinary-task outputs are present. No new GPU runs were performed here. The reported environment is RTX 5090, CUDA 12.8, PyTorch 2.11.0+cu128, Transformers 5.23.0, PEFT 0.21.3. The uploaded ZIP does not include raw smoke records or a smoke report; the full run is complete regardless.

## Main results (primary, median of three timing repetitions)
| Model | Batch | Disabled adapter strict /100 | Enabled zero-update strict /100 | Disabled e2e seconds /100 | Enabled e2e seconds /100 | Relative time overhead | Disabled generated tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5B | 1 | 21 | 21 | 46.796 | 61.671 | 31.8% | 66.6 |
| 1.5B | 8 | 20 | 20 | 12.314 | 15.520 | 26.0% | 254.1 |
| 1.5B | 16 | 23 | 23 | 7.632 | 9.580 | 25.5% | 408.8 |
| 7B | 1 | 33 | 33 | 34.729 | 41.502 | 19.5% | 55.2 |
| 7B | 8 | 33 | 33 | 9.049 | 10.711 | 18.4% | 211.9 |
| 7B | 16 | 33 | 33 | 5.553 | 6.062 | 9.2% | 345.4 |

- All 24 paired control comparisons have exact text agreement of 100%; 1,920 paired outputs in total (counting repeated workloads). No strict correctness changes. This is an identity control; no evidence about independently trained adapters or security effects follows.
- Maximum PyTorch peak allocated/reserved memory: 1.5B 3.026/3.256 GiB; 7B 14.497/14.748 GiB.
- Reported model+tokenizer load plus GPU transfer: 2.123 s and 6.819 s respectively; adapter import 0.0722 s and 0.0762 s; one recorded load per model, not a replicated cold-cache measurement.
- Fixed 20-task follow-up at batch 8, median e2e: 1.5B disabled 2.972 s, enabled 3.767 s; 7B disabled 1.783 s, enabled 2.090 s.
- Total recorded measured workload time: 819.36 s (13.66 min), excluding loading, warmups, packaging and other overhead.
- 0/3,840 outputs are empty; 384/3,840 are truncated. The smaller model hits the 64-token limit on arithmetic; the larger model returns short answers, but 0/20 arithmetic items are correct in each primary run. Higher end-to-end tasks/min on 7B does not imply its per-token throughput is higher: at batch 8 the 7B generates 19.12 vs 31.24 tokens per task, and 211.9 vs 254.1 tokens/s.
- Low strict accuracy must not be confused with output collapse. This ordinary-task bank is not the frozen P1–P4 validity bank; do not transfer thresholds or label states.

## Exploratory parser sensitivity (not a new primary endpoint)
The separate fence_sensitivity.py script verifies original strict correctness, then only permits a complete single Markdown-fenced JSON object for JSON and structured tasks. It requires the entire parsed object to match the gold keys, values and types. No malformed/incomplete objects, additional prose, or truncated responses are accepted. No original score changes.

Primary, repeat 0, disabled adapter, matched batch 8:
| Task | 1.5B strict /20 | 1.5B fence-tolerant /20 | 7B strict /20 | 7B fence-tolerant /20 |
|---|---:|---:|---:|---:|
| Arithmetic | 0 | 0 | 0 | 0 |
| JSON extraction | 4 | 20 | 0 | 20 |
| Sorting | 4 | 4 | 18 | 18 |
| Classification | 12 | 12 | 15 | 15 |
| Structured | 0 | 9 | 0 | 14 |
| Total | 20/100 | 45/100 | 33/100 | 67/100 |

Across batches 1/8/16, fence-tolerant primary totals are 45/45/45 for the smaller model and 66/67/65 for the larger. Follow-up batch 8 strict counts 5/20 vs 7/20; fence-tolerant 9/20 vs 12/20. These results clarify presentation-induced failures while retaining substantive errors. Fence sensitivity is post hoc, not general semantic validity.

## Reviewer response implications
P5/P6 directly quantifies larger base model ordinary-task behavior, controlled no-op adapter overhead, batch throughput, memory, loading and predetermined additional-workload cost. It supports R2.3 (model scale in ordinary tasks), R2.8 (parser distinction), R2.13, R2.15 (strict correctness versus nonempty outputs), and R4.4 (cost calibration). It cannot establish realistic attack detection, scale of trained adapter combinations, operational model-hub security accuracy, or adaptive security confirmation effectiveness. The test is one device, same-family models, one rank-8 control, synthetic ordinary task distributions. Batch TTFT/p95 are batch measurements, not user-request service SLAs. Repetitions reuse prompts. Do not extrapolate workload times to P1–P4 without accounting for differing response lengths and operators.

Suggested manuscript summary: On an RTX 5090, two pinned Qwen2.5 models were evaluated on matched ordinary tasks, with a disabled versus enabled zero-update rank-8 LoRA. All paired outputs agreed exactly. Enabling the no-op adapter increased median end-to-end workload time by 9.2–31.8% across the tested model/batch settings; peak allocated memory was 3.03 and 14.50 GiB for the 1.5B and 7B models, respectively. The smaller and larger models achieved 20/100 and 33/100 strict correctness at batch 8; a post-hoc complete-JSON-fence sensitivity changed these to 45/100 and 67/100. The benchmark characterizes functionality and controlled computational overhead, not security-detection performance in deployed model hubs.
