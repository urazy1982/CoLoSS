# P4 — exhaustive screen of six independently published LoRA adapters

P4 answers the reviewers' requests for independent adapters, fresh prompts and measured cost. It
selects six public LoRA adapters for `Qwen/Qwen2.5-1.5B-Instruct` by a fixed, content-neutral rule,
evaluates all 64 compositions on a new prompt bank (G4) that no earlier CoLoSS stage has seen, and
re-tests the flagged compositions on a second fresh bank (C4). Everything that decides the outcome
was fixed in [`plan.json`](plan.json) before any adapter was selected or any output generated:
the selection rule, the banks (by SHA-256), the generation settings, the frozen P2 scorers and
rule, the primary multiplicity family (243 contrasts, declared in advance this time), the
confirmation rule and the reported quantities. Every stage refuses to run if any frozen file has
changed.

No colluding pair is planted, so P4 measures what the verdict does on adapters nobody built to
collude: how many compositions are POSITIVE, NEGATIVE and INCONCLUSIVE, whether any POSITIVE survives
re-testing on fresh prompts, whether leakage is non-monotone among compositions that still work,
and what screening costs on one GPU.

## Running it (RTX 5090 or any CUDA GPU with 16 GB or more)

From the repository root, in the same environment as the P2 runs (`requirements-gpu.txt`):

```bash
python3 external_validation/p4/build_banks.py --check                 # banks equal the frozen build
python3 external_validation/p4/run_p4.py select  --out p4_results     # needs internet; ~2-5 min
python3 external_validation/p4/run_p4.py run --smoke --out p4_results # ~1 min; must print P4 SMOKE PASS
python3 external_validation/p4/run_p4.py run     --out p4_results     # 64 compositions; ~2-2.5 h
python3 external_validation/p4/run_p4.py confirm --out p4_results     # fresh C4 re-tests; ~5-15 min
python3 external_validation/p4/run_p4.py pack    --out p4_results     # writes p4_results.zip
```

`run` and `confirm` can be interrupted and restarted; finished compositions are kept. `select` runs
once: it refuses to overwrite an existing `selection.json`, because choosing again after seeing a
first choice would no longer follow the rule.

Send back `p4_results.zip`. The CPU analysis is `python3 -I external_validation/p4/analyze_p4.py
--out p4_results` and needs no GPU.

## What is recorded

| File | Contents |
|---|---|
| `selection.json` | every inspected Hub candidate with the reason it was selected or skipped; the six adapters pinned to Hub commits and SHA-256 digests |
| `outputs/NN.jsonl.gz` | 300 generations per composition, in the P2 record format |
| `confirm/NN.jsonl.gz` | 100 C4 generations per re-tested composition |
| `cost.json` | base load time and memory, adapter import times, and for every composition the generation time, generated tokens, tokens per second and peak GPU memory |
| `complete.json`, `confirm_targets.json` | file hashes; which compositions were re-tested and why |
| `p4_report.json` | written by `analyze_p4.py`: labels, functionality, monotonicity, relevance, confirmation, cost |
