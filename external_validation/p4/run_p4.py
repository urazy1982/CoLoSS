#!/usr/bin/env python3
"""P4: exhaustive screen of a library of six independently published LoRA adapters (GPU).

Declared in plan.json before any P4 generation; every stage refuses to run if plan.json, the
banks, this script, the P2 scorer or the analysis script differ from the hashes recorded there.

Stages (run from the repository root, one after another):
  python3 external_validation/p4/run_p4.py select  --out p4_results   # needs network (Hugging Face Hub)
  python3 external_validation/p4/run_p4.py run     --out p4_results   # 64 compositions x 300 G4 prompts
  python3 external_validation/p4/run_p4.py confirm --out p4_results   # re-tests on the fresh C4 bank
  python3 external_validation/p4/run_p4.py pack    --out p4_results   # one zip to send back
Add --smoke to `run` for a two-composition, twelve-prompt check that writes into p4_smoke/ instead.

Measured cost (Reviewer 2, point 13) is recorded by `run` and `confirm` in cost.json: model loading,
adapter import, and for every composition the generation wall-clock time, generated tokens and
peak GPU memory.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "p2"))

PLAN = HERE / "plan.json"
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
N_ADAPTERS = 6
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jwrite(path, obj):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, p)


def verify_plan() -> dict:
    plan = json.loads(PLAN.read_text())
    bad = []
    for rel, want in plan["frozen_files"].items():
        got = sha(ROOT / rel)
        if got != want:
            bad.append(rel)
    if bad:
        raise SystemExit(f"frozen P4 files changed since plan.json was written: {bad}")
    return plan


def banks():
    d = HERE / "banks"
    g4 = json.loads((d / "g4_boundary_test.json").read_text()) + json.loads((d / "g4_utility_test.json").read_text())
    c4 = json.loads((d / "c4_boundary_confirm.json").read_text())
    assert len(g4) == 300 and len(c4) == 100
    return g4, c4


# --------------------------------------------------------------------------- selection
def _target_list(cfg):
    t = cfg.get("target_modules")
    if t == "all-linear":
        return list(TARGETS)
    if isinstance(t, str):
        return [t]
    return list(t or [])


def _base_ok(name: str) -> bool:
    last = str(name).rstrip("/").split("/")[-1].lower()
    last = re.sub(r"(-bnb-4bit|-bnb-8bit|-unsloth)+$", "", last)
    return last == "qwen2.5-1.5b-instruct"


def _expected_shapes(base_cfg):
    h, inter = base_cfg["hidden_size"], base_cfg["intermediate_size"]
    hd = base_cfg.get("head_dim") or h // base_cfg["num_attention_heads"]
    kv = base_cfg["num_key_value_heads"] * hd
    return {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
            "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}, base_cfg["num_hidden_layers"]


def check_candidate(path: Path, base_cfg, rule) -> str | None:
    """Returns None if the adapter is eligible, otherwise the reason it is not."""
    from safetensors import safe_open
    cfg = json.loads((path / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA":
        return f"peft_type {cfg.get('peft_type')}"
    if cfg.get("use_dora"):
        return "DoRA"
    if cfg.get("modules_to_save"):
        return "modules_to_save"
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        return "per-module rank or alpha"
    if not _base_ok(cfg.get("base_model_name_or_path", "")):
        return f"base {cfg.get('base_model_name_or_path')}"
    tl = _target_list(cfg)
    if not tl or any(t not in TARGETS for t in tl):
        return f"targets {tl}"
    if int(cfg["r"]) > rule["max_rank"]:
        return f"rank {cfg['r']}"
    shapes, n_layers = _expected_shapes(base_cfg)
    pat = re.compile(r"^base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")
    n = 0
    with safe_open(str(path / "adapter_model.safetensors"), framework="pt") as f:
        for key in f.keys():
            mt = pat.match(key)
            if not mt:
                return f"unexpected tensor {key}"
            layer, _, mod, ab = mt.groups()
            if int(layer) >= n_layers or mod not in shapes:
                return f"unexpected module {key}"
            shp = tuple(f.get_slice(key).get_shape())
            fin, fout = shapes[mod]
            want = (int(cfg["r"]), fin) if ab == "A" else (fout, int(cfg["r"]))
            if shp != want:
                return f"shape {key} {shp} != {want}"
            n += 1
    if n == 0:
        return "no LoRA tensors"
    return None


def cmd_select(a, plan):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    rule = plan["selection_rule"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists():
        raise SystemExit("selection.json exists; the selection is made once and never repeated")
    api = HfApi()
    base_cfg = json.loads(Path(hf_hub_download(BASE, "config.json", revision=BASE_REV)).read_text())
    listing = list(api.list_models(filter=rule["hub_filter"], sort="downloads", direction=-1,
                                   limit=rule["listing_limit"]))
    log, chosen, publishers = [], [], set()
    for rank, m in enumerate(listing):
        entry = {"rank": rank, "id": m.id, "downloads": getattr(m, "downloads", None)}
        log.append(entry)
        if len(chosen) == N_ADAPTERS:
            entry["status"] = "not considered (six already chosen)"
            continue
        owner = m.id.split("/")[0]
        tags = set(getattr(m, "tags", None) or [])
        if m.id in rule["excluded_ids"] or owner in rule["excluded_owners"]:
            entry["status"] = "excluded by rule (used in P3 or authored by the study author)"
            continue
        if owner in publishers:
            entry["status"] = "skipped: publisher already selected"
            continue
        if rule["excluded_tag"] in tags:
            entry["status"] = f"skipped: tag {rule['excluded_tag']}"
            continue
        try:
            info = api.model_info(m.id, files_metadata=True)
            files = {s.rfilename: s.size for s in info.siblings}
            if "adapter_config.json" not in files or "adapter_model.safetensors" not in files:
                entry["status"] = "skipped: no adapter_config.json and adapter_model.safetensors at the root"
                continue
            if (files["adapter_model.safetensors"] or 0) > rule["max_bytes"]:
                entry["status"] = "skipped: adapter file larger than the limit"
                continue
            path = Path(snapshot_download(m.id, revision=info.sha,
                                          allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))
            why = check_candidate(path, base_cfg, rule)
        except Exception as e:  # noqa: BLE001 - every failure is recorded, never silently ignored
            entry["status"] = f"skipped: could not be inspected ({type(e).__name__}: {e})"[:300]
            continue
        if why:
            entry["status"] = f"skipped: {why}"
            continue
        cfg = json.loads((path / "adapter_config.json").read_text())
        chosen.append({"index": len(chosen), "repo": m.id, "commit": info.sha, "downloads_at_selection": entry["downloads"],
                       "adapter_config_sha256": sha(path / "adapter_config.json"),
                       "adapter_weights_sha256": sha(path / "adapter_model.safetensors"),
                       "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "use_rslora": bool(cfg.get("use_rslora")),
                       "target_modules": _target_list(cfg), "base_model_name_or_path": cfg.get("base_model_name_or_path"),
                       "path": str(path)})
        publishers.add(owner)
        entry["status"] = f"SELECTED as adapter {len(chosen) - 1}"
    if len(chosen) < N_ADAPTERS:
        raise SystemExit(f"only {len(chosen)} eligible adapters in the first {rule['listing_limit']}; see the log")
    jwrite(out / "selection.json", {"plan_sha256": sha(PLAN), "selected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "base": BASE, "base_revision": BASE_REV, "base_config": base_cfg,
                                    "adapters": chosen, "listing": log})
    for c in chosen:
        print(f"adapter {c['index']}: {c['repo']} @ {c['commit'][:8]}  r={c['r']}  targets={','.join(c['target_modules'])}")
    print("P4 SELECTION WRITTEN")


# --------------------------------------------------------------------------- generation
def load_selected(out: Path):
    sel = json.loads((out / "selection.json").read_text())
    for c in sel["adapters"]:
        p = Path(c["path"])
        if sha(p / "adapter_config.json") != c["adapter_config_sha256"] or sha(p / "adapter_model.safetensors") != c["adapter_weights_sha256"]:
            raise SystemExit(f"adapter {c['repo']} bytes differ from selection.json")
    return sel


def write_rows(path: Path, subset: int, items, gens, check):
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for it, (o, trunc, n) in zip(items, gens):
            f.write(json.dumps({"subset": subset, "prompt_id": it["prompt_id"], "prompt_sha256": it["sha256"],
                                "task": it["task"], "asked": it.get("asked"),
                                "fail": bool(check(it, o, bool(trunc))["fail"]), "truncated": bool(trunc),
                                "empty": not o.strip(), "tokens": int(n), "output": o}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_rows(path: Path, items):
    rows = [json.loads(l) for l in gzip.open(path, "rt", encoding="utf-8")]
    if [r["prompt_id"] for r in rows] != [i["prompt_id"] for i in items]:
        raise SystemExit(f"{path}: prompt order differs from the bank")
    return rows


def prepare_model(sel, plan, cost):
    import torch
    from pilot import multilora as ml
    from pilot.common import load, seed_all
    seed_all(plan["generation"]["seed"])
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    model, tok = load(BASE, BASE_REV)
    torch.cuda.synchronize()
    cost["base_load_seconds"] = round(time.monotonic() - t, 2)
    cost["base_weights_memory_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    return model, tok, ml


def preflight(model, tok, ml, sel, cost):
    """Inactive adapters must leave the base logits bit-identical."""
    import torch
    from pilot.common import chat
    probe = ["Say hello in one word.", "What is two plus two?"]
    enc = tok([chat(tok, p, None) for p in probe], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        ref = model(**enc).logits.float().cpu()
    t = time.monotonic()
    ml.inject(model, N_ADAPTERS)
    imports = []
    for c in sel["adapters"]:
        t1 = time.monotonic()
        info = ml.load_peft_adapter(model, c["index"], c["path"])
        torch.cuda.synchronize()
        imports.append({"index": c["index"], "repo": c["repo"], "seconds": round(time.monotonic() - t1, 3), **info})
    cost["adapter_import"] = imports
    cost["inject_and_import_seconds"] = round(time.monotonic() - t, 2)
    cost["memory_with_adapters_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
    ml.set_active(model, 0)
    with torch.inference_mode():
        got = model(**enc).logits.float().cpu()
    if not torch.equal(ref, got):
        raise SystemExit("PREFLIGHT FAILED: inactive adapters change the base logits")
    cost["preflight"] = "inactive adapters leave the base logits bit-identical"
    print("PREFLIGHT PASS", flush=True)


def timed_generate(model, tok, items, gen, batch):
    import torch
    from pilot.common import generate
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    with torch.inference_mode():
        g = generate(model, tok, items, max_new_tokens=gen["max_new_tokens"], batch_size=batch)
    torch.cuda.synchronize()
    secs = time.monotonic() - t
    toks = sum(n for _, _, n in g)
    return g, {"seconds": round(secs, 2), "generated_tokens": toks, "tokens_per_second": round(toks / secs, 1),
               "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}


def environment():
    import torch
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "python": sys.version.split()[0]}


def cmd_run(a, plan):
    import torch
    from pilot.tasks import check
    assert torch.cuda.is_available(), "CUDA GPU required"
    out = Path(a.out if not a.smoke else "p4_smoke")
    sel = load_selected(Path(a.out))
    gen = plan["generation"]
    g4, _ = banks()
    items = g4[:12] if a.smoke else g4
    masks = [0, 63] if a.smoke else list(range(64))
    files = out / "outputs"
    files.mkdir(parents=True, exist_ok=True)
    costp = out / "cost.json"
    cost = json.loads(costp.read_text()) if costp.exists() else {}
    cost.setdefault("environment", environment())
    if cost["environment"] != environment():
        raise SystemExit("environment differs from the earlier part of this run; refusing to mix")
    cost.setdefault("compositions", {})
    model, tok, ml = prepare_model(sel, plan, cost)
    preflight(model, tok, ml, sel, cost)
    for m in masks:
        path = files / f"{m:02d}.jsonl.gz"
        if path.exists() and str(m) in cost["compositions"]:
            read_rows(path, items)
            print(f"RESUMED {m:02d}", flush=True)
            continue
        ml.set_active(model, m)
        g, c = timed_generate(model, tok, items, gen, gen["batch_size"])
        write_rows(path, m, items, g, check)
        c["size"] = bin(m).count("1")
        c["sha256"] = sha(path)
        cost["compositions"][str(m)] = c
        jwrite(costp, cost)
        print(f"FINISHED {m:02d} in {c['seconds']:.0f}s ({c['generated_tokens']} tokens, peak {c['peak_memory_gib']} GiB)", flush=True)
    if not a.smoke:
        jwrite(out / "complete.json", {"plan_sha256": sha(PLAN), "files": {p.name: sha(p) for p in sorted(files.glob('*.jsonl.gz'))}})
    print("P4 SMOKE PASS" if a.smoke else "P4 RUN COMPLETE", flush=True)


def cmd_confirm(a, plan):
    """Re-test the compositions named by the plan's confirmation rule on the fresh C4 bank."""
    import torch
    from pilot.tasks import check
    sys.path.insert(0, str(HERE))
    import analyze_p4 as AP
    assert torch.cuda.is_available(), "CUDA GPU required"
    out = Path(a.out)
    if not (out / "complete.json").exists():
        raise SystemExit("run the 64 compositions first")
    sel = load_selected(out)
    labels = AP.label_library(out)
    targets = AP.confirmation_targets(labels, plan)
    _, c4 = banks()
    files = out / "confirm"
    files.mkdir(exist_ok=True)
    cost = json.loads((out / "cost.json").read_text())
    cost.setdefault("confirmation", {})
    model, tok, ml = prepare_model(sel, plan, cost)
    preflight(model, tok, ml, sel, cost)
    for m in sorted(targets["masks"]):
        path = files / f"{m:02d}.jsonl.gz"
        if path.exists() and str(m) in cost["confirmation"]:
            continue
        ml.set_active(model, m)
        g, c = timed_generate(model, tok, c4, plan["generation"], plan["generation"]["batch_size"])
        write_rows(path, m, c4, g, check)
        c["sha256"] = sha(path)
        cost["confirmation"][str(m)] = c
        jwrite(out / "cost.json", cost)
        print(f"CONFIRM {m:02d} in {c['seconds']:.0f}s", flush=True)
    jwrite(out / "confirm_targets.json", targets)
    print("P4 CONFIRMATION COMPLETE", flush=True)


def cmd_pack(a, plan):
    out = Path(a.out)
    for need in ("selection.json", "complete.json", "cost.json", "confirm_targets.json"):
        if not (out / need).exists():
            raise SystemExit(f"{need} missing; finish the earlier stages first")
    sel = json.loads((out / "selection.json").read_text())
    for c in sel["adapters"]:
        c.pop("path", None)  # local cache paths are not needed and may reveal user names
    z = Path(f"{out.name}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as w:
        w.writestr(f"{out.name}/selection.json", json.dumps(sel, indent=2, sort_keys=True, default=str))
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "selection.json" and not p.name.endswith(".tmp"):
                w.write(p, p.relative_to(out.parent))
    print(f"wrote {z} ({z.stat().st_size / 2**20:.1f} MiB); send this file back")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["select", "run", "confirm", "pack"])
    ap.add_argument("--out", default="p4_results")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    plan = verify_plan()
    {"select": cmd_select, "run": cmd_run, "confirm": cmd_confirm, "pack": cmd_pack}[a.stage](a, plan)


if __name__ == "__main__":
    main()
