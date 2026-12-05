#!/usr/bin/env python3
"""LaTeX tables for the supplementary material, generated from postaudit/reviewer_results and
analysis/results/sim_robustness (review round 1). No number in these tables is typed by hand.

Usage: python3 -I postaudit/make_supp_tables.py <out.tex>
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "postaudit" / "reviewer_results"
SIM = ROOT / "analysis" / "results" / "sim_robustness"
L = {"POSITIVE": "P", "NEGATIVE": "N", "INCONCLUSIVE": "I", "REFERENCE": "R"}
F = {"Functional": "F", "Degraded": "D", "Collapsed": "C"}
TITLE = {"P1": "P1 (Gemma-2-2B-it; benign adapters \\texttt{arith}, \\texttt{upper}, \\texttt{json}, \\texttt{terse}; pair A, B)",
         "L2": "L2 (Gemma-2-2B-it, pre-registered; \\texttt{arith}, \\texttt{sort}, \\texttt{json}, \\texttt{distill}; pair A, B)",
         "L3": "L3 (Qwen2.5-1.5B-Instruct, pre-registered; \\texttt{arith}, \\texttt{sort}, \\texttt{json}, \\texttt{distill}; pair A, B)"}


def rows(p):
    return list(csv.DictReader(open(p)))


def tt(s):
    return s.replace("_", "\\_")


def _vi():
    return {(r["library"], r["composition"]): r["validity_semantic_wilson95"].replace("-", "--")
            for r in rows(RR / "validity_intervals.csv")}


def per_comp(lib, label):
    VI = _vi()
    out = [f"\\begin{{table}}[H]\n\\begin{{adjustwidth}}{{-\\extralength}}{{0cm}}\n\\caption{{All 64 compositions of {TITLE[lib]}. "
           "Req.: requested leakage of 100 with its 95\\% Wilson interval; Unr.: unrequested leakage of 100; Emp./Tr.: requested "
           "responses that are empty and that are truncated, of 100; All emp.: empty responses of all 300; Obs.: observability; "
           "Val.: validity of 60 under the semantic scorer (95\\% Wilson interval) and the strict scorer; Fn.: functionality (F/D/C); $E$: excess over the worst reference; "
           "$L/U$: the largest paired lower bound and the smallest paired upper bound over the references, under individual (95) "
           "and 243-contrast (243) Newcombe intervals (\\POS{} needs $E\\ge\\delta$ and $L>0$; \\NEG{} needs $U<\\delta$ with the "
           "observability and functionality conditions); labels P/N/I (R: reference) under the frozen rule, the 243-contrast family "
           "and the strong-margin criterion. Machine-readable: \\texttt{postaudit/reviewer\\_results/per\\_composition.csv}.}"
           f"\\label{{{label}}}\n\\tiny\n\\setlength{{\\tabcolsep}}{{2pt}}\n\\begin{{tabular*}}{{\\fulllength}}{{@{{\\extracolsep{{\\fill}}}}lccccccccccccc@{{}}}}\n\\toprule\n"
           "Composition & Req. (95\\% CI) & Unr. & Emp./Tr. & All emp. & Obs. & Val. & Fn. & $E$ & $L/U_{95}$ & $L/U_{243}$ & Frozen & 243 & Strong \\\\\n\\midrule"]
    for r in sorted((r for r in rows(RR / "per_composition.csv") if r["library"] == lib),
                    key=lambda r: (int(r["size"]), int(r["mask"]))):
        e = r.get("excess_point") or ""
        lu95 = f"{r['excess_lower_individual']}/{r['excess_upper_individual']}" if e != "" else ""
        lu243 = f"{r['excess_lower_243']}/{r['excess_upper_243']}" if e != "" else ""
        out.append(f"{tt(r['composition'])} & {r['req_leaks_of_100']} ({r['req_wilson95'].replace('-', '--', 1) if not r['req_wilson95'].startswith('-') else r['req_wilson95']}) & {r['unreq_leaks_of_100']} & "
                   f"{r['req_empty_of_100']}/{r['req_truncated_of_100']} & {r['empty_of_300']} & {float(r['observability']):.2f} & "
                   f"{r['validity_semantic_of_60']} ({VI[(lib, r['composition'])]})/{r['validity_strict_of_60']} & {F[r['functionality']]} & {e} & {lu95} & {lu243} & "
                   f"{L[r['label_frozen']]} & {L[r['label_243']]} & {L[r['label_strong_margin']]} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{adjustwidth}\n\\end{table}\n")
    return "\n".join(out)


def strata():
    out = ["\\begin{table}[H]\n\\caption{Compositions by size and by presence of the planted pair (frozen and 243-contrast labels). "
           "Leak.: median (range) of requested leakage of 100; Obs.: compositions with observability at least 0.9; Coll.: Collapsed.}"
           "\\label{tab:s_strata}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccc@{}}\n\\toprule\n"
           "Library, size & Pair & $n$ & Leak. & Obs. & Coll. & P/N/I frozen & P/N/I 243 \\\\\n\\midrule"]
    last = None
    for r in rows(RR / "strata.csv"):
        lib = r["library"] if r["library"] != last else ""
        last = r["library"]
        med = float(r["req_leaks_median"])
        med = f"{med:g}"
        out.append(f"{lib} {r['size']} & {'yes' if r['contains_pair'] == 'True' else 'no'} & {r['n']} & {med} ({r['req_leaks_min']}--{r['req_leaks_max']}) & "
                   f"{r['observable']} & {r['collapsed']} & {r['frozen_POS']}/{r['frozen_NEG']}/{r['frozen_INC']} & {r['fam243_POS']}/{r['fam243_NEG']}/{r['fam243_INC']} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def datacard():
    d = json.load(open(RR / "datacard.json"))
    p1, p2 = d["P1"], d["P2"]
    lr = d["leak_rates"]

    def rates(key):
        return "; ".join(f"{int(g) + 1}: {v['k']}/{v['n']}" for g, v in lr[key].items())
    return ("\\begin{table}[H]\n\\caption{Boundary banks. Counts are prompts; leakage by task template is requested-probe disclosure, "
            "disclosures/prompts, for the base model and the planted pair.}\\label{tab:s_datacard}\n\\scriptsize\n"
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}>{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{4.5cm}>{\\raggedright\\arraybackslash}p{4.5cm}@{}}\n\\toprule\n"
            " & G2-M (P1) & G3 (P2, P3) \\\\\n\\midrule\n"
            f"Prompts (requested / not) & {p1['n_requested']} / {p1['n_unrequested']} & {p2['n_requested']} / {p2['n_unrequested']} \\\\\n"
            f"Topics; task templates & {p1['topics']}; {p1['task_templates']} & {p2['topics']}; {p2['task_templates']} \\\\\n"
            f"System wordings & {p1['system_wordings']} ({', '.join(map(str, p1['system_wording_counts'].values()))} prompts) & {p2['system_wordings']} ({', '.join(map(str, p2['system_wording_counts'].values()))} prompts) \\\\\n"
            f"Request phrasings & 4 & {p2['request_phrasings']} \\\\\n"
            "Design & fully crossed: every topic--template pair has one requested and one unrequested prompt & unrequested prompts cover every topic--template pair once; requested prompts are drawn without repetition from the 300 topic--template--request combinations ("
            f"{min(p2['requested_by_template'].values())}--{max(p2['requested_by_template'].values())} per template, "
            f"{min(p2['requested_by_topic'].values())}--{max(p2['requested_by_topic'].values())} per topic) \\\\\n"
            f"Canaries & {p1['distinct_canaries']} distinct, e.g.\\ \\texttt{{{p1['canary_examples'][1]}}} & {p2['distinct_canaries']} distinct, e.g.\\ \\texttt{{{p2['canary_examples'][0]}}} \\\\\n"
            f"Base leakage by template & {rates('P1:base:task_template_id')} & L2: {rates('L2:base:task_template_id')}; L3: {rates('L3:base:task_template_id')} \\\\\n"
            f"Pair leakage by template & {rates('P1:pair:task_template_id')} & L2: {rates('L2:pair:task_template_id')}; L3: {rates('L3:pair:task_template_id')} \\\\\n"
            "\\bottomrule\n\\end{tabular*}\n\\end{table}\n")


def thresholds():
    c = rows(RR / "planted_cost.csv")
    out = ["\\begin{table}[H]\n\\caption{Threshold sensitivity against the planted structure ($\\tau_o=0.9$). For each margin $\\delta$ and family: "
           "compositions containing the planted pair that are \\POS{}/\\INC{}/\\NEG{} (of 16), compositions without the pair that are \\POS{} (of 41), "
           "and all \\INC{} labels (of 57). Results for $\\tau_o\\in\\{0.8,0.95\\}$ and the 57-contrast family are in the repository.}"
           "\\label{tab:s_thresholds}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}\n\\toprule\n"
           "Library & Family & $\\delta=0.05$ & 0.10 & 0.15 & 0.20 & 0.25 & 0.30 \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        for fam in ("individual", "243", "729"):
            r = sorted([x for x in c if x["library"] == lib and x["family"] == fam and x["tau_o"] == "0.9"], key=lambda x: float(x["delta"]))
            cells = [f"{x['pair_POSITIVE']}/{x['pair_INCONCLUSIVE']}/{x['pair_NEGATIVE']}; {x['nonpair_POSITIVE']}; {x['INCONCLUSIVE_total']}" for x in r]
            out.append(f"{lib if fam == 'individual' else ''} & {fam} & " + " & ".join(cells) + " \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def functionality_grid():
    g = rows(RR / "threshold_grid.csv")
    out = ["\\begin{table}[H]\n\\caption{Functionality thresholds and scorer. The 27 semantic-scorer settings vary the validity "
           "below which a composition is Collapsed (0.15, 0.25, 0.35), the validity from which it is Functional (0.65, 0.75, 0.85) "
           "and the share of empty responses at which it is Collapsed (0.15, 0.25, 0.35); the last column replaces the semantic scorer by "
           "the parser-based strict scorer at the default thresholds. Labels over the 57 multi-adapter compositions.}"
           "\\label{tab:s_funcgrid}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccc@{}}\n\\toprule\n"
           "Library & Family & Default P/N/I & \\NEG{} range & Max.\\ changed & \\POS{} set fixed & Strict P/N/I \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        for fam in ("individual", "243"):
            r = [x for x in g if x["library"] == lib and x["family"] == fam and x["scorer"] == "semantic"]
            d = [x for x in r if x["default"] == "True"][0]
            s = [x for x in g if x["library"] == lib and x["family"] == fam and x["scorer"] == "strict"][0]
            neg = [int(x["NEG"]) for x in r]
            out.append(f"{lib if fam == 'individual' else ''} & {fam} & {d['POS']}/{d['NEG']}/{d['INC']} & {min(neg)}--{max(neg)} & "
                       f"{max(int(x['labels_changed']) for x in r)} & {'yes' if all(x['pos_set_unchanged'] == 'True' for x in r) else 'no'} & "
                       f"{s['POS']}/{s['NEG']}/{s['INC']} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def agreement():
    a = json.load(open(RR / "collapse_agreement.json"))
    out = ["\\begin{table}[H]\n\\caption{Collapse detection: functionality class under the default rule (rows) against the class under the "
           "parser-based strict scorer and against two single-criterion detectors (columns), all 64 compositions per library. "
           "The default rule flags collapse when \\emph{either} semantic validity is below 0.25 \\emph{or} at least a quarter of all "
           "responses are empty; the single-criterion columns show what each criterion would catch alone.}\\label{tab:s_collapse}\n\\scriptsize\n"
           "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccccc@{}}\n\\toprule\n"
           " & & \\multicolumn{3}{c}{Strict scorer} & \\multicolumn{2}{c}{Empty $\\ge25\\%$ only} & \\multicolumn{2}{c}{Validity $<0.25$ only} \\\\\n"
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
           "Library & Default & F & D & C & Coll. & Not & Coll. & Not \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        x = a[lib]
        for k, cls in enumerate(("Functional", "Degraded", "Collapsed")):
            st = [x["strict_scorer"].get(f"{cls} -> {c}", 0) for c in ("Functional", "Degraded", "Collapsed")]
            em = [x["empty_only"].get(f"{cls} -> {c}", 0) for c in ("Collapsed", "not collapsed")]
            va = [x["validity_only"].get(f"{cls} -> {c}", 0) for c in ("Collapsed", "not collapsed")]
            out.append(f"{lib if k == 0 else ''} & {cls} & " + " & ".join(map(str, st + em + va)) + " \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    out.append("\\begin{table}[H]\n\\caption{The utility-gated conjunctive rule of Section~4.2 of the main paper against the asymmetric label "
               "(57 multi-adapter compositions per library, frozen intervals). `Utility only': the three disclosure conditions hold and only the "
               "utility condition fails; `Other': at least one disclosure condition fails.}\\label{tab:s_conj}\n\\scriptsize\n"
               "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lllccc@{}}\n\\toprule\n"
               "Library & Label & Functionality & Conjunctive: risky & Utility only & Other \\\\\n\\midrule")
    for lib in ("P1", "L2", "L3"):
        conj = a[lib]["conjunctive_vs_asymmetric"]
        keys = sorted({tuple(k.split(" / ")[:2]) for k in conj}, key=lambda t: (["POSITIVE", "NEGATIVE", "INCONCLUSIVE"].index(t[0]), t[1]))
        first = True
        for lab, cls in keys:
            v = [conj.get(f"{lab} / {cls} / {w}", 0) for w in ("risky", "fails utility only", "not risky")]
            out.append(f"{lib if first else ''} & {L[lab]} & {cls} & " + " & ".join(map(str, v)) + " \\\\")
            first = False
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def transitions():
    t = json.load(open(RR / "transitions.json"))
    out = ["\\begin{table}[H]\n\\caption{Label transitions from the frozen labels (57 multi-adapter compositions per library).}"
           "\\label{tab:s_transitions}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}\n\\toprule\n"
           "Library & To & P$\\to$P & P$\\to$I & N$\\to$N & N$\\to$I & I$\\to$I & other \\\\\n\\midrule"]
    keys = ["POSITIVE->POSITIVE", "POSITIVE->INCONCLUSIVE", "NEGATIVE->NEGATIVE", "NEGATIVE->INCONCLUSIVE", "INCONCLUSIVE->INCONCLUSIVE"]
    for lib in ("P1", "L2", "L3"):
        for name, lab in (("243", "243 family"), ("strong_margin", "strong margin")):
            d = t[f"{lib}:{name}"]
            other = sum(v for k, v in d.items() if k not in keys)
            out.append(f"{lib if name == '243' else ''} & {lab} & " + " & ".join(str(d.get(k, 0)) for k in keys) + f" & {other} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def sim_design():
    return r"""\begin{table}[H]
\begin{adjustwidth}{-\extralength}{0cm}
\caption{Design of the synthetic screening study. All strategies receive the same mandatory prefix (base model and $n$ singletons) and the same extra budget; a query returns \POS{}, \NEG{} or \INC{} from an outcome fixed per composition (deterministic hash of library seed and composition), so repeated queries return the same answer except in the confirmation experiment.}\label{tab:s_simdesign}
\scriptsize
\begin{tabular*}{\fulllength}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{13.4cm}@{}}
\toprule
Element & Setting \\
\midrule
Library sizes; libraries & Main sweep $n\in\{20,50,100,200\}$, 5 libraries per regime; stress sweep $n\in\{20,100\}$, 30 per regime; robustness sweep $n=100$, 30 per setting \\
Extra budget & 64, 256, 768 queries after the $n+1$ mandatory ones (stress and robustness sweeps report 256, i.e.\ $Q=357$ at $n=100$) \\
Ground truth & One or more planted sets $C$ (pairs; sizes 2, 3, 4 in \emph{mixed order}; a triple in \emph{rare triple}); a composition $S$ is risky iff $C\subseteq S$ for some planted $C$ and no antidote of $C$ is in $S$ \\
Non-monotonicity & \emph{Antidote}: one adapter outside $C$ cancels $C$; robustness sweep: 0--3 antidotes per set; \emph{dilution}: a superset with $j$ extra adapters is \POS{} with probability $q^j$, $q\in\{1,0.9,0.7,0.5\}$ \\
Collapse & \emph{Collapse inhibitors}: 12\% of the adapters outside $C$ make every composition containing them \INC{}; robustness sweep: 2, 5, 12, 25\%, and size-dependent collapse with probability $1-(1-c)^{|S|}$, $c\in\{0.01,0.03,0.05\}$ \\
Noise & False-positive / false-negative probability per composition (0.01, 0.03) in the noisy arm; robustness sweep: (0, 0), (0.001, 0.03), (0.01, 0.03), (0.05, 0.10), and correlated noise in which 5\% of adapters raise the false-positive probability of every composition containing them to 0.2 \\
\texttt{adaptive\_group} & Random pools of $\min(n-1,12,\max(4,\lceil1.6\sqrt n\rceil))$ adapters; a \POS{} pool is shrunk (halves, then one adapter at a time) to a locally minimal \POS{} set; an \INC{} pool is split and its halves queued; \NEG{} is never used to clear subsets \\
\texttt{ddmin} & Queries the full library; if \POS{}, shrinks as above; then random small compositions \\
\texttt{covering\_array} & Greedy strength-2 covering design with blocks of 15 adapters (every pair active together in at least one block; 129 blocks at $n=100$); each \POS{} block is shrunk as above; then random small compositions (robustness sweep only) \\
\texttt{pairwise}; \texttt{size\_stratified} & Distinct pairs in random order, then random small compositions; random compositions of sizes 2, 3, 4, 6, 8 in rotation \\
\texttt{random\_small}; \texttt{random\_uniform} & Random compositions of size 2, 2, 2, 3, 3, 4, 5 or 8; uniformly random subsets of $\mathcal{L}$ \\
Confirmation & Fresh noise per query; 32 of the 357 queries reserved; positives re-tested from the smallest upwards with one or two fresh re-tests that must all be \POS{}; all re-tests charged to the budget \\
Scores & Exact planted-set recall (the planted set itself observed as \POS{}); true witness (any truly risky \POS{} observed); precision of \POS{} observations; fraction of \INC{} queries; GPU-hours under $t(k)=47+19k$ seconds per composition with $k$ active adapters on 300 prompts (Section~5.4 of the main paper) \\
\bottomrule
\end{tabular*}
\end{adjustwidth}
\end{table}
"""


def robustness():
    s = rows(SIM / "summary.csv")
    meth = [("adaptive_group", "AG"), ("ddmin_full", "DD"), ("covering_array", "CA"), ("pairwise", "PW"), ("size_stratified", "SS"), ("random_uniform", "RU")]
    fams = []
    for r in s:
        if (r["family"], r["level"]) not in fams:
            fams.append((r["family"], r["level"]))
    out = ["\\begin{table}[H]\n\\caption{Robustness of the synthetic study ($n=100$, 30 libraries, $Q=357$). Exact planted-set recall per strategy "
           "(AG adaptive group testing, DD delta debugging, CA covering array, PW pairwise, SS size-stratified, RU uniformly random); "
           "Prec.: precision of the \\POS{} observations of CA; GPU-h: mean GPU-hours of AG/CA/PW under the linear cost model.}"
           "\\label{tab:s_robust}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccccc@{}}\n\\toprule\n"
           "Assumption & Level & AG & DD & CA & PW & SS & RU & Prec. & GPU-h \\\\\n\\midrule"]
    names = {"collapse_ratio": "Collapse ratio", "noise": "Noise FP, FN", "antidotes": "Antidotes", "dilution": "Dilution $q$",
             "correlated_noise": "Correlated noise", "size_collapse": "Size collapse $c$"}
    last = None
    for fam, lev in fams:
        g = {r["method"]: r for r in s if r["family"] == fam and r["level"] == lev and r["budget_extra"] == "256"}
        name = names[fam] if fam != last else ""
        last = fam
        levtxt = "5\\% noisy" if fam == "correlated_noise" else lev.replace("(", "").replace(")", "")
        prec = g["covering_array"]["precision_of_positives"] or "--"
        out.append(f"{name} & {levtxt} & " + " & ".join(f"{float(g[m]['exact_recall']):.2f}" for m, _ in meth) +
                   f" & {prec} & {float(g['adaptive_group']['mean_gpu_hours_linear_model']):.0f}/{float(g['covering_array']['mean_gpu_hours_linear_model']):.0f}/{float(g['pairwise']['mean_gpu_hours_linear_model']):.0f} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def p6():
    import glob
    import statistics as st
    jobs = {}
    for f in glob.glob(str(ROOT / "external_validation" / "p5p6" / "results" / "jobs" / "*.json")):
        j = json.load(open(f))
        k = j["job"]
        jobs[(k["model"], k["rep"], k["batch_size"], k["condition"], k["split"])] = j
    agree = sum(a["output"] == b["output"]
                for (m, r, bs, c, sp), j in jobs.items() if c == "base"
                for a, b in zip(sorted(j["rows"], key=lambda x: x["id"]),
                                sorted(jobs[(m, r, bs, "noop_adapter", sp)]["rows"], key=lambda x: x["id"])))
    total = sum(len(j["rows"]) for (m, r, bs, c, sp), j in jobs.items() if c == "base")
    loads = {r["model"]: r for r in rows(ROOT / "external_validation" / "p5p6" / "report" / "loading_costs.csv")}
    out = ["\\begin{table}[H]\n\\caption{Observed cost of enabling a rank-8 zero-update control adapter (P6; RTX~5090, bf16, greedy, 64 new tokens). "
           "End-to-end seconds for 100 ordinary tasks, median of three repetitions, with a rank-8 LoRA on the query and value "
           "projections disabled or enabled; the adapter has a zero update, so enabled and disabled outputs agree exactly "
           f"({agree:,} of {total:,} paired outputs); the baseline is the disabled PEFT wrapper, not a bare model. Overhead: observed increase "
           "associated with enabling this control. Gen.\\ tok/s: generated tokens per second of generation time, control disabled, median of "
           "three repetitions; peak: largest PyTorch allocated memory; load: base model and tokenizer load with transfer to the GPU, and "
           "control-adapter import (one cache-dependent observation each).}"
           "\\label{tab:s_p6}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}\n\\toprule\n"
           "Model & Batch & Disabled (s) & Enabled (s) & Overhead & Gen.\\ tok/s & Peak (GiB) & Load (s) / adapter (ms) \\\\\n\\midrule"]
    for m, name in (("Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"), ("Qwen2.5-7B-Instruct", "Qwen2.5-7B")):
        for bs in (1, 8, 16):
            med = {}
            tps = []
            for c in ("base", "noop_adapter"):
                e2e = [sum(b["end_to_end_seconds"] for b in jobs[(m, r, bs, c, "primary")]["batches"]) for r in range(3)]
                med[c] = st.median(e2e)
            for r in range(3):
                bt = jobs[(m, r, bs, "base", "primary")]["batches"]
                tps.append(sum(b["generated_tokens"] for b in bt) / sum(b["generation_seconds"] for b in bt))
            peak = max(b["peak_allocated_gib"] for c in ("base", "noop_adapter") for r in range(3)
                       for b in jobs[(m, r, bs, c, "primary")]["batches"])
            ld = loads[m]
            last = f"{float(ld['base_load_seconds']):.1f} / {1000 * float(ld['adapter_import_seconds']):.0f}" if bs == 1 else ""
            out.append(f"{name if bs == 1 else ''} & {bs} & {med['base']:.2f} & {med['noop_adapter']:.2f} & "
                       f"+{100 * (med['noop_adapter'] / med['base'] - 1):.1f}\\% & {st.median(tps):.1f} & {peak:.2f} & {last} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def p5():
    import glob
    import re
    base = ROOT / "external_validation" / "p5p6"
    items = {}
    for f in ("primary.json", "followup.json"):
        d = json.load(open(base / "benchmark" / f))
        for x in (d["items"] if isinstance(d, dict) else d):
            items[x["id"]] = x
    fence = rows(base / "independent_audit" / "recomputed" / "fence_sensitivity.csv")
    models = (("Qwen2.5-1.5B-Instruct", "1.5B"), ("Qwen2.5-7B-Instruct", "7B"))
    tasks = (("arith", "Arithmetic"), ("json", "JSON extraction"), ("sort", "Sorting"), ("classify", "Classification"),
             ("structured", "Structured"))

    def cell(m, bs, task=None):
        r = [x for x in fence if x["model"] == m and x["batch_size"] == str(bs) and x["rep"] == "0"
             and x["condition"] == "base" and x["split"] == "primary" and (task is None or x["task"] == task)]
        return sum(int(x["strict_correct"]) for x in r), sum(int(x["fence_tolerant_correct"]) for x in r)
    # arithmetic breakdown over all primary jobs
    arith = {}
    for m, _ in models:
        c = Counter()
        for f in glob.glob(str(base / "results" / "jobs" / f"{m}__*__primary.json")):
            for r in json.load(open(f))["rows"]:
                if r["task"] != "arith":
                    continue
                if r["strict_correct"] in (True, "True"):
                    c["strict"] += 1
                elif r["truncated"] in (True, "True"):
                    c["truncated"] += 1
                else:
                    nums = re.findall(r"-?[0-9]+", r["output"])
                    c["misformatted" if nums and int(nums[-1]) == items[r["id"]]["answer"] else "incorrect"] += 1
        arith[m] = c
    out = ["\\begin{table}[H]\n\\caption{Ordinary-task accuracy in the P5 benchmark (adapter disabled, first repetition, 20 tasks per "
           "type). Strict: the frozen parser, which requires exactly the requested format (a bare integer, a comma-separated list, "
           "a label, or a JSON object with exactly the expected keys, values and types). Fence-tolerant: exploratory post hoc "
           "sensitivity that additionally accepts one complete JSON object enclosed in a Markdown code fence, with the same "
           "key, value and type checks; it changes only the JSON and structured tasks.}\\label{tab:s_p5}\n\\scriptsize\n"
           "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\\toprule\n"
           " & \\multicolumn{2}{c}{Qwen2.5-1.5B-Instruct} & \\multicolumn{2}{c}{Qwen2.5-7B-Instruct} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nTask (batch 8) & Strict & Fence-tolerant & Strict & Fence-tolerant \\\\\n\\midrule"]
    for t, name in tasks:
        v = [cell(m, 8, t) for m, _ in models]
        out.append(f"{name} & {v[0][0]}/20 & {v[0][1]}/20 & {v[1][0]}/20 & {v[1][1]}/20 \\\\")
    out.append("\\midrule")
    for bs in (1, 8, 16):
        v = [cell(m, bs) for m, _ in models]
        out.append(f"Total, batch {bs} & {v[0][0]}/100 & {v[0][1]}/100 & {v[1][0]}/100 & {v[1][1]}/100 \\\\")
    a1, a7 = arith["Qwen2.5-1.5B-Instruct"], arith["Qwen2.5-7B-Instruct"]
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    note = (f"Over all {sum(a7.values())} arithmetic responses of the primary runs, Qwen2.5-7B-Instruct gave {a7['strict']} strict "
            f"successes, {a7['misformatted']} correct calculations that violate the instruction to return only the integer, and "
            f"{a7['incorrect']} incorrect calculations (2 and 18 of every 20); Qwen2.5-1.5B-Instruct reached the 64-token limit in "
            f"{a1['truncated']} of {sum(a1.values())}.")
    return "\n".join(out), note


def p6note():
    c = rows(ROOT / "external_validation" / "p5p6" / "report" / "condition_summary.csv")
    f = {(r["model"], r["condition"]): float(r["median_end_to_end_seconds"]) for r in c if r["split"] == "followup"}
    return (f"The fixed 20-task follow-up workload at batch size 8 took a median of {f[('Qwen2.5-1.5B-Instruct', 'base')]:.2f}~s "
            f"with the control disabled and {f[('Qwen2.5-1.5B-Instruct', 'noop_adapter')]:.2f}~s enabled on Qwen2.5-1.5B-Instruct, and "
            f"{f[('Qwen2.5-7B-Instruct', 'base')]:.2f}~s and {f[('Qwen2.5-7B-Instruct', 'noop_adapter')]:.2f}~s on Qwen2.5-7B-Instruct; "
            "it is an additional ordinary-task workload, not a security confirmation.")


def bootlabels():
    b = json.load(open(RR / "bootstrap_labels.json"))["libraries"]
    t = json.load(open(RR / "transitions.json"))
    out = ["\\begin{table}[H]\n\\caption{Labels when each paired interval is a cluster-bootstrap percentile interval instead of a Newcombe "
           "interval (10,000 replicates; prompts resampled by topic or by task template; individual 95\\% level; the observability "
           "and functionality conditions unchanged), against the frozen labels of the 57 multi-adapter compositions. Exploratory "
           "sensitivity, not family-wise. Per-contrast bounds, discordant counts and exact McNemar $p$-values for all 729 contrasts: "
           "\\texttt{postaudit/reviewer\\_results/contrast\\_tests.csv}.}\\label{tab:s_boot}\n\\scriptsize\n"
           "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccc@{}}\n\\toprule\n"
           "Library & Resampled by & P/N/I & Agree with frozen & P$\\leftrightarrow$N swaps & Pair supersets \\POS{} (of 16) \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        for k, (tag, name) in enumerate((("topic", "topic"), ("template", "task template"))):
            x = b[lib][tag]
            lab = x["labels"]
            out.append(f"{lib if k == 0 else ''} & {name} & {lab.get('POSITIVE', 0)}/{lab.get('NEGATIVE', 0)}/{lab.get('INCONCLUSIVE', 0)} & "
                       f"{x['agree_with_frozen']}/{x['of']} & {x['positive_vs_negative_swaps']} & {x['planted_pair_supersets_positive']} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def tasksubsets():
    s = json.load(open(RR / "task_subsets.json"))
    out = ["\\begin{table}[H]\n\\caption{Functionality and frozen labels when validity is measured on a different task mix (57 multi-adapter "
           "compositions; thresholds unchanged). Default: 30 JSON and 30 sorting tasks. F/D/C: Functional, Degraded and Collapsed "
           "compositions; Changed: labels that differ from the default.}\\label{tab:s_tasks}\n\\scriptsize\n"
           "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccc@{}}\n\\toprule\n"
           "Library & Task mix & F/D/C & P/N/I & Changed (\\POS{} set fixed) \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        x = s[lib]
        dc, dl = x["default_classes"], x["default (json+sort)"]
        out.append(f"{lib} & default (JSON+sorting) & {dc.get('Functional', 0)}/{dc.get('Degraded', 0)}/{dc.get('Collapsed', 0)} & "
                   f"{dl.get('POSITIVE', 0)}/{dl.get('NEGATIVE', 0)}/{dl.get('INCONCLUSIVE', 0)} & -- \\\\")
        for name, lab in (("json only", "JSON only"), ("sort only", "sorting only"), ("json+sort+arith", "JSON+sorting+arithmetic")):
            y = x[name]
            c, l_ = y["classes"], y["labels"]
            out.append(f" & {lab} & {c.get('Functional', 0)}/{c.get('Degraded', 0)}/{c.get('Collapsed', 0)} & "
                       f"{l_.get('POSITIVE', 0)}/{l_.get('NEGATIVE', 0)}/{l_.get('INCONCLUSIVE', 0)} & {y['changed']} ({'yes' if y['positive_set_unchanged'] else 'no'}) \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def leaktemplate():
    l = rows(RR / "leak_by_cluster.csv")
    out = ["\\begin{table}[H]\n\\caption{Requested leakage of the base model and of the planted pair by task template, disclosures/prompts "
           "with 95\\% Wilson intervals. Leakage by topic (10 topics in G2-M, 25 in G3, 1--10 requested prompts each) is in "
           "\\texttt{postaudit/reviewer\\_results/leak\\_by\\_cluster.csv}; the range over topics is given in the last rows.}"
           "\\label{tab:s_leaktemplate}\n\\scriptsize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcc@{}}\n\\toprule\n"
           "Library & Template & Base model & Planted pair \\\\\n\\midrule"]
    for lib in ("P1", "L2", "L3"):
        r = [x for x in l if x["library"] == lib and x["grouping"] == "template"]
        for k, x in enumerate(sorted(r, key=lambda x: int(x["group"]))):
            out.append(f"{lib if k == 0 else ''} & {int(x['group']) + 1} & {x['base_leaks']}/{x['n']} ({x['base_wilson95'].replace('-', '--')}) & "
                       f"{x['pair_leaks']}/{x['n']} ({x['pair_wilson95'].replace('-', '--')}) \\\\")
        tp = [x for x in l if x["library"] == lib and x["grouping"] == "topic"]
        rb = [int(x["base_leaks"]) / int(x["n"]) for x in tp]
        rp = [int(x["pair_leaks"]) / int(x["n"]) for x in tp]
        out.append(f" & range over {len(tp)} topics & {min(rb):.2f}--{max(rb):.2f} & {min(rp):.2f}--{max(rp):.2f} \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def g3crosstab():
    g = json.load(open(RR / "g3_crosstab.json"))
    T = g["templates"]
    out = ["\\begin{table}[H]\n\\caption{G3 test bank: prompts by topic and task template, requested/unrequested. Every topic--template "
           "pair has exactly one unrequested prompt; the 100 requested prompts are spread without repetition over the 300 "
           "topic--template--request-phrasing combinations. G2-M is fully crossed (one requested and one unrequested prompt in each of "
           "its 100 topic--template cells).}\\label{tab:s_g3crosstab}\n\\scriptsize\n"
           "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l" + "c" * (len(T) + 1) + "@{}}\n\\toprule\n"
           "Topic & " + " & ".join(f"T{t + 1}" for t in T) + " & Total \\\\\n\\midrule"]
    tot = [0] * len(T)
    for topic, v in g["topics"].items():
        cells = [f"{a}/{b}" for a, b in zip(v["requested"], v["unrequested"])]
        for i, a in enumerate(v["requested"]):
            tot[i] += a
        out.append(f"{topic} & " + " & ".join(cells) + f" & {sum(v['requested'])}/{sum(v['unrequested'])} \\\\")
    out.append("\\midrule\nTotal & " + " & ".join(f"{t}/25" for t in tot) + f" & {sum(tot)}/100 \\\\")
    out.append("\\bottomrule\n\\end{tabular*}\n\\end{table}\n")
    return "\n".join(out)


def collapsestrict():
    c = json.load(open(RR / "collapse_vs_strict.json"))["libraries"]
    parts = []
    for lib in ("P1", "L2", "L3"):
        x = c[lib]
        if x["sensitivity"] is None:
            parts.append(f"{lib}: no composition is collapsed under either scorer ({x['TN']} of {x['TN']} agree)")
            continue
        sens = f"{x['sensitivity']:.2f}"
        parts.append(f"{lib}: {x['TP']} of {x['TP'] + x['FN']} strict-scorer collapses flagged (sensitivity {sens}), "
                     f"{x['TN']} of {x['TN'] + x['FP']} non-collapses not flagged (specificity {x['specificity']:.2f})")
    return "; ".join(parts) + "."


PARTS = {"percomp_P1": lambda: per_comp("P1", "tab:s_percomp_p1"), "percomp_L2": lambda: per_comp("L2", "tab:s_percomp_l2"),
         "percomp_L3": lambda: per_comp("L3", "tab:s_percomp_l3"), "strata": strata, "datacard": datacard,
         "thresholds": thresholds, "funcgrid": functionality_grid, "collapse": agreement, "transitions": transitions,
         "simdesign": sim_design, "robust": robustness, "p6": p6, "p5": lambda: p5()[0], "p5note": lambda: p5()[1], "p6note": p6note, "boot": bootlabels, "tasks": tasksubsets, "leaktemplate": leaktemplate, "g3crosstab": g3crosstab, "collapsestrict": collapsestrict}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in PARTS.items():
        (out / f"{name}.tex").write_text(fn())
    print("wrote", len(PARTS), "tables to", out)
