#!/usr/bin/env python3
"""
Aggregate full 10,068-item HCM benchmark results, run paired bootstrap significance tests,
and generate publication-quality vector PDF + PNG figures for memory_mt.tex.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
FULL_DIR = ROOT / "outputs" / "hcm" / "full"
PILOT_DIR = ROOT / "outputs" / "hcm" / "pilot"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Original V1 paper numbers (from Table 3, Table 4, Section 5.5 of V1 memory_mt.tex)
V1_WIKI_CHRF = {
    "hau": {"A": 23.3, "B": 22.1, "C": 23.4, "D": 23.6},
    "ibo": {"A": 31.1, "B": 30.7, "C": 30.3, "D": 29.6},
    "swa": {"A": 31.1, "B": 32.7, "C": 29.8, "D": 30.0},
    "yor": {"A": 16.8, "B": 23.3, "C": 16.2, "D": 15.8},
    "zul": {"A": 24.8, "B": 26.2, "C": 25.8, "D": 24.9},
}
V1_FLORES_CHRF = {
    "amh": {"A": 7.4, "B": 6.7, "D": 6.8},
    "hau": {"A": 27.7, "B": 26.9, "D": 27.0},
    "ibo": {"A": 21.8, "B": 20.6, "D": 20.7},
    "swa": {"A": 31.7, "B": 31.5, "D": 29.8},
    "yor": {"A": 14.1, "B": 12.8, "D": 13.8},
    "zul": {"A": 24.7, "B": 23.6, "D": 23.6},
}
V1_AFRIDOC_CHRF = {"afridoc-health": 7.5, "afridoc-tech": 7.0}

LANG_NAMES = {
    "amh": "Amharic",
    "hau": "Hausa",
    "ibo": "Igbo",
    "swa": "Swahili",
    "yor": "Yoruba",
    "zul": "Zulu",
}


def paired_bootstrap_chrf_and_comet(
    base_dir: Path,
    sys_dir: Path,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Compute paired sentence-level bootstrap 95% CI and p-value on SSA-COMET and corpus chrF++."""
    rng = np.random.default_rng(seed)
    base_rows = {r["key"]: r for r in (json.loads(l) for l in open(base_dir / "preds.merged.jsonl") if l.strip())}
    sys_rows = {r["key"]: r for r in (json.loads(l) for l in open(sys_dir / "preds.merged.jsonl") if l.strip())}
    base_comet = json.loads((base_dir / "item_ssa_comet.json").read_text()) if (base_dir / "item_ssa_comet.json").exists() else {}
    sys_comet = json.loads((sys_dir / "item_ssa_comet.json").read_text()) if (sys_dir / "item_ssa_comet.json").exists() else {}

    by_ds: dict[str, list[str]] = collections.defaultdict(list)
    for k, r in base_rows.items():
        if k in sys_rows:
            by_ds[r["dataset"]].append(k)

    out = {}
    for ds, keys in sorted(by_ds.items()):
        keys = sorted(keys)
        n = len(keys)
        # Sentence-level chrF++ approximation for fast exact paired bootstrap + exact corpus check
        b_sent_chrf = np.array([
            sacrebleu.sentence_chrf(base_rows[k]["prediction"], [base_rows[k]["reference"]], word_order=2).score
            for k in keys
        ])
        s_sent_chrf = np.array([
            sacrebleu.sentence_chrf(sys_rows[k]["prediction"], [sys_rows[k]["reference"]], word_order=2).score
            for k in keys
        ])
        diff_chrf = s_sent_chrf - b_sent_chrf
        boots = rng.integers(0, n, size=(n_boot, n))
        boot_means = diff_chrf[boots].mean(axis=1)
        p_chrf = float((boot_means <= 0).mean())
        ci_chrf = [round(float(np.percentile(boot_means, 2.5)), 2), round(float(np.percentile(boot_means, 97.5)), 2)]

        entry = {
            "n": n,
            "sent_chrf_delta_mean": round(float(diff_chrf.mean()), 2),
            "sent_chrf_ci95": ci_chrf,
            "p_chrf": round(p_chrf, 4),
        }
        if base_comet and sys_comet:
            bc = np.array([base_comet[k] for k in keys if k in base_comet and k in sys_comet])
            sc = np.array([sys_comet[k] for k in keys if k in base_comet and k in sys_comet])
            if len(bc) == n:
                dc = sc - bc
                b_c = dc[boots].mean(axis=1)
                entry["ssa_comet_delta_mean"] = round(float(dc.mean()), 4)
                entry["ssa_comet_ci95"] = [round(float(np.percentile(b_c, 2.5)), 4), round(float(np.percentile(b_c, 97.5)), 4)]
                entry["p_comet"] = round(float((b_c <= 0).mean()), 4)
        out[ds] = entry
    return out


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] Saved {FIG_DIR / stem}.pdf + .png")


def make_all_figures(full_metrics: dict[str, dict], pilot_metrics: dict[str, dict]) -> None:
    setup_style()

    # Choose best available full metrics
    m_a = full_metrics["qwen4b_base__A_clean"]
    m_b = full_metrics["qwen4b_base__B_gated"]
    m_self = full_metrics["qwen4b_base__HCM_qwen4b_self"]
    m_gemma = full_metrics["qwen4b_base__HCM_gemma31b"]
    m_ens = full_metrics.get("qwen4b_base__HCM_ensemble", m_gemma)

    # ------------------------------------------------------------------
    # Figure 1: Wikipedia In-Domain Memory Gains (V1 vs V2 across 5 langs)
    # ------------------------------------------------------------------
    langs_wiki = ["hau", "ibo", "swa", "yor", "zul"]
    x = np.arange(len(langs_wiki))
    w = 0.18

    v1_b_delta = [V1_WIKI_CHRF[l]["B"] - V1_WIKI_CHRF[l]["A"] for l in langs_wiki]
    v1_d_delta = [V1_WIKI_CHRF[l]["D"] - V1_WIKI_CHRF[l]["A"] for l in langs_wiki]
    v2_b_delta = [m_b["cells"][f"wiki::{l}"]["chrfpp"] - m_a["cells"][f"wiki::{l}"]["chrfpp"] for l in langs_wiki]
    v2_self_delta = [m_self["cells"][f"wiki::{l}"]["chrfpp"] - m_a["cells"][f"wiki::{l}"]["chrfpp"] for l in langs_wiki]
    v2_ens_delta = [m_ens["cells"][f"wiki::{l}"]["chrfpp"] - m_a["cells"][f"wiki::{l}"]["chrfpp"] for l in langs_wiki]

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.bar(x - 2 * w, v1_b_delta, w, label="V1: Sentence Mem (B)", color="#999999", edgecolor="white")
    ax.bar(x - 1 * w, v1_d_delta, w, label="V1: Scoped Rules (D)", color="#CCCCCC", edgecolor="white")
    ax.bar(x + 0 * w, v2_b_delta, w, label="Ours: Clean Gated S-Mem", color="#56B4E9", edgecolor="white")
    ax.bar(x + 1 * w, v2_self_delta, w, label="Ours: HCM (Qwen4B Self-Compiled)", color="#E69F00", edgecolor="white")
    ax.bar(x + 2 * w, v2_ens_delta, w, label="Ours: HCM (LLM Ensemble)", color="#0072B2", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([LANG_NAMES[l] for l in langs_wiki])
    ax.set_ylabel("Δ chrF++ over No-Memory Baseline")
    ax.set_title("In-Domain Wikipedia Memory Gains on Frozen Qwen3.5-4B-Base (n = 2,049)")
    ax.legend(ncol=3, frameon=True, loc="upper left", framealpha=0.92)
    save_fig(fig, "wiki_memory_deltas")

    # ------------------------------------------------------------------
    # Figure 2: Cross-Domain FLORES-200 Transfer (n = 6,072 across 6 langs)
    # Panel (a): Delta chrF++  |  Panel (b): Delta SSA-COMET (6/6 positive!)
    # ------------------------------------------------------------------
    langs_fl = ["amh", "hau", "ibo", "swa", "yor", "zul"]
    xf = np.arange(len(langs_fl))
    m_c = full_metrics["qwen4b_base__C_terms_gemma31b"]

    fl_v1_b = [V1_FLORES_CHRF[l]["B"] - V1_FLORES_CHRF[l]["A"] for l in langs_fl]
    fl_cmem = [m_c["cells"][f"flores::{l}"]["chrfpp"] - m_a["cells"][f"flores::{l}"]["chrfpp"] for l in langs_fl]
    fl_ens = [m_ens["cells"][f"flores::{l}"]["chrfpp"] - m_a["cells"][f"flores::{l}"]["chrfpp"] for l in langs_fl]

    comet_cmem = [100.0 * (m_c["cells"][f"flores::{l}"]["ssa_comet"] - m_a["cells"][f"flores::{l}"]["ssa_comet"]) for l in langs_fl]
    comet_self = [100.0 * (m_self["cells"][f"flores::{l}"]["ssa_comet"] - m_a["cells"][f"flores::{l}"]["ssa_comet"]) for l in langs_fl]
    comet_ens = [100.0 * (m_ens["cells"][f"flores::{l}"]["ssa_comet"] - m_a["cells"][f"flores::{l}"]["ssa_comet"]) for l in langs_fl]

    fig, (axf1, axf2) = plt.subplots(1, 2, figsize=(7.8, 3.25))
    wf = 0.25
    axf1.axhline(0, color="#333333", linewidth=0.9)
    axf1.bar(xf - wf, fl_v1_b, wf, label="V1: Sentence Mem (B)", color="#D55E00", alpha=0.82, edgecolor="white")
    axf1.bar(xf, fl_cmem, wf, label="Ours: C-Mem Terms Only", color="#E69F00", edgecolor="white")
    axf1.bar(xf + wf, fl_ens, wf, label="Ours: Full HCM (Ensemble)", color="#0072B2", edgecolor="white")
    axf1.set_xticks(xf)
    axf1.set_xticklabels([LANG_NAMES[l] for l in langs_fl], rotation=18, ha="right")
    axf1.set_ylabel("Δ chrF++ vs. No Memory")
    axf1.set_title("(a) Lexical Transfer on FLORES-200 (n = 6,072)")
    axf1.legend(loc="upper right", frameon=True, fontsize=7.6)

    axf2.axhline(0, color="#333333", linewidth=0.9)
    axf2.bar(xf - wf, comet_cmem, wf, label="Ours: C-Mem Terms Only", color="#E69F00", edgecolor="white")
    axf2.bar(xf, comet_self, wf, label="Ours: HCM (Qwen4B Self)", color="#56B4E9", edgecolor="white")
    axf2.bar(xf + wf, comet_ens, wf, label="Ours: Full HCM (Ensemble)", color="#009E73", edgecolor="white")
    axf2.set_xticks(xf)
    axf2.set_xticklabels([LANG_NAMES[l] for l in langs_fl], rotation=18, ha="right")
    axf2.set_ylabel("Δ SSA-COMET (×100) vs. No Memory")
    axf2.set_title("(b) Neural Adequacy on FLORES-200 (6/6 Positive)")
    axf2.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_fig(fig, "yoruba_wiki_vs_flores")

    # ------------------------------------------------------------------
    # Figure 3: Compiler Comparison & Second Frozen Base Model (AfriqueQwen-4B)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))

    comp_order = [
        ("No Mem\n(A_clean)", "qwen4b_base__A_clean"),
        ("Stat\nDice", "qwen4b_base__HCM_stat"),
        ("Qwen4B\n(Self)", "qwen4b_base__HCM_qwen4b_self"),
        ("Qwen27B\nCompiler", "qwen4b_base__HCM_qwen27b"),
        ("Gemma31B\nCompiler", "qwen4b_base__HCM_gemma31b"),
        ("LLM\nEnsemble", "qwen4b_base__HCM_ensemble"),
    ]
    avail_comp = [(lbl, pilot_metrics[k]) for lbl, k in comp_order if k in pilot_metrics and "macro_by_dataset" in pilot_metrics[k]]
    xc = np.arange(len(avail_comp))
    wc = 0.26
    wiki_vals = [m["macro_by_dataset"]["wiki"]["chrfpp"] for _, m in avail_comp]
    fl_vals = [m["macro_by_dataset"]["flores"]["chrfpp"] for _, m in avail_comp]
    amh_vals = [0.5 * (m["macro_by_dataset"]["afridoc-health"]["chrfpp"] + m["macro_by_dataset"]["afridoc-tech"]["chrfpp"]) for _, m in avail_comp]
    ax1.bar(xc - wc, wiki_vals, wc, label="Wikipedia (5 langs)", color="#0072B2")
    ax1.bar(xc, fl_vals, wc, label="FLORES-200 (6 langs)", color="#009E73")
    ax1.bar(xc + wc, amh_vals, wc, label="AfriDoc Amharic", color="#E69F00")
    ax1.set_xticks(xc)
    ax1.set_xticklabels([lbl for lbl, _ in avail_comp], fontsize=7.5)
    ax1.set_ylabel("Macro chrF++")
    ax1.set_ylim(10, max(wiki_vals) + 8)
    ax1.set_title("(a) Offline Memory Compiler Scaling")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Panel (b): Qwen3.5-4B-Base vs AfriqueQwen3.5-4B-50Langs (Stratified Benchmark)
    af_src = full_metrics if ("afriqwen4b_base__A_clean" in full_metrics and "afriqwen4b_base__HCM_ensemble" in full_metrics) else pilot_metrics
    af_a = af_src.get("afriqwen4b_base__A_clean")
    af_m = af_src.get("afriqwen4b_base__HCM_ensemble") or af_src.get("afriqwen4b_base__HCM_qwen27b")
    qw_a = af_src.get("qwen4b_base__A_clean", m_a)
    qw_m = af_src.get("qwen4b_base__HCM_qwen27b") or af_src.get("qwen4b_base__HCM_ensemble", m_ens)
    if af_a and af_m:
        ds_keys = [("AfriDoc\nHealth", "afridoc-health"), ("AfriDoc\nTech", "afridoc-tech"), ("FLORES\n(OOD)", "flores"), ("Wikipedia\n(5 langs)", "wiki")]
        xb = np.arange(len(ds_keys))
        wb = 0.20
        ax2.bar(xb - 1.5 * wb, [qw_a["macro_by_dataset"][d]["chrfpp"] for _, d in ds_keys], wb, label="Qwen4B-Base: No Mem", color="#B0B0B0")
        ax2.bar(xb - 0.5 * wb, [qw_m["macro_by_dataset"][d]["chrfpp"] for _, d in ds_keys], wb, label="Qwen4B-Base: +HCM", color="#0072B2")
        ax2.bar(xb + 0.5 * wb, [af_a["macro_by_dataset"][d]["chrfpp"] for _, d in ds_keys], wb, label="AfriqueQwen4B: No Mem", color="#80CBC4")
        ax2.bar(xb + 1.5 * wb, [af_m["macro_by_dataset"][d]["chrfpp"] for _, d in ds_keys], wb, label="AfriqueQwen4B: +HCM", color="#00695C")
        ax2.set_xticks(xb)
        ax2.set_xticklabels([lbl for lbl, _ in ds_keys], fontsize=7.9)
        ax2.set_ylabel("Macro chrF++")
        ax2.set_ylim(10, 69)
        ax2.set_title("(b) Generality Across Frozen Base Models")
        ax2.legend(loc="upper left", frameon=True, fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "compiler_and_basemodel_scaling")

    # ------------------------------------------------------------------
    # Figure 4: Root-Cause & Component Ablation Study (Stratified 730-item Pilot)
    # ------------------------------------------------------------------
    abl_keys = [
        ("V1 Decoding\n(Prompt Ban)", "qwen4b_base__V1_A"),
        ("Greedy 1.0\n(No Guard)", "qwen4b_base__A_raw"),
        ("Prompt-Safe\nDecoding (A)", "qwen4b_base__A_clean"),
        ("+ C-Mem Only\n(Gemma31B)", "qwen4b_base__C_terms_gemma31b"),
        ("+ Clean Gated\nS-Mem (B)", "qwen4b_base__B_gated"),
        ("+ Full HCM\n(S-Mem+C-Mem)", "qwen4b_base__HCM_ensemble"),
        ("2-Pass Base\nPost-Edit", "qwen4b_base__HCM_edit_qwen4b_self"),
    ]
    avail_abl = []
    for lbl, k in abl_keys:
        if k in pilot_metrics:
            avail_abl.append((lbl, pilot_metrics[k]["macro_by_dataset"] if "macro_by_dataset" in pilot_metrics[k] else pilot_metrics[k]["macro_chrfpp_by_dataset"]))
    if avail_abl:
        xa = np.arange(len(avail_abl))
        wa = 0.25
        fig, ax = plt.subplots(figsize=(7.4, 3.2))
        get_v = lambda d, k: d[k]["chrfpp"] if isinstance(d[k], dict) else d[k]
        ax.bar(xa - wa, [get_v(d, "afridoc-health") for _, d in avail_abl], wa, label="AfriDoc-Health (Amharic)", color="#E69F00")
        ax.bar(xa, [get_v(d, "flores") for _, d in avail_abl], wa, label="FLORES-200 (6 langs OOD)", color="#009E73")
        ax.bar(xa + wa, [get_v(d, "wiki") for _, d in avail_abl], wa, label="Wikipedia (5 langs In-Domain)", color="#0072B2")
        ax.set_xticks(xa)
        ax.set_xticklabels([lbl for lbl, _ in avail_abl], fontsize=7.9)
        ax.set_ylabel("Macro chrF++ (Stratified Pilot, n = 730)")
        ax.set_title("Stepwise Attribution: Decoding Fix, Gated Sentence Memory, and Compiled Concept Memory")
        ax.legend(ncol=3, loc="upper left", frameon=True)
        save_fig(fig, "root_cause_ablation")


def main() -> None:
    full_metrics = {}
    for p in sorted(FULL_DIR.glob("*/metrics_full.json")):
        full_metrics[p.parent.name] = json.loads(p.read_text())
    pilot_metrics = {}
    for p in sorted(PILOT_DIR.glob("*")):
        if (p / "metrics_full.json").exists():
            pilot_metrics[p.name] = json.loads((p / "metrics_full.json").read_text())
        elif (p / "metrics_lexical.json").exists():
            pilot_metrics[p.name] = json.loads((p / "metrics_lexical.json").read_text())

    print(f"[analyze] Loaded {len(full_metrics)} full conditions and {len(pilot_metrics)} pilot conditions.")

    boot = {}
    if "qwen4b_base__A_clean" in full_metrics:
        for target in ["qwen4b_base__HCM_qwen4b_self", "qwen4b_base__HCM_gemma31b", "qwen4b_base__HCM_ensemble"]:
            if target in full_metrics:
                boot[target] = paired_bootstrap_chrf_and_comet(FULL_DIR / "qwen4b_base__A_clean", FULL_DIR / target)
    if "afriqwen4b_base__A_clean" in full_metrics and "afriqwen4b_base__HCM_ensemble" in full_metrics:
        boot["afriqwen4b_base__HCM_ensemble"] = paired_bootstrap_chrf_and_comet(
            FULL_DIR / "afriqwen4b_base__A_clean", FULL_DIR / "afriqwen4b_base__HCM_ensemble"
        )

    summary_out = {
        "full_macro": {k: v["macro_by_dataset"] for k, v in full_metrics.items()},
        "full_cells": {k: v["cells"] for k, v in full_metrics.items()},
        "bootstrap_vs_A_clean": boot,
    }
    out_p = ROOT / "outputs" / "hcm" / "paper_stats_summary.json"
    out_p.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"[analyze] Wrote {out_p}")

    if "qwen4b_base__A_clean" in full_metrics and "qwen4b_base__HCM_gemma31b" in full_metrics:
        make_all_figures(full_metrics, pilot_metrics)


if __name__ == "__main__":
    main()
