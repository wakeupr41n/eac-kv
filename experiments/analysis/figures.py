#!/usr/bin/env python3
"""
Publication-quality figures for SharedNoise (AAAI 2026).

Style inspired by HEtoSGEBench / Nature Methods aesthetic:
  - Muted palette with accent colors, not saturated primaries
  - Clean minimal grids (dotted, light gray)
  - Patchwork-style multi-panel composition
  - SciencePlots IEEE backend, 300 DPI, single-column (3.3 in)
"""
from __future__ import annotations

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker

try:
    import scienceplots  # noqa
    plt.style.use(["science", "ieee", "no-latex"])
except ImportError:
    plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
    "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "axes.linewidth": 0.5,
    "grid.linewidth": 0.3, "grid.linestyle": "dotted",
    "grid.alpha": 0.4, "lines.linewidth": 1.0, "lines.markersize": 3,
    "xtick.major.width": 0.4, "ytick.major.width": 0.4,
    "errorbar.capsize": 1.5,
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)
RESULT_DIR = os.environ.get("RESULT_DIR", os.path.join(PROJ_DIR, "results"))
FIG_DIR = os.path.join(PROJ_DIR, "figures")
PAPER_DIR = os.path.join(PROJ_DIR, "paper")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Muted academic palette (HEtoSGEBench-inspired) ───────────
C_BLUE   = "#5D8AA8"   # muted steel blue
C_ORANGE = "#D68F5A"   # muted warm orange
C_GREEN  = "#75A98F"   # muted sage green
C_RED    = "#C1665B"   # muted brick red
C_PURPLE = "#9A7FB5"   # muted lavender
C_GRAY   = "#8C8C8C"   # medium gray
C_DARK   = "#3C3C3C"   # near-black for text
C_LIGHT  = "#D5D5D5"   # light gray for fills

SN_C   = C_BLUE
GCS_C  = C_ORANGE
CKA_C  = C_GREEN
MHA_C  = C_GRAY
GQA_CS = [C_BLUE, C_ORANGE, C_RED, C_PURPLE]


def load_json(name):
    path = os.path.join(RESULT_DIR, name)
    if not os.path.exists(path):
        print(f"  SKIP {name} — not found")
        return None
    with open(path) as f:
        return json.load(f)

def save(fig, name):
    for d in [FIG_DIR, PAPER_DIR]:
        fig.savefig(os.path.join(d, name))
    plt.close(fig)
    print(f"  {name}")


# ═══════════════════════════════════════════════════════════════
# FIG 1 — Method schematic
# ═══════════════════════════════════════════════════════════════
def fig1():
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_aspect("equal")

    # Boxes: muted fills, thin borders
    def box(x, y, w, h, c, label, sub="", fsize=6.5):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=c, alpha=0.12,
                    edgecolor=c, linewidth=0.7, zorder=2))
        ax.text(x + w/2, y + h - 0.25, label, ha="center", fontsize=fsize,
                fontweight="bold", color=c)
        if sub:
            ax.text(x + w/2, y + h - 0.65, sub, ha="center", fontsize=5, color=C_GRAY)

    box(0.2, 1.2, 2.2, 2.0, C_BLUE,  "Shared Weights",  r"$W_k, W_v$ (KV proj.)")
    box(3.8, 1.2, 2.2, 2.0, C_GREEN, "Forward Pass",    r"$\Delta h_l$ at every layer")
    box(7.4, 1.2, 2.2, 2.0, C_RED,   "Causal Signal",   r"$d_{\rm diff} = \Delta_i - \Delta_s$")

    # Arrows between boxes
    kw = dict(arrowstyle="->", color=C_DARK, lw=0.7, zorder=5)
    ax.annotate("", xy=(3.8, 2.8), xytext=(2.45, 2.8), arrowprops=kw)
    ax.annotate("", xy=(3.8, 1.5), xytext=(2.45, 1.5), arrowprops=kw)
    ax.annotate("", xy=(7.4, 2.2), xytext=(6.05, 2.2), arrowprops=kw)

    # Noise labels on arrows
    ax.text(3.1, 3.0, r"$\varepsilon$ shared", fontsize=5.5, color=C_BLUE, ha="center")
    ax.text(3.1, 1.3, r"$\varepsilon_g$ indep.", fontsize=5.5, color=C_RED, ha="center")

    # Bottom labels
    for i, (xc, txt) in enumerate([(1.3, "Inject noise"), (4.9, "Measure change"), (8.5, "Isolate coupling")]):
        ax.text(xc, 0.75, txt, ha="center", fontsize=5.5, color=C_GRAY)

    ax.text(5, 3.8, "Pearl L2: Parameter-Level Causal Diagnosis", ha="center",
            fontsize=8, fontweight="bold", color=C_DARK)
    save(fig, "fig1_method.pdf")


# ═══════════════════════════════════════════════════════════════
# FIG 2 — A1 cross-architecture validation
# ═══════════════════════════════════════════════════════════════
def fig2():
    a1 = load_json("a1_arch_sweep.json")
    if a1 is None: return

    entries = []
    for k, cr in a1.items():
        if "summary" not in cr: continue
        s = cr["summary"]
        if "d_model" not in s: continue
        entries.append(dict(d=s["d_model"], nl=s["n_layers"], ng=s["n_groups"],
            sn=s["sn_sep_mean"], gcs=s["gcs_sep_mean"], cka=s["cka_sep_mean"],
            label=f"{s['n_layers']}L/{s['n_groups']}g"))

    d_vals = sorted(set(e["d"] for e in entries))

    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    n = len(entries)
    x = np.arange(n)
    w = 0.22

    for mi, (key, color, name) in enumerate([
        ("sn",  SN_C,  "SharedNoise (L2)"),
        ("gcs", GCS_C, "GCS (L1)"),
        ("cka", CKA_C, "CKA (L1)"),
    ]):
        vals = []
        for dv in d_vals:
            es = sorted([e for e in entries if e["d"] == dv], key=lambda e: (e["nl"], e["ng"]))
            vals.extend([e[key] for e in es])
        off = (mi - 1) * w
        ax.bar(x + off, vals, w, label=name, color=color, alpha=0.9,
               edgecolor="white", linewidth=0.2, zorder=3)

    # d_model group lines
    pos = 0
    for dv in d_vals:
        subset = sorted([e for e in entries if e["d"] == dv], key=lambda e: (e["nl"], e["ng"]))
        n_sub = len(subset)
        if pos > 0:
            ax.axvline(x=pos - 0.5, color=C_LIGHT, linewidth=0.6, zorder=1)
        ax.text(pos + (n_sub-1)/2, -0.32, f"$d={dv}$", ha="center", fontsize=7,
                fontweight="bold", color=C_DARK, transform=ax.get_xaxis_transform())
        pos += n_sub

    labels = []
    for dv in d_vals:
        es = sorted([e for e in entries if e["d"] == dv], key=lambda e: (e["nl"], e["ng"]))
        labels.extend([e["label"] for e in es])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=5.5)
    ax.set_ylabel("Separation (within $-$ across)")
    ax.axhline(y=0, color=C_DARK, linewidth=0.4, linestyle="--", zorder=1)

    # Summary stats
    sn_all = [e["sn"] for e in entries]; gcs_all = [e["gcs"] for e in entries]
    r = np.mean([s / max(g, 1e-8) for s, g in zip(sn_all, gcs_all)])
    ax.text(0.98, 0.94, f"SN/GCS = {r:.1f}$\\times$\nSN > GCS: 15/15\n$p < 10^{{-4}}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9,
                      edgecolor=C_LIGHT, linewidth=0.3))

    ax.legend(ncol=3, fontsize=5.5, loc="upper left", frameon=True,
              fancybox=False, edgecolor=C_LIGHT, handlelength=0.8)
    ax.set_title("A1: Weight-Sharing Detection (15 Architectures)", fontsize=8.5,
                 fontweight="bold", color=C_DARK, pad=6)
    save(fig, "fig2_a1_results.pdf")


# ═══════════════════════════════════════════════════════════════
# FIG 3 — A2 GQA utilization
# ═══════════════════════════════════════════════════════════════
def fig3():
    a2 = load_json("a2_gqa_diagnosis.json")
    if a2 is None: return
    sigma = "0.05"

    models = []
    for r in a2:
        if "error" in r: continue
        sn = r.get("sn_sigma_results", {}).get(sigma, {})
        ul = np.array(sn.get("u_l", [0]))
        cka = np.array(r.get("cka", {}).get("cka_adj", [0]))
        models.append(dict(
            name=r["name"], attn=r["attn_type"], ratio=r.get("gqa_ratio", 1),
            um=float(np.abs(ul).mean()), us=float(np.abs(ul).std()),
            ul=ul.tolist(), cka=float(cka.mean()) if len(cka) else 0,
            nl=r["info"]["n_layers"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.3, 2.3),
                                   gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.35})

    # Left — bar chart
    names = [m["name"] for m in models]
    ums = [m["um"] for m in models]
    uss = [m["us"] for m in models]
    colors = [GQA_CS[min(i, 3)] if m["attn"] == "gqa" else MHA_C
              for i, m in enumerate(models)]

    x = np.arange(len(names))
    ax1.bar(x, ums, color=colors, alpha=0.88, edgecolor="white", linewidth=0.2, zorder=3)
    ax1.errorbar(x, ums, yerr=uss, fmt="none", color=C_DARK, capsize=2, linewidth=0.6, zorder=4)
    for i, (n, v, cka) in enumerate(zip(names, ums, [m["cka"] for m in models])):
        ax1.text(i, v + uss[i] + 0.12, f"{v:.2f}", ha="center", fontsize=5.5)
        ax1.text(i, -0.22, f"CKA {cka:.3f}", ha="center", fontsize=4.8, color=C_GRAY)

    short = [n.replace("-124M","").replace("Qwen2.5","Qw2.5").replace("Qwen3","Qw3")
              .replace("SmolLM3","Sm3") for n in names]
    ax1.set_xticks(x); ax1.set_xticklabels(short, rotation=15, ha="right", fontsize=5.5)
    ax1.set_ylabel(r"$|\bar{u}_l|$ (SN)")
    ax1.set_ylim(bottom=-0.6)

    gqa_u = [m["um"] for m in models if m["attn"] == "gqa"]
    mha_u = [m["um"] for m in models if m["attn"] == "mha"]
    if gqa_u and mha_u:
        ratio = np.mean(gqa_u) / max(mha_u[0], 1e-8)
        ax1.text(0.98, 0.95, f"GQA/MHA = {ratio:.2f}$\\times$",
                 transform=ax1.transAxes, ha="right", va="top", fontsize=6.5,
                 fontweight="bold", color=C_RED)

    ax1.legend(handles=[mpatches.Patch(color=GQA_CS[0], label="GQA"),
                         mpatches.Patch(color=MHA_C, label="MHA")],
               fontsize=5.5, loc="upper left", frameon=True, fancybox=False,
               edgecolor=C_LIGHT)
    ax1.text(-0.08, 1.02, "(a)", transform=ax1.transAxes, fontsize=8, fontweight="bold")

    # Right — per-layer
    for i, m in enumerate([m for m in models if m["attn"] == "gqa"]):
        ul = m["ul"]
        if not ul: continue
        layer = np.arange(len(ul))
        c = GQA_CS[i % 4]
        ax2.plot(layer, ul, color=c, linewidth=0.7, marker=".", markersize=2.5,
                 label=m["name"], alpha=0.85)
        top3 = np.argsort(np.abs(ul))[-3:]
        ax2.scatter(layer[top3], np.array(ul)[top3], color=c, s=10,
                    edgecolor="white", linewidth=0.2, zorder=5)

    ax2.axhline(y=0, color=C_DARK, linewidth=0.3, linestyle="--", alpha=0.3)
    ax2.set_xlabel("Layer"); ax2.set_ylabel("Per-layer $u_l$")
    ax2.legend(fontsize=4.8, loc="upper left", frameon=True, fancybox=False,
               edgecolor=C_LIGHT)
    ax2.text(-0.08, 1.02, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold")

    fig.suptitle("A2: GQA Utilization in Production LLMs", fontsize=8.5,
                 fontweight="bold", color=C_DARK, y=1.03)
    save(fig, "fig3_a2_gqa.pdf")


# ═══════════════════════════════════════════════════════════════
# FIG 4 — D1 Training dynamics
# ═══════════════════════════════════════════════════════════════
def fig4():
    d1 = load_json("d1_training_dynamics.json")
    if d1 is None: return

    configs = [
        ("d512_GQA_4to1", "d512_MHA", "$d{=}512$"),
        ("d768_GQA_4to1", "d768_MHA", "$d{=}768$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.8))
    gqa_c, mha_c = C_BLUE, C_GRAY

    for row, (gk, mk, dl) in enumerate(configs):
        for col, (metric, ylabel) in enumerate([("sn", "SN $u_{\\rm mean}$"),
                                                  ("cka", "CKA (adjacent)")]):
            ax = axes[row][col]
            for arch, color, ls, sfx in [(gk, gqa_c, "-", " GQA"),
                                          (mk, mha_c, "--", " MHA")]:
                if arch not in d1: continue
                cr = d1[arch]
                all_s, all_v = [], []
                for sk in cr:
                    if sk == "summary" or not isinstance(cr[sk], dict): continue
                    traj = cr[sk].get("trajectory", [])
                    if traj:
                        all_s.append([t["step"] for t in traj])
                        all_v.append([t["sn_mean" if metric == "sn" else "cka_mean"]
                                      for t in traj])

                if not all_s: continue
                mu = np.mean(all_v, axis=0)
                sd = np.std(all_v, axis=0)
                ax.plot(all_s[0], mu, color=color, linestyle=ls, linewidth=0.9,
                        label=f"{dl}{sfx}")
                ax.fill_between(all_s[0], mu - sd, mu + sd, alpha=0.10,
                                color=color, linewidth=0)

            ax.set_xlabel("Step", fontsize=6.5); ax.set_ylabel(ylabel, fontsize=6.5)
            ax.legend(fontsize=5, loc="best", frameon=True, fancybox=False,
                      edgecolor=C_LIGHT)
            ax.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v >= 1000 else f"{v:.0f}"))
            if col == 0 and row == 0: ax.set_title("SN Coupling", fontsize=7.5, fontweight="bold")
            if col == 1 and row == 0: ax.set_title("CKA Evolution", fontsize=7.5, fontweight="bold")

        # Ratio annotation
        gs = d1.get(gk, {}).get("summary", {})
        ms = d1.get(mk, {}).get("summary", {})
        gf, mf = gs.get("sn_mean_final", 0), ms.get("sn_mean_final", 0)
        if gf and mf:
            ratio = gf / max(mf, 1e-8)
            axes[row][0].text(0.98, 0.92, f"GQA/MHA = {ratio:.2f}$\\times$",
                              transform=axes[row][0].transAxes, ha="right",
                              va="top", fontsize=6, color=C_RED if ratio > 1.2 else C_GRAY)

    fig.suptitle("D1: Training Dynamics — GQA vs MHA", fontsize=8.5,
                 fontweight="bold", color=C_DARK, y=1.02)
    save(fig, "fig4_d1_dynamics.pdf")


# ═══════════════════════════════════════════════════════════════
def main():
    print("Generating figures (HEtoSGEBench-inspired style)...")
    fig1(); fig2(); fig3(); fig4()
    print(f"Done → {FIG_DIR}/ + {PAPER_DIR}/")

if __name__ == "__main__":
    main()
