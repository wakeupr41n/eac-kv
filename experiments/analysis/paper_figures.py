#!/usr/bin/env python3
"""Generate paper-ready EAC summary figures from reproducible JSON tables."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "late_reasoning_mpl"))

import matplotlib.pyplot as plt


def _load(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _label(row: dict[str, Any]) -> str:
    model = str(row.get("model", ""))
    seq = row.get("seq_len")
    short = model.replace("Qwen", "Q").replace("SmolLM", "S").replace("-Instruct", "")
    return f"{short}\n{seq}"


def _plot_panel(ax, rows: list[dict[str, Any]], *, title: str, color: str) -> None:
    labels = [_label(row) for row in rows]
    gains = [100.0 * float(row.get("mean_relative_gain", 0.0)) for row in rows]
    wins = [f"{row.get('eac_wins', 0)}/{row.get('n_groups', 0)}" for row in rows]
    bars = ax.bar(range(len(rows)), gains, color=color, edgecolor="#222222", linewidth=0.6)
    ax.axhline(20.0, color="#8a8a8a", linestyle="--", linewidth=0.9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(90.0, max(gains, default=0.0) + 12.0))
    ax.set_ylabel("Relative degradation reduction (%)", fontsize=8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for bar, gain, win in zip(bars, gains, wins):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            gain + 2.0,
            win,
            ha="center",
            va="bottom",
            fontsize=7,
            color="#222222",
        )


def build_figure(headwise_json: str, rank_json: str, output: str) -> None:
    headwise = _load(headwise_json)["aggregate"]["by_model_seq"]
    rank = _load(rank_json)["aggregate"]["by_model_seq"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    _plot_panel(axes[0], headwise, title="Head-wise KV capacity", color="#3f7f93")
    _plot_panel(axes[1], rank, title="Activation-PCA rank capacity", color="#b06b35")
    fig.suptitle("EAC policy gains at matched KV savings", fontsize=11, fontweight="bold")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headwise-json", default="results/redesign_gpu/headwise/headwise_eac_main_table_with32.json")
    parser.add_argument("--rank-json", default="results/redesign_gpu/care_proxy/care_proxy_activation_pca_rank_main_table.json")
    parser.add_argument("--output", default="paper/fig_eac_policy_gains.pdf")
    args = parser.parse_args()
    build_figure(args.headwise_json, args.rank_json, args.output)
    print(json.dumps({"output": args.output}, indent=2))


if __name__ == "__main__":
    main()
