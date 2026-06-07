"""Visualization for MPLR experiments.

Generates:
    - Particle similarity heatmap (RQ2)
    - Accuracy vs FLOPs Pareto frontier (RQ1, RQ4)
    - Particle diversity over training (RQ2)
    - Ablation bar chart (RQ5)
    - K-sweep accuracy curve (RQ4)
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional

# Defer matplotlib import — not needed for training
_MPL_AVAILABLE = False


def _ensure_matplotlib():
    global _MPL_AVAILABLE
    if not _MPL_AVAILABLE:
        import matplotlib
        matplotlib.use('Agg')  # non-interactive
        import matplotlib.pyplot as plt
        _MPL_AVAILABLE = True
        return plt
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# RQ1: Pareto frontier
# ---------------------------------------------------------------------------

def plot_pareto_frontier(results_path: str = "results/rq1_results.json",
                         output_path: str = "results/rq1_pareto.png"):
    """Plot accuracy vs FLOPs Pareto frontier for all baselines."""
    plt = _ensure_matplotlib()

    with open(results_path) as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {'mplr': '#2196F3', 'huginn': '#FF9800', 'ensemble': '#4CAF50'}
    markers = {'mplr': 'o', 'huginn': 's', 'ensemble': '^'}
    labels = {'mplr': 'MPLR (K=4)', 'huginn': 'Huginn (single-state)',
              'ensemble': 'Huginn-Ensemble (K=4 indep)'}

    for name in ['mplr', 'huginn', 'ensemble']:
        if name not in data:
            continue
        points = [(data[name][str(T)]['gflops'],
                   data[name][str(T)]['accuracy'] * 100)
                  for T in [4, 8, 16, 32] if str(T) in data[name]]
        if not points:
            continue
        xs, ys = zip(*sorted(points))
        ax.plot(xs, ys, marker=markers[name], color=colors[name],
                label=labels.get(name, name), linewidth=2, markersize=8)

    ax.set_xlabel('Inference FLOPs (GFLOPs)', fontsize=12)
    ax.set_ylabel('Token Accuracy (%)', fontsize=12)
    ax.set_title('RQ1: Accuracy vs Compute — MPLR vs Baselines', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    Path(output_path).parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Pareto plot saved to {output_path}")


# ---------------------------------------------------------------------------
# RQ2: Diversity over training
# ---------------------------------------------------------------------------

def plot_diversity_curves(log_dir: str = "logs",
                          output_path: str = "results/rq2_diversity.png"):
    """Plot particle cosine similarity over training for different lambda_div."""
    plt = _ensure_matplotlib()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336']
    lambda_vals = [0.0, 0.01, 0.1, 1.0]

    for i, lam in enumerate(lambda_vals):
        path = Path(log_dir) / f"rq2_diversity_lambda_{lam}.json"
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        steps = data.get('step', [])
        cos_sim = data.get('cos_sim', [])

        if steps and cos_sim:
            ax1.plot(steps, cos_sim, color=colors[i],
                     label=f'λ={lam}', linewidth=1.5)

            # Summary in bar chart
            ax2.bar(i, cos_sim[-1], color=colors[i], alpha=0.7,
                    label=f'λ={lam}' if i == 0 else "")

    ax1.set_xlabel('Training Step', fontsize=11)
    ax1.set_ylabel('Particle Cosine Similarity', fontsize=11)
    ax1.set_title('Particle Diversity Over Training', fontsize=13)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5,
                label='collapse threshold')

    ax2.set_xlabel('λ_div', fontsize=11)
    ax2.set_ylabel('Final Cosine Similarity', fontsize=11)
    ax2.set_title('Final Diversity vs λ_div', fontsize=13)
    ax2.set_xticks(range(len(lambda_vals)))
    ax2.set_xticklabels([str(x) for x in lambda_vals])
    ax2.grid(True, alpha=0.3)

    Path(output_path).parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Diversity plot saved to {output_path}")


# ---------------------------------------------------------------------------
# RQ3: Particle specialization
# ---------------------------------------------------------------------------

def plot_particle_specialization(results_path: str = "results/rq3_results.json",
                                  output_path: str = "results/rq3_specialization.png"):
    """Plot per-particle distinctiveness scores."""
    plt = _ensure_matplotlib()

    with open(results_path) as f:
        data = json.load(f)

    distinctiveness = data.get('particle_distinctiveness', [])
    variance = data.get('particle_variance', [])

    if not distinctiveness:
        print("No specialization data to plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    K = len(distinctiveness)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, K))

    ax1.bar(range(K), distinctiveness, color=colors)
    ax1.set_xlabel('Particle Index', fontsize=11)
    ax1.set_ylabel('Distinctiveness (1 - cos_sim)', fontsize=11)
    ax1.set_title('Particle Distinctiveness Scores', fontsize=13)
    ax1.set_xticks(range(K))
    ax1.grid(True, alpha=0.3)

    if variance:
        ax2.bar(range(K), variance, color=colors)
        ax2.set_xlabel('Particle Index', fontsize=11)
        ax2.set_ylabel('State Variance (cross-sample)', fontsize=11)
        ax2.set_title('Particle State Variance', fontsize=13)
        ax2.set_xticks(range(K))
        ax2.grid(True, alpha=0.3)

    fig.suptitle('RQ3: Particle Functional Specialization', fontsize=14)
    Path(output_path).parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Specialization plot saved to {output_path}")


# ---------------------------------------------------------------------------
# RQ4: K-sweep
# ---------------------------------------------------------------------------

def plot_k_sweep(results_path: str = "results/rq4_results.json",
                 output_path: str = "results/rq4_k_sweep.png"):
    """Plot accuracy and FLOPs vs K."""
    plt = _ensure_matplotlib()

    with open(results_path) as f:
        data = json.load(f)

    k_results = data.get('k_results', {})
    analysis = data.get('analysis', {})

    Ks = sorted([int(k) for k in k_results.keys()])
    accs = [k_results[str(k)]['accuracy'] * 100 for k in Ks]
    flops = [k_results[str(k)]['gflops'] for k in Ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy vs K
    ax1.plot(Ks, accs, 'o-', color='#2196F3', linewidth=2, markersize=10)
    ax1.set_xlabel('Number of Particles (K)', fontsize=11)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Accuracy vs K', fontsize=13)
    ax1.grid(True, alpha=0.3)
    if analysis.get('acc_asymptote'):
        ax1.axhline(y=analysis['acc_asymptote'] * 100, color='gray',
                    linestyle='--', alpha=0.5, label=f'asymptote={analysis["acc_asymptote"]*100:.1f}%')
        ax1.legend(fontsize=9)

    # Marginal gain
    marginal = analysis.get('marginal_gains', [])
    if marginal:
        mg_k = [m['to_K'] for m in marginal]
        mg_acc = [m['delta_accuracy'] * 100 for m in marginal]
        ax2.bar(range(len(mg_k)), mg_acc, color='#FF9800', alpha=0.7)
        ax2.set_xlabel('K Transition', fontsize=11)
        ax2.set_ylabel('Marginal Accuracy Gain (%)', fontsize=11)
        ax2.set_title('Marginal Benefit of Adding Particles', fontsize=13)
        ax2.set_xticks(range(len(mg_k)))
        ax2.set_xticklabels([f'{m["from_K"]}→{m["to_K"]}' for m in marginal])
        ax2.grid(True, alpha=0.3)

    fig.suptitle('RQ4: Particle Scaling Analysis', fontsize=14)
    Path(output_path).parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"K-sweep plot saved to {output_path}")


# ---------------------------------------------------------------------------
# RQ5: Ablation
# ---------------------------------------------------------------------------

def plot_ablation(results_path: str = "results/rq5_results.json",
                  output_path: str = "results/rq5_ablation.png"):
    """Plot ablation results."""
    plt = _ensure_matplotlib()

    with open(results_path) as f:
        data = json.load(f)

    names = ['full', '-cross_talk', '-diversity', '-quality_net']
    labels = ['Full MPLR', '-CrossTalk', '-Diversity Reg.', '-QualityNet']
    present = [n for n in names if n in data]
    present_labels = [labels[names.index(n)] for n in present]

    accs = [data[n]['accuracy'] * 100 for n in present]
    divs = [data[n].get('diversity', 0) for n in present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ['#2196F3', '#FF9800', '#F44336', '#9C27B0'][:len(present)]

    # Accuracy
    bars1 = ax1.bar(range(len(present)), accs, color=colors, alpha=0.85)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Ablation: Accuracy Impact', fontsize=13)
    ax1.set_xticks(range(len(present)))
    ax1.set_xticklabels(present_labels, rotation=15)
    ax1.grid(True, alpha=0.3)
    for bar, val in zip(bars1, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.1f}%', ha='center', fontsize=10)

    # Diversity
    if divs:
        bars2 = ax2.bar(range(len(present)), divs, color=colors, alpha=0.85)
        ax2.set_ylabel('Particle Cos Similarity', fontsize=11)
        ax2.set_title('Ablation: Diversity Impact (lower = more diverse)', fontsize=13)
        ax2.set_xticks(range(len(present)))
        ax2.set_xticklabels(present_labels, rotation=15)
        ax2.grid(True, alpha=0.3)
        for bar, val in zip(bars2, divs):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', fontsize=10)

    fig.suptitle('RQ5: Component Ablation', fontsize=14)
    Path(output_path).parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Ablation plot saved to {output_path}")


# ---------------------------------------------------------------------------
# Generate all plots
# ---------------------------------------------------------------------------

def generate_all_plots(results_dir: str = "results", output_dir: str = "results"):
    """Generate all plots from experiment results."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print("Generating all plots...")

    if (results_dir / "rq1_results.json").exists():
        plot_pareto_frontier(str(results_dir / "rq1_results.json"),
                            str(output_dir / "rq1_pareto.png"))
    else:
        print("RQ1 results not found — skipping Pareto plot")

    plot_diversity_curves("logs", str(output_dir / "rq2_diversity.png"))

    if (results_dir / "rq3_results.json").exists():
        plot_particle_specialization(str(results_dir / "rq3_results.json"),
                                     str(output_dir / "rq3_specialization.png"))
    else:
        print("RQ3 results not found — skipping specialization plot")

    if (results_dir / "rq4_results.json").exists():
        plot_k_sweep(str(results_dir / "rq4_results.json"),
                     str(output_dir / "rq4_k_sweep.png"))
    else:
        print("RQ4 results not found — skipping K-sweep plot")

    if (results_dir / "rq5_results.json").exists():
        plot_ablation(str(results_dir / "rq5_results.json"),
                     str(output_dir / "rq5_ablation.png"))
    else:
        print("RQ5 results not found — skipping ablation plot")

    print(f"\nAll plots saved to {output_dir}/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MPLR Visualization")
    parser.add_argument("--all", action="store_true", help="Generate all plots")
    parser.add_argument("--rq", type=int, choices=[1, 2, 3, 4, 5], help="Specific RQ")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    if args.rq == 1:
        plot_pareto_frontier()
    elif args.rq == 2:
        plot_diversity_curves()
    elif args.rq == 3:
        plot_particle_specialization()
    elif args.rq == 4:
        plot_k_sweep()
    elif args.rq == 5:
        plot_ablation()
    else:
        generate_all_plots(args.results_dir)
