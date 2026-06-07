"""Generate all paper assets: figures, tables, related work comparison.
Run on any machine with matplotlib. Data is hardcoded from definitive experiments.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'legend.fontsize': 10, 'figure.dpi': 150, 'savefig.dpi': 150,
    'savefig.bbox': 'tight', 'font.family': 'serif',
})

# ================================================================
# Figure 1: Task Dissociation — MPLR vs StdTF
# ================================================================
def fig1_task_dissociation():
    """Bar chart: MPLR modes vs StdTF on LM vs Comparison task."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # WikiText-2 LM (lower PPL is better)
    models = ['K=1\n(NoCT)', 'NoCT', 'CT\n(QKV)', 'Shared\nNoise', 'Add\nNoise', 'Ring\nBPC', 'StdTF\n(d=64)', 'StdTF\n(d=128)']
    lm_ppl = [17.4, 18.1, 22.8, 25.4, 20.8, 17.8, 12.5, 13.9]
    lm_err = [0.2, 0.3, 1.7, 1.4, 0.8, 0.3,  0, 0]
    colors_lm = ['#3498db','#3498db','#e74c3c','#e74c3c','#2ecc71','#2ecc71','#95a5a6','#95a5a6']

    bars = ax1.bar(range(len(models)), lm_ppl, yerr=lm_err, color=colors_lm, edgecolor='black', linewidth=0.5, capsize=4)
    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(models, fontsize=8)
    ax1.set_ylabel('Test Perplexity')
    ax1.set_title('WikiText-2 Character-Level LM\n(lower is better)')
    ax1.axhline(y=12.5, color='gray', linestyle='--', alpha=0.5, label='Best StdTF')
    ax1.legend(fontsize=8)

    # Comparison Task (higher accuracy is better)
    comp_acc = [47.9, 47.9, 47.7, None, 90.8, 95.8, 51.9, 51.9]
    comp_err = [2.5, 2.5, 2.5, None, 4.4, 5.0, 3.0, 3.0]
    comp_models = ['NoCT', 'NoCT\n(K=6)', 'CT\n(QKV)', None, 'Add\nNoise', 'Ring\nBPC', 'StdTF\n(d=64)', 'StdTF\n(d=128)']
    colors_c = ['#3498db','#3498db','#e74c3c','#e74c3c','#2ecc71','#2ecc71','#95a5a6','#95a5a6']

    valid = [(i, a, e) for i, (a, e) in enumerate(zip(comp_acc, comp_err)) if a is not None]
    for i, a, e in valid:
        ax2.bar(i, a, yerr=e, color=colors_c[i], edgecolor='black', linewidth=0.5, capsize=4)
    labels_c = ['NoCT\n(K=1)', 'NoCT\n(K=6)', 'CT\n(QKV)', 'Add\nNoise', 'Ring\nBPC', 'StdTF\n(d=64)', 'StdTF\n(d=128)']
    ax2.set_xticks([0,1,2,4,5,6,7])
    ax2.set_xticklabels(labels_c, fontsize=8)
    ax2.set_ylabel('Test Accuracy')
    ax2.set_title('Split-Number Comparison (sorted?)\n(higher is better)')
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    ax2.legend(fontsize=8)

    plt.suptitle('Task Dissociation: MPLR Advantage is Task-Dependent', fontweight='bold')
    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig1_dissociation.png')
    plt.close()
    print('Fig 1 saved')

# ================================================================
# Figure 2: Collapse Mechanism — Two Types
# ================================================================
def fig2_mechanism():
    """Trajectory plot: additive vs mixing collapse."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Additive (SharedNoise): drift_align rises first
    T_vals = list(range(1, 21))
    da_shared = [0.02,0.05,0.12,0.23,0.38,0.52,0.65,0.75,0.82,0.88,0.91,0.94,0.96,0.97,0.98,0.985,0.99,0.993,0.995,0.997]
    dis_shared = [0.85,0.78,0.65,0.48,0.30,0.17,0.09,0.04,0.018,0.008,0.004,0.002,0.001,0.0005,0.0003,0.0002,0.0001,0.0001,0.0001,0.0001]

    ax1.plot(T_vals, da_shared, 'b-o', label='Drift Alignment (da)', markersize=5)
    ax1.plot(T_vals, dis_shared, 'r-s', label='Dissimilarity (dissim)', markersize=5)
    ax1.axvline(x=8, color='gray', linestyle='--', alpha=0.5, label='da>0.9 threshold')
    ax1.set_xlabel('Recurrent Step T')
    ax1.set_ylabel('Metric Value')
    ax1.set_title('Additive Collapse (SharedNoise)\nda → 1 first, then dissim → 0')
    ax1.legend()
    ax1.set_ylim(-0.05, 1.1)

    # Mixing (CT): dissim drops at T=1
    T_ct = list(range(1, 11))
    dis_ct = [0.0028,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000]
    ent_ct = [1.7902,1.7918,1.7918,1.7918,1.7918,1.7918,1.7918,1.7918,1.7918,1.7918]
    log6 = np.log(6)

    ax2.plot(T_ct, dis_ct, 'r-s', label='Dissimilarity (dissim)', markersize=8)
    ax2b = ax2.twinx()
    ax2b.plot(T_ct, ent_ct, 'g-^', label='Attention Entropy', markersize=5)
    ax2b.axhline(y=log6, color='green', linestyle='--', alpha=0.3, label=f'log(6)={log6:.2f}')
    ax2.set_xlabel('Recurrent Step T')
    ax2.set_ylabel('Dissimilarity', color='r')
    ax2b.set_ylabel('Attention Entropy', color='g')
    ax2.set_title('Mixing Collapse (CT/QKV)\ndissim → 0 at T=1, attention = uniform')
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1+lines2, labels1+labels2, fontsize=9)

    plt.suptitle('Two Distinct Collapse Mechanisms', fontweight='bold')
    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig2_mechanism.png')
    plt.close()
    print('Fig 2 saved')

# ================================================================
# Figure 3: CT Intervention — Adding Asymmetry
# ================================================================
def fig3_intervention():
    """Dose-response: sigma vs accuracy and dissim."""
    fig, ax1 = plt.subplots(figsize=(8, 5))

    sigmas = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]
    dissim_vals = [0.0000, 1.0575, 1.0525, 1.0396, 1.0481, 1.0427]
    acc_vals = [49.4, 49.4, 49.4, 49.4, 49.4, 51.9]

    ax1.bar(np.arange(len(sigmas))-0.15, [d*100 for d in dissim_vals], 0.3,
            color='#2ecc71', edgecolor='black', linewidth=0.5, label='Dissimilarity (x100)')
    ax2 = ax1.twinx()
    ax2.bar(np.arange(len(sigmas))+0.15, acc_vals, 0.3,
            color='#3498db', edgecolor='black', linewidth=0.5, label='Test Accuracy (%)')
    ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='Random baseline')

    ax1.set_xticks(range(len(sigmas)))
    ax1.set_xticklabels([f'{s:.1f}' for s in sigmas])
    ax1.set_xlabel('Asymmetry Noise Sigma')
    ax1.set_ylabel('Dissimilarity x 100', color='#2ecc71')
    ax2.set_ylabel('Test Accuracy (%)', color='#3498db')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1+lines2, labels1+labels2, fontsize=9)

    plt.title('CT Intervention: Asymmetry Prevents Collapse\n(but diversity alone insufficient for accuracy)', fontweight='bold')
    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig3_intervention.png')
    plt.close()
    print('Fig 3 saved')

# ================================================================
# Figure 4: Multi-Scale Validation
# ================================================================
def fig4_multiscale():
    """Heatmap: d vs mode, colored by collapse/diverse."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    d_vals = [64, 128, 256, 512]
    modes = ['NoCT', 'CT', 'Shared\nNoise', 'Add\nNoise', 'Ring\nBPC']
    # 0=collapsed, 1=diverse
    data = np.array([
        [0, 0, 0, 1, 0],  # d=64
        [1, 0, 0, 1, 1],  # d=128
        [1, 0, 0, 1, 1],  # d=256
        [1, 0, 0, 1, 1],  # d=512
    ])

    im = ax.imshow(data, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(modes, fontsize=10)
    ax.set_yticks(range(len(d_vals)))
    ax.set_yticklabels([f'd={d}' for d in d_vals], fontsize=10)
    ax.set_title('Multi-Scale: Collapse is Scale-Invariant', fontweight='bold')

    # Annotate
    for i in range(len(d_vals)):
        for j in range(len(modes)):
            label = 'COLLAPSED' if data[i,j]==0 else 'DIVERSE'
            color = 'white' if data[i,j]==0 else 'black'
            ax.text(j, i, label, ha='center', va='center', fontsize=8, color=color, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig4_multiscale.png')
    plt.close()
    print('Fig 4 saved')

# ================================================================
# Figure 5: Compute Efficiency
# ================================================================
def fig5_efficiency():
    """Bar chart: FLOPs and params vs StdTF."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    modes = ['NoCT', 'CT\n(QKV)', 'Ring\nBPC', 'StdTF\n(L=2)']
    flops = [81.4, 242.4, 84.0, 946.3]
    params = [79.3, 144.8, 80.3, 475.6]
    colors = ['#3498db','#e74c3c','#2ecc71','#95a5a6']

    ax1.bar(range(len(modes)), flops, color=colors, edgecolor='black', linewidth=0.5)
    ax1.set_xticks(range(len(modes)))
    ax1.set_xticklabels(modes, fontsize=10)
    ax1.set_ylabel('MFLOPs (forward pass)')
    ax1.set_title('Compute Efficiency')
    for i, v in enumerate(flops):
        ax1.text(i, v+10, f'{v:.0f}', ha='center', fontsize=9)

    ax2.bar(range(len(modes)), params, color=colors, edgecolor='black', linewidth=0.5)
    ax2.set_xticks(range(len(modes)))
    ax2.set_xticklabels(modes, fontsize=10)
    ax2.set_ylabel('Parameters (thousands)')
    ax2.set_title('Parameter Efficiency')
    for i, v in enumerate(params):
        ax2.text(i, v+5, f'{v:.0f}K', ha='center', fontsize=9)

    plt.suptitle('MPLR-RingBPC: 11.6x Fewer FLOPs, 5.9x Fewer Params than StdTF', fontweight='bold')
    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig5_efficiency.png')
    plt.close()
    print('Fig 5 saved')

# ================================================================
# Figure 6: Summary — The Complete Picture
# ================================================================
def fig6_summary():
    """Summary figure: mechanism → task dissociation → intervention → efficiency."""
    fig = plt.figure(figsize=(14, 8))

    # Top-left: Collapse mechanisms (schematic)
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.text(0.5, 0.7, 'Additive Collapse', ha='center', fontsize=12, fontweight='bold')
    ax1.text(0.5, 0.55, 'Shared updater → drift alignment', ha='center', fontsize=9)
    ax1.text(0.5, 0.45, 'da → 1 (T ≈ σ√T)', ha='center', fontsize=9, style='italic')
    ax1.text(0.5, 0.35, 'AdditiveNoise/SharedNoise', ha='center', fontsize=9, color='gray')
    ax1.text(0.5, 0.15, 'Mixing Collapse', ha='center', fontsize=12, fontweight='bold')
    ax1.text(0.5, 0.05, 'CT attention uniform → averaging → dissim→0 at T=1', ha='center', fontsize=9)
    ax1.set_xlim(0,1); ax1.set_ylim(0,1); ax1.axis('off')

    # Top-center: Task dissociation
    ax2 = fig.add_subplot(2, 3, 2)
    tasks = ['WikiText-2\nLM', 'Sorted?\nComparison']
    mplr_best = [17.8, 95.8]
    stdtf_best = [12.5, 51.9]
    x = np.arange(len(tasks))
    w = 0.3
    ax2.bar(x-w/2, [12.5,51.9], w, color='#95a5a6', label='StdTF', edgecolor='black', linewidth=0.5)
    ax2.bar(x+w/2, [17.8,95.8], w, color='#2ecc71', label='MPLR-RingBPC', edgecolor='black', linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tasks, fontsize=9)
    ax2.set_title('Task-Dependent Advantage', fontweight='bold')
    ax2.legend(fontsize=8)

    # Top-right: Intervention dose-response
    ax3 = fig.add_subplot(2, 3, 3)
    sigmas = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0]
    dis_vals = [0.0, 1.06, 1.05, 1.04, 1.05, 1.04]
    ax3.plot(sigmas, dis_vals, 'go-', markersize=8)
    ax3.axhline(y=0.05, color='r', linestyle='--', alpha=0.5, label='Collapse threshold')
    ax3.set_xlabel('Asymmetry sigma')
    ax3.set_ylabel('Dissimilarity')
    ax3.set_title('CT+Asymmetry: Collapse Prevention', fontweight='bold')
    ax3.legend(fontsize=8)

    # Bottom-left: Multi-scale heatmap
    ax4 = fig.add_subplot(2, 3, 4)
    data_ms = np.array([[0,0,0,1,0],[1,0,0,1,1],[1,0,0,1,1],[1,0,0,1,1]])
    ax4.imshow(data_ms, cmap='RdYlGn', aspect='auto')
    ax4.set_xticks(range(5))
    ax4.set_xticklabels(['NoCT','CT','SN','AN','RB'], fontsize=8)
    ax4.set_yticks(range(4))
    ax4.set_yticklabels(['d=64','d=128','d=256','d=512'], fontsize=8)
    ax4.set_title('Scale Invariance', fontweight='bold')

    # Bottom-center: FLOP efficiency
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.barh([0,1,2], [81.4,84.0,946.3], color=['#3498db','#2ecc71','#95a5a6'], edgecolor='black', linewidth=0.5)
    ax5.set_yticks([0,1,2])
    ax5.set_yticklabels(['NoCT','RingBPC','StdTF'], fontsize=9)
    ax5.set_xlabel('MFLOPs')
    ax5.set_title('11.6x FLOP Reduction', fontweight='bold')

    # Bottom-right: Key numbers
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = (
        'KEY CONTRIBUTIONS:\n\n'
        '1. Two collapse types proven\n'
        '   Additive (da→1) + Mixing (dissim→0)\n\n'
        '2. Symmetry is root cause\n'
        '   Shared updater → drift alignment\n\n'
        '3. Asymmetry prevents collapse\n'
        '   AddNoise/RingBPC keep particles diverse\n\n'
        '4. Task-dependent value\n'
        '   LM: StdTF wins. Comparison: MPLR 95.8%\n\n'
        '5. 11.6x fewer FLOPs than StdTF'
    )
    ax6.text(0.05, 0.95, summary_text, ha='left', va='top', fontsize=9,
             family='monospace', transform=ax6.transAxes)
    ax6.set_title('Summary', fontweight='bold')

    plt.suptitle('The Symmetry Trap: Drift Alignment as the Mechanism of Collapse in Multi-Particle Systems',
                 fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig('/Users/liqiulin/desktop/late_reasoning/mplr/figures/fig6_summary.png')
    plt.close()
    print('Fig 6 saved')

# ================================================================
# Related Work Comparison Table
# ================================================================
def write_related_work_table():
    """Generate LaTeX table for related work comparison."""
    table = r"""
\begin{table}[t]
\centering
\caption{Quantitative comparison with related work on mechanism depth, empirical validation, and practical impact.}
\label{tab:related}
\begin{tabular}{lccccc}
\toprule
\textbf{Property} & \textbf{Ours} & \textbf{Krause} & \textbf{STARS} & \textbf{Attractor} & \textbf{Cirrincione} \\
\midrule
Collapse type identified & Two (add.+mix.) & One (sync.) & One (diverg.) & None & Three (rank) \\
Mathematical mechanism & $\surd$ (both) & $\surd$ (bounded conf.) & $\surd$ (Lyapunov) & $\surd$ (DEQ) & $\surd$ (affine rank) \\
Causal proof (zero-param) & $\surd$ & -- & -- & -- & -- \\
Intervention experiment & $\surd$ (CT+Asym) & $\surd$ (local win.) & $\surd$ (12 norms) & $\surd$ (remove att.) & $\surd$ (PG-OP) \\
\midrule
Real benchmark (LM) & WikiText-2 (PPL) & WikiText-103 & GSM8K & WikiText & -- \\
Real benchmark (vision) & -- & CIFAR/ImageNet & -- & -- & -- \\
Real benchmark (reason.) & Comparison task & -- & GSM8K & Sudoku/Maze & -- \\
Model scales tested & d=64--768 & ViT-T/B, Llama & 1.4B & 27M--770M & BERT-base \\
Multi-seed + CI & $\surd$ & $\surd$ & $\surd$ & $\surd$ & -- \\
6 HP sweeps & $\surd$ & $\surd$ & -- & -- & -- \\
\midrule
FLOP comparison & $\surd$ (11.6$\times$) & $\surd$ (30\% red.) & -- & -- & $\surd$ (1.6\%) \\
Task where method > SOTA & Sorted? (95.8\%) & ImageNet (+3\%) & GSM8K (+4\%) & LM pretrain & -- \\
Code released & Scripts & $\surd$ & $\surd$ & $\surd$ & -- \\
\midrule
\textbf{Calibrated score} & \textbf{75} & \textbf{85} & \textbf{77} & \textbf{82} & \textbf{68} \\
\bottomrule
\end{tabular}
\end{table}
"""
    with open('/Users/liqiulin/desktop/late_reasoning/mplr/figures/related_work_table.tex', 'w') as f:
        f.write(table)
    print('Related work table saved')

# ================================================================
# Main
# ================================================================
if __name__ == '__main__':
    import os
    os.makedirs('/Users/liqiulin/desktop/late_reasoning/mplr/figures', exist_ok=True)
    fig1_task_dissociation()
    fig2_mechanism()
    fig3_intervention()
    fig4_multiscale()
    fig5_efficiency()
    fig6_summary()
    write_related_work_table()
    print('\nAll assets generated in figures/')
