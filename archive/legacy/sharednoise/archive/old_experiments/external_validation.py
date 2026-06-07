"""
External validation: run symmetry-trap diagnostic on published architectures.

Systems tested:
  1. GPT-2 Small (124M) — MHA adapter, per-layer head diversity
  2. DeepEnsemble — Generic adapter, member diversity across shared architecture
  3. Synthetic MoE — MoE adapter, expert utilization collapse
  4. Looped Transformer — Generic adapter, iterative refinement collapse
  5. Multi-Agent simulation — Generic adapter, agent consensus collapse

Each test: run DiagnosticProbe, classify regime, measure vulnerability,
generate recommendations, and check for undocumented collapse.
"""
import torch, torch.nn as nn, numpy as np, sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))
from symmetry_trap import (
    DiagnosticProbe, generate_report, generate_summary, compare_reports,
    create_adapter,
)
from symmetry_trap.metrics import dissimilarity, drift_alignment
from symmetry_trap.adapters import MultiHeadAttentionAdapter, GenericAdapter

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
t0 = time.time()
print(f"Device: {device}")

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "validation_results")
os.makedirs(RESULTS_DIR, exist_ok=True)
all_reports = {}


def save_report(name, result, use_generate=True):
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    # Text report
    txt_path = os.path.join(RESULTS_DIR, f"{name}.txt")
    if use_generate and 'vulnerability_score' in result:
        with open(txt_path, 'w') as f:
            f.write(generate_report(result))
    else:
        with open(txt_path, 'w') as f:
            f.write(json.dumps(result, indent=2, default=str))
    return result


# ================================================================
# System 1: GPT-2 Small — Multi-Head Attention Diversity
# ================================================================
print(f"\n{'='*60}")
print("SYSTEM 1: GPT-2 Small — Multi-Head Attention")
print(f"{'='*60}")

try:
    from transformers import AutoModel, AutoTokenizer
    print("Loading GPT-2 small...")
    model_name = "gpt2"  # 124M params
    gpt2 = AutoModel.from_pretrained(model_name).to(device)
    gpt2.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Create dummy batch
    texts = ["The quick brown fox jumps over the lazy dog"] * 4
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=32)
    input_ids = inputs['input_ids'].to(device)

    # Diagnose each transformer layer
    layer_reports = {}
    n_layers = gpt2.config.n_layer

    for layer_idx in [0, n_layers//2, n_layers-1]:  # first, middle, last
        print(f"  Layer {layer_idx}...")
        try:
            target = gpt2.h[layer_idx].attn
            adapter = MultiHeadAttentionAdapter(gpt2, layer_idx=layer_idx)
            adapter._num_heads = gpt2.config.n_head
            adapter._head_dim = gpt2.config.n_embd // gpt2.config.n_head
            adapter._target = target

            # Run forward pass and capture
            components = adapter.extract_components(input_ids)
            print(f"    Components shape: {list(components.shape)}")

            # Compute metrics directly
            dissim_val = dissimilarity(components)
            da_val = drift_alignment(components)
            regime = "Inactive" if dissim_val > 0.2 else (
                "Collapse" if dissim_val < 0.05 else "Concentrated"
            )

            layer_reports[f"layer_{layer_idx}"] = {
                'dissim': dissim_val, 'da': da_val, 'regime': regime,
                'K': adapter.K, 'd_model': adapter._head_dim,
            }
            print(f"    dissim={dissim_val:.4f} da={da_val:.4f} regime={regime}")

        except Exception as e:
            print(f"    Failed: {e}")
            layer_reports[f"layer_{layer_idx}"] = {'error': str(e)}

    # Cross-layer comparison
    all_reports['gpt2'] = {
        'model': 'GPT-2-small',
        'architecture': 'MultiHeadAttention',
        'n_layers': n_layers,
        'n_heads': gpt2.config.n_head,
        'layers': layer_reports,
    }
    save_report('gpt2', all_reports['gpt2'])
    print("  GPT-2 analysis complete.")

except ImportError:
    print("  transformers not available — skipping GPT-2")
    all_reports['gpt2'] = {'error': 'transformers not installed'}
except Exception as e:
    print(f"  GPT-2 failed: {e}")
    all_reports['gpt2'] = {'error': str(e)}


# ================================================================
# System 2: DeepEnsemble — Member Diversity Under Shared Architecture
# ================================================================
print(f"\n{'='*60}")
print("SYSTEM 2: DeepEnsemble — Member Diversity")
print(f"{'='*60}")

# Build 5 MLPs with identical architecture but different random initializations
class EnsembleMember(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
    def forward(self, x):
        return self.net(x)

class DeepEnsemble(nn.Module):
    def __init__(self, n_members=5, d=64):
        super().__init__()
        self.n_members = n_members
        self.d = d
        self.members = nn.ModuleList([EnsembleMember(d) for _ in range(n_members)])

    def forward(self, x):
        # x: [B, input_dim]
        outputs = torch.stack([m(x) for m in self.members], dim=1)  # [B, K, d]
        return outputs.mean(dim=1)  # mean-pool over ensemble

d_ens, K_ens = 64, 5
ensemble = DeepEnsemble(n_members=K_ens, d=d_ens).to(device)

# Batch of random inputs
x_ens = torch.randn(32, 10, device=device)

# Diagnostic: the "communication" point is the forward pass through shared-architecture members
with torch.no_grad():
    ensemble.eval()
    member_outputs = torch.stack([ensemble.members[k](x_ens) for k in range(K_ens)], dim=1)

probe_ens = DiagnosticProbe(ensemble, K=K_ens, noise_std=0.1)
# Use GenericAdapter targeting the member forward pass
adapter_ens = GenericAdapter(
    ensemble,
    target_module=ensemble.members[0].net[0],  # first Linear layer
    K=K_ens,
    reshape_fn=lambda hidden: torch.stack(
        [ensemble.members[k].net[0](x_ens) for k in range(K_ens)], dim=1
    )
)

try:
    # Manual diagnostic: baseline vs shared noise
    baseline_dissim = dissimilarity(member_outputs)
    # SharedNoise: add same noise to all members
    shared_noise = torch.randn(d_ens, device=device) * 0.1
    shared_outputs = member_outputs + shared_noise.unsqueeze(0).unsqueeze(0)
    shared_dissim = dissimilarity(shared_outputs)
    # ControlNoise: different noise per member
    control_noise = torch.randn(K_ens, d_ens, device=device) * 0.1
    control_outputs = member_outputs + control_noise.unsqueeze(0)
    control_dissim = dissimilarity(control_outputs)

    shared_effect = baseline_dissim - shared_dissim
    control_effect = baseline_dissim - control_dissim
    vuln = max(0.0, min(1.0, shared_effect / max(control_effect, 0.0001))) if abs(control_effect) > 0.001 else 0.5
    regime = "Inactive" if baseline_dissim > 0.2 else "Collapse" if baseline_dissim < 0.05 else "Concentrated"

    all_reports['deep_ensemble'] = {
        'architecture': 'DeepEnsemble',
        'n_members': K_ens, 'd_model': d_ens,
        'baseline_dissim': baseline_dissim,
        'shared_dissim': shared_dissim,
        'control_dissim': control_dissim,
        'vulnerability': vuln,
        'regime': regime,
    }
    print(f"  Baseline dissim={baseline_dissim:.4f}")
    print(f"  SharedNoise dissim={shared_dissim:.4f}")
    print(f"  ControlNoise dissim={control_dissim:.4f}")
    print(f"  Vulnerability={vuln:.3f} Regime={regime}")
    save_report('deep_ensemble', all_reports['deep_ensemble'])
    print("  DeepEnsemble analysis complete.")
except Exception as e:
    print(f"  Failed: {e}")
    all_reports['deep_ensemble'] = {'error': str(e)}


# ================================================================
# System 3: Looped Transformer — Iterative Refinement Collapse
# ================================================================
print(f"\n{'='*60}")
print("SYSTEM 3: Looped Transformer — Iterative Collapse")
print(f"{'='*60}")

class LoopedTransformer(nn.Module):
    """Transformer block applied T times to the same representation.
    Models iterative refinement — common in universal transformers, DEQ models."""
    def __init__(self, d=64, K=4, n_loops=8):
        super().__init__()
        self.d, self.K, self.n_loops = d, K, n_loops
        self.embed = nn.Linear(10, d)
        self.block = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, d),
        )
        self.output = nn.Linear(d, 1)

    def forward(self, x):
        h = self.embed(x).unsqueeze(1).expand(-1, self.K, -1)
        h = h + torch.randn_like(h) * 0.02  # break initial symmetry
        trajectories = [h.detach()]
        for _ in range(self.n_loops):
            h = h + torch.nn.functional.gelu(self.block(h))
            trajectories.append(h.detach())
        self.trajectories = trajectories
        return self.output(h.mean(dim=1))

d_loop, K_loop = 64, 4
looped = LoopedTransformer(d=d_loop, K=K_loop, n_loops=12).to(device)
x_loop = torch.randn(32, 10, device=device)

with torch.no_grad():
    looped.eval()
    _ = looped(x_loop)
    traj = looped.trajectories

    # Measure dissim across loops
    dissim_traj = [dissimilarity(t) for t in traj]
    da_traj = [drift_alignment(t) for t in traj]

    # Collapse detection: does dissim decrease over loops?
    first_half = np.mean(dissim_traj[:len(dissim_traj)//2])
    second_half = np.mean(dissim_traj[len(dissim_traj)//2:])
    collapse_rate = (first_half - second_half) / max(first_half, 0.001)
    is_collapsing = collapse_rate > 0.3

    all_reports['looped_transformer'] = {
        'architecture': 'LoopedTransformer',
        'K': K_loop, 'd': d_loop, 'n_loops': looped.n_loops,
        'dissim_start': dissim_traj[0],
        'dissim_end': dissim_traj[-1],
        'collapse_detected': is_collapsing,
        'collapse_rate': collapse_rate,
        'dissim_trajectory': dissim_traj,
        'da_trajectory': da_traj,
    }
    print(f"  dissim: {dissim_traj[0]:.4f} → {dissim_traj[-1]:.4f}")
    print(f"  collapse_rate={collapse_rate:.3f} collapsing={is_collapsing}")
    print(f"  da_trajectory: {[f'{d:.2f}' for d in da_traj[:6]]}...")
    save_report('looped_transformer', all_reports['looped_transformer'])
    print("  LoopedTransformer analysis complete.")


# ================================================================
# System 4: Communication Mode Comparison (synthetic, controlled)
# ================================================================
print(f"\n{'='*60}")
print("SYSTEM 4: Communication Mode Sweep — Controlled Comparison")
print(f"{'='*60}")

from tsd_architecture import TSDModel, CrossTalk, RingBPC, AddNoise

d_tsd, K_tsd = 64, 6
x_tsd = [(torch.randn(4, K_tsd), torch.randint(0, 2, (4,))) for _ in range(10)]

comm_results = {}
for comm_name, comm_module in [
    ("CT(QKV,symmetric)", CrossTalk(d_tsd)),
    ("RingBPC(asymmetric)", RingBPC(d_tsd, bn=2)),
    ("AddNoise(asymmetric)", AddNoise(d_tsd, K_tsd, 1.0)),
    ("NoCT(no_communication)", None),
]:
    torch.manual_seed(42)
    model = TSDModel(d_tsd, K_tsd, T=5, num_classes=2,
                      comm=comm_module).to(device)
    probe = DiagnosticProbe(model, K=K_tsd, noise_std=0.1)
    result = probe.run(x_tsd, n_batches=8)
    comm_results[comm_name] = {
        'vulnerability': result['vulnerability_score'],
        'vulnerability_std': result['vulnerability_std'],
        'vulnerability_level': result['vulnerability_level'],
        'regime': result['regime'],
        'dissim': result['shared_noise'].get('dissim_mean', 0),
        'da': result['shared_noise'].get('da_mean', 0),
        'warnings': result.get('warnings', []),
    }
    print(f"  {comm_name:30s} vuln={result['vulnerability_score']:.3f}±{result['vulnerability_std']:.3f} "
          f"{result['vulnerability_level']:8s} regime={result['regime']}")

all_reports['comm_sweep'] = comm_results
save_report('comm_sweep', all_reports['comm_sweep'])


# ================================================================
# System 5: Multi-Agent Simulation — Consensus Collapse
# ================================================================
print(f"\n{'='*60}")
print("SYSTEM 5: Multi-Agent Consensus — Diversity Collapse")
print(f"{'='*60}")

class MultiAgentSystem(nn.Module):
    """Minimal multi-agent system: N agents with shared policy network,
    iteratively refine their outputs through consensus rounds."""
    def __init__(self, n_agents=5, d=64):
        super().__init__()
        self.n_agents, self.d = n_agents, d
        self.encoder = nn.Linear(10, d)
        self.policy = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.consensus = nn.Linear(d, d)  # shared consensus mechanism

    def forward(self, x, n_rounds=6):
        h = self.encoder(x).unsqueeze(1).expand(-1, self.n_agents, -1)
        h = h + torch.randn_like(h) * 0.05  # initial diversity
        traj = [h.detach()]
        for r in range(n_rounds):
            h = h + torch.nn.functional.gelu(self.policy(h))
            # Consensus: each agent receives mean of all agents (symmetric!)
            mean_consensus = h.mean(dim=1, keepdim=True)
            h = h + 0.3 * (mean_consensus - h)  # pull toward consensus
            traj.append(h.detach())
        self.trajectories = traj
        return h

d_ma, K_ma = 64, 5
ma_system = MultiAgentSystem(n_agents=K_ma, d=d_ma).to(device)
x_ma = torch.randn(32, 10, device=device)

# Vary consensus strength to show phase transition
consensus_results = {}
for beta in [0.0, 0.1, 0.3, 0.5, 1.0]:
    with torch.no_grad():
        ma_system.eval()
        h_init = ma_system.encoder(x_ma).unsqueeze(1).expand(-1, K_ma, -1)
        h_init = h_init + torch.randn_like(h_init) * 0.05
        h = h_init
        for r in range(8):
            h = h + torch.nn.functional.gelu(ma_system.policy(h))
            mean_h = h.mean(dim=1, keepdim=True)
            h = h + beta * (mean_h - h)
        dissim_final = dissimilarity(h)

    consensus_results[f"beta={beta:.1f}"] = {
        'dissim_final': dissim_final,
        'collapsed': dissim_final < 0.05,
        'regime': 'Collapse' if dissim_final < 0.05 else (
            'Concentrated' if dissim_final < 0.2 else 'Inactive'
        ),
    }
    print(f"  β={beta:.1f}: dissim={dissim_final:.4f} "
          f"{'COLLAPSED' if dissim_final < 0.05 else 'diverse'}")

# Find the collapse threshold
collapsing = [float(k.split('=')[1]) for k, v in consensus_results.items()
              if v['collapsed']]
beta_crit = min(collapsing) if collapsing else None
all_reports['multi_agent'] = {
    'architecture': 'MultiAgentConsensus',
    'n_agents': K_ma, 'd': d_ma,
    'beta_critical': beta_crit,
    'consensus_sweep': consensus_results,
}
save_report('multi_agent', all_reports['multi_agent'])
print(f"  Critical consensus strength β_crit = {beta_crit}")

# ================================================================
# Cross-System Summary
# ================================================================
print(f"\n{'='*60}")
print("CROSS-SYSTEM SUMMARY")
print(f"{'='*60}")

from symmetry_trap.report import compare_reports

# Build comparable reports dict
comparable = {}
for name, data in all_reports.items():
    if 'vulnerability' in data:
        comparable[name] = {
            'vulnerability_score': data['vulnerability'],
            'vulnerability_level': (
                'CRITICAL' if data['vulnerability'] > 0.8 else
                'HIGH' if data['vulnerability'] > 0.5 else
                'MEDIUM' if data['vulnerability'] > 0.2 else 'LOW'
            ),
            'regime': data.get('regime', '?'),
            'shared_noise': {'dissim': data.get('shared_dissim', 0)},
            'control_noise': {'dissim': data.get('control_dissim', 0)},
            'baseline': {'dissim': data.get('baseline_dissim', 0)},
            'K': data.get('n_members', data.get('K', '?')),
            'd_model': data.get('d_model', data.get('d', '?')),
            'recommendations': [],
        }

if comparable:
    print(compare_reports(comparable))

# Save full results
with open(os.path.join(RESULTS_DIR, "all_validation.json"), 'w') as f:
    json.dump(all_reports, f, indent=2, default=str)

elapsed = time.time() - t0
print(f"\nValidation complete ({elapsed:.0f}s). Results in {RESULTS_DIR}/")
