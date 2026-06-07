"""Direction A, E1: Representation Spread vs Vulnerability"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForMaskedLM

DEVICE = "cuda"

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming scientific discovery.",
    "Climate change requires immediate global action.",
    "The Renaissance was a period of great artistic achievement.",
    "Quantum mechanics describes nature at the smallest scales.",
    "Democracy depends on an informed and engaged citizenry.",
    "The best pasta is made with semolina flour and eggs.",
    "Ancient Egyptians built pyramids as tombs for pharaohs.",
    "Photosynthesis converts sunlight into chemical energy.",
    "Shakespeare wrote plays that explore the human condition.",
    "Black holes are regions of spacetime with extreme gravity.",
    "The Industrial Revolution began in Britain in the 18th century.",
    "A balanced diet includes proteins, carbohydrates, and fats.",
    "Jazz music originated in African American communities.",
    "The Internet has fundamentally changed how we communicate.",
]

def measure_spread(model, tokenizer, name):
    model.eval()
    hiddens = []
    for text in TEXTS:
        batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).to(DEVICE)
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[-1].mean(dim=1)
        hiddens.append(hs[0])
    stacked = torch.stack(hiddens)
    xn = F.normalize(stacked.float(), dim=-1)
    sim = xn @ xn.T
    N = sim.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool, device=sim.device)
    avg_cos = sim[mask].mean().item()
    spread = 1.0 - avg_cos
    print(f"  {name}: avg_cos={avg_cos:.4f} spread={spread:.4f}")
    return avg_cos, spread

print("Direction A: Representation Spread vs SharedNoise Vulnerability", flush=True)
results = {}

# Pythia-160M
print("\n--- Pythia-160M ---", flush=True)
m = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", torch_dtype=torch.float16, device_map="auto")
t = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m"); t.pad_token = t.eos_token
ac, sp = measure_spread(m, t, "Pythia-160M")
results["Pythia-160M"] = {"vuln": 0.00, "avg_cos": round(ac,4), "spread": round(sp,4)}
del m; torch.cuda.empty_cache()

# GPT-2-small
print("\n--- GPT-2-small ---", flush=True)
m = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float16, device_map="auto")
t = AutoTokenizer.from_pretrained("gpt2"); t.pad_token = t.eos_token
ac, sp = measure_spread(m, t, "GPT-2-small")
results["GPT-2-small"] = {"vuln": 0.00, "avg_cos": round(ac,4), "spread": round(sp,4)}
del m; torch.cuda.empty_cache()

# ALBERT-base
print("\n--- ALBERT-base ---", flush=True)
m = AutoModelForMaskedLM.from_pretrained("albert-base-v2", torch_dtype=torch.float16, device_map="auto")
t = AutoTokenizer.from_pretrained("albert-base-v2"); t.pad_token = t.eos_token
ac, sp = measure_spread(m, t, "ALBERT-base")
results["ALBERT-base"] = {"vuln": 0.84, "avg_cos": round(ac,4), "spread": round(sp,4)}
del m; torch.cuda.empty_cache()

# Summary
print(f"\n{'='*60}")
print(f"RESULTS")
print(f"{'='*60}")
print(f"  {'Model':<20s} {'Vuln':<8s} {'Avg Cos':<10s} {'Spread':<10s}")
for name, r in results.items():
    print(f"  {name:<20s} {r['vuln']:<8.2f} {r['avg_cos']:<10.4f} {r['spread']:<10.4f}")

vulns = [r["vuln"] for r in results.values()]
avgs = [r["avg_cos"] for r in results.values()]
r_val = np.corrcoef(vulns, avgs)[0,1]
print(f"\n  r(vuln, avg_cos) = {r_val:.3f}")
print(f"  H1: high vuln -> high avg_cos (positive r)")

os.makedirs("/root/work/results", exist_ok=True)
with open("/root/work/results/a_e1_repr_spread.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved. DONE")
