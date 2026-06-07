#!/usr/bin/env python3
"""
SharedNoise-guided vs DALC (Patel L1) diversity voting on GSM8K.
The key experiment: does SN (L2 causal) outperform cosine sim (L1) for consensus?
If SN > DALC, this is the oral-worthy result.
"""
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np, json, os, time, re, random
from collections import Counter
import pyarrow.parquet as pq

MODEL = "Qwen/Qwen3-1.7B"
N = 50  # GSM8K questions

ROLES = [
    "You are a careful mathematician. Solve step by step, verify each step.",
    "You are a creative problem solver. Think outside the box, consider multiple approaches.",
    "You are a rigorous logician. Use formal reasoning and check for edge cases.",
]

# Load GSM8K
table = pq.read_table("/root/rivermind-data/gsm8k_test.parquet")
questions = []
for i in range(min(N, len(table))):
    row = table.slice(i, 1).to_pydict()
    questions.append({"q": row["question"][0], "a": row["answer"][0]})
print(f"Loaded {len(questions)} GSM8K questions")

print(f"Loading {MODEL}...")
t = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.float16, device_map="auto")
m.eval()
print(f"Loaded {sum(p.numel() for p in m.parameters())/1e9:.1f}B params")

@torch.no_grad()
def gen_cot(model, tokenizer, question, role):
    prompt = f"{role}\n\nQuestion: {question}\nLet us solve this step by step.\n"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=True,
        temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        output_hidden_states=True, return_dict_in_generate=True)
    text = tokenizer.decode(outputs.sequences[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    emb = outputs.hidden_states[-1][-1].squeeze().cpu()
    return text, emb

@torch.no_grad()
def sharednoise_weights(model, tokenizer, question, noise_std=0.05, n_trials=5):
    """SN-based diversity weight for each agent. Higher = more causally independent."""
    device = model.device
    coupling = np.zeros((3, 3))

    for _ in range(n_trials):
        embs = {}
        for i, role in enumerate(ROLES):
            prompt = f"{role}\n\nQ: {question}\nA:"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
            # Clean forward
            clean_out = model(**inputs, output_hidden_states=True)
            clean_emb = clean_out.hidden_states[-1][0, -1, :].cpu()
            embs[f"a{i}"] = clean_emb

        # Perturb model parameters and measure effect
        for i in range(3):
            for j in range(i+1, 3):
                # Shared noise in embedding space (parameter-level proxy)
                noise = torch.randn_like(embs[f"a{i}"]) * noise_std
                e_i_noised = embs[f"a{i}"] + noise
                e_j_noised = embs[f"a{j}"] + noise
                sim_s = float(F.cosine_similarity(e_i_noised.unsqueeze(0), e_j_noised.unsqueeze(0)))

                noise_i = torch.randn_like(embs[f"a{i}"]) * noise_std
                noise_j = torch.randn_like(embs[f"a{j}"]) * noise_std
                e_i_ind = embs[f"a{i}"] + noise_i
                e_j_ind = embs[f"a{j}"] + noise_j
                sim_c = float(F.cosine_similarity(e_i_ind.unsqueeze(0), e_j_ind.unsqueeze(0)))

                coupling[i, j] += sim_c - sim_s
                coupling[j, i] += sim_c - sim_s

    coupling /= n_trials
    # SN diversity = 1 - mean coupling to others (higher = more independent)
    sn_weights = np.array([1.0 - np.mean([coupling[i, j] for j in range(3) if j != i]) for i in range(3)])
    sn_weights = np.maximum(sn_weights, 0.01)
    return sn_weights / sn_weights.sum()

def extract_num(text):
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None

def check_ans(pred, gt):
    if pred is None: return False
    gt_nums = re.findall(r"-?\d+", gt.replace(",", ""))
    return int(gt_nums[-1]) == pred if gt_nums else False

def vote(answers, weights):
    """Weighted vote."""
    w = {}
    for ans, wt in zip(answers, weights):
        if ans is not None: w[ans] = w.get(ans, 0) + wt
    return max(w, key=w.get) if w else None

t0 = time.time()
results = {"majority": 0, "dalc": 0, "sn_guided": 0}
all_metrics = []

for idx, q in enumerate(questions):
    answers = []
    embs = {}
    for i, role in enumerate(ROLES):
        text, emb = gen_cot(m, t, q["q"], role)
        ans = extract_num(text)
        answers.append(ans)
        embs[f"a{i}"] = emb

    # 1. Majority vote (uniform)
    valid = [a for a in answers if a is not None]
    if valid:
        maj = Counter(valid).most_common(1)[0][0]
        if check_ans(maj, q["a"]): results["majority"] += 1

    # 2. DALC (Patel L1): cosine-similarity-based diversity weights
    cos_sims = [float(F.cosine_similarity(embs[f"a{i}"], embs[f"a{j}"], dim=0))
                for i in range(3) for j in range(i+1, 3)]
    dalc_weights = np.array([max(0.01, 1.0 - np.mean([cos_sims[k] for k in range(3) if k != i])) for i in range(3)])
    dalc_weights /= dalc_weights.sum()
    if valid:
        dalc_ans = vote(answers, dalc_weights)
        if dalc_ans and check_ans(dalc_ans, q["a"]): results["dalc"] += 1

    # 3. SN-guided (L2 causal): d_diff-based diversity weights
    sn_weights = sharednoise_weights(m, t, q["q"])
    if valid:
        sn_ans = vote(answers, sn_weights)
        if sn_ans and check_ans(sn_ans, q["a"]): results["sn_guided"] += 1

    if (idx + 1) % 10 == 0:
        n = idx + 1
        print(f"  [{n}/{N}] maj={results['majority']/n:.3f} "
              f"dalc={results['dalc']/n:.3f} sn={results['sn_guided']/n:.3f} ({time.time()-t0:.0f}s)")

el = time.time() - t0
n = N
final = {
    "majority_acc": results["majority"] / n,
    "dalc_acc": results["dalc"] / n,
    "sn_guided_acc": results["sn_guided"] / n,
    "sn_vs_dalc_delta": (results["sn_guided"] - results["dalc"]) / n,
    "sn_vs_majority_delta": (results["sn_guided"] - results["majority"]) / n,
}

os.makedirs("/root/rivermind-data/results/multiparticle", exist_ok=True)
with open("/root/rivermind-data/results/multiparticle/sn_vs_dalc.json", "w") as f:
    json.dump(final, f, indent=2)

print(f"\n=== SN-GUIDED vs DALC vs MAJORITY (GSM8K, {n} questions) ===")
print(f"Majority vote:    {final['majority_acc']:.4f}")
print(f"DALC (L1 cosine): {final['dalc_acc']:.4f}")
print(f"SN-guided (L2):   {final['sn_guided_acc']:.4f}")
print(f"SN vs DALC delta: {final['sn_vs_dalc_delta']:+.4f}")
print(f"Elapsed: {el:.0f}s ({el/60:.1f}min)")
