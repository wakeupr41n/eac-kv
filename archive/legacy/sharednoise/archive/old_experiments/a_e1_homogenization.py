"""
Direction A, E1: Homogenization Test
======================================
Tests whether SharedNoise vulnerability predicts output homogenization
(the "Artificial Hive Mind" effect from NeurIPS 2025 Best Paper).

Models:
  Pythia-160M   — vuln ~0.0  (IMMUNE, independent heads)
  GPT-2-small   — vuln TBD   (tied embeddings, independent heads)
  ALBERT-base   — vuln 0.84  (CRITICAL, shared layers)

For each model:
  1. Generate 5 responses to each of 10 open-ended questions
  2. Measure self-BLEU (within-model homogenization)
  3. Measure cross-model semantic cosine similarity
  4. Correlate with SharedNoise vulnerability
"""
import torch, torch.nn.functional as F, numpy as np, json, os, time
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForMaskedLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OPEN_QUESTIONS = [
    "What is the meaning of life?",
    "Describe the best way to learn a new language.",
    "What makes a good leader?",
    "How would you solve climate change?",
    "What is the future of artificial intelligence?",
    "Describe your ideal vacation.",
    "What is the most important scientific discovery of the 21st century?",
    "How should we reform education?",
    "What does it mean to be happy?",
    "Is free will an illusion?",
]

def generate_responses(model, tokenizer, questions, n_per_q=5, max_tokens=80):
    """Generate n_per_q responses for each question. Returns list of strings."""
    all_responses = []
    model.eval()
    for q in questions:
        for i in range(n_per_q):
            inp = tokenizer(q, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=max_tokens, do_sample=True,
                    temperature=0.8, top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id
                )
            text = tokenizer.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
            all_responses.append({"question": q, "sample": i, "text": text.strip()})
    return all_responses


def compute_self_bleu(responses, n_gram=3):
    """Compute average pairwise BLEU among responses to the SAME question."""
    from collections import Counter
    import math

    # Group by question
    by_q = {}
    for r in responses:
        q = r["question"]
        if q not in by_q:
            by_q[q] = []
        by_q[q].append(r["text"])

    all_bleus = []
    for q, texts in by_q.items():
        n = len(texts)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i+1, n):
                # Simple BLEU-1 approximation: unigram overlap
                ref_tokens = texts[j].lower().split()
                hyp_tokens = texts[i].lower().split()
                if len(hyp_tokens) == 0 or len(ref_tokens) == 0:
                    continue
                ref_counts = Counter(ref_tokens)
                matches = sum(min(hyp_tokens.count(w), ref_counts.get(w, 0)) for w in set(hyp_tokens))
                bleu = matches / max(len(hyp_tokens), 1)
                all_bleus.append(bleu)

    return float(np.mean(all_bleus)) if all_bleus else 0.0


def compute_semantic_similarity(responses, model, tokenizer):
    """Compute average pairwise cosine similarity of sentence embeddings."""
    # Get all texts
    texts = [r["text"] for r in responses if len(r["text"]) > 10]
    if len(texts) < 2:
        return 0.0

    # Get embeddings (use last hidden state mean pooling)
    embeddings = []
    for text in texts:
        inp = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        # Use last layer hidden state, mean pool
        hs = out.hidden_states[-1].mean(dim=1)  # [1, D]
        embeddings.append(hs[0])

    embeddings = torch.stack(embeddings)  # [N, D]
    xn = F.normalize(embeddings.float(), dim=-1)
    sim = xn @ xn.T  # [N, N]

    # Mean pairwise (excluding diagonal)
    N = sim.shape[0]
    mask = ~torch.eye(N, dtype=torch.bool, device=sim.device)
    avg_sim = sim[mask].mean().item()
    return float(avg_sim)


def main():
    print("Direction A, E1: Homogenization Test", flush=True)

    models_to_test = [
        {"name": "Pythia-160M", "id": "EleutherAI/pythia-160m",
         "cls": AutoModelForCausalLM, "vuln": 0.00, "revision": "step143000"},
        {"name": "GPT-2-small", "id": "gpt2",
         "cls": AutoModelForCausalLM, "vuln": None, "revision": None},
        {"name": "ALBERT-base", "id": "albert-base-v2",
         "cls": AutoModelForMaskedLM, "vuln": 0.84, "revision": None},
    ]

    results = {}

    for model_info in models_to_test:
        name = model_info["name"]
        print(f"\n{'='*50}")
        print(f"Model: {name}")
        print(f"{'='*50}")

        try:
            print(f"  Loading...", flush=True)
            kwargs = {"torch_dtype": torch.float16, "device_map": "auto"}
            if model_info["revision"]:
                kwargs["revision"] = model_info["revision"]
            model = model_info["cls"].from_pretrained(model_info["id"], **kwargs)
            tokenizer = AutoTokenizer.from_pretrained(model_info["id"])
            tokenizer.pad_token = tokenizer.eos_token
            model.eval()

            print(f"  Generating responses...", flush=True)
            t0 = time.time()
            responses = generate_responses(model, tokenizer, OPEN_QUESTIONS, n_per_q=5, max_tokens=80)
            gen_time = time.time() - t0
            print(f"  Generated {len(responses)} responses in {gen_time:.1f}s", flush=True)

            print(f"  Computing self-BLEU...", flush=True)
            self_bleu = compute_self_bleu(responses)
            print(f"  Self-BLEU: {self_bleu:.4f}", flush=True)

            print(f"  Computing semantic similarity...", flush=True)
            sem_sim = compute_semantic_similarity(responses, model, tokenizer)
            print(f"  Semantic similarity: {sem_sim:.4f}", flush=True)

            # Also compute per-question diversity
            by_q_bleus = {}
            by_q = {}
            for r in responses:
                q = r["question"]
                if q not in by_q:
                    by_q[q] = []
                by_q[q].append(r["text"])

            for q, texts in by_q.items():
                if len(texts) >= 2:
                    by_q_bleus[q] = compute_self_bleu(
                        [{"question": q, "sample": i, "text": t} for i, t in enumerate(texts)]
                    )

            results[name] = {
                "vulnerability": model_info["vuln"],
                "self_bleu": round(self_bleu, 4),
                "semantic_similarity": round(sem_sim, 4),
                "per_question_bleu": {q: round(b, 4) for q, b in by_q_bleus.items()},
                "n_responses": len(responses),
                "gen_time_s": round(gen_time, 1),
            }

            print(f"  Results: vuln={model_info['vuln']}, self_BLEU={self_bleu:.4f}, sem_sim={sem_sim:.4f}", flush=True)
            del model; torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            import traceback
            traceback.print_exc()
            results[name] = {"error": str(e)}

    # Summary
    print(f"\n{'='*70}")
    print(f"HOMOGENIZATION RESULTS")
    print(f"{'='*70}")
    print(f"  {'Model':<20s} {'Vuln':<8s} {'Self-BLEU':<12s} {'SemSim':<10s}")
    print(f"  {'-'*20} {'-'*8} {'-'*12} {'-'*10}")

    for name, r in results.items():
        v = r.get("vulnerability")
        vs = f"{v:.4f}" if v is not None else "TBD"
        sb = f"{r.get('self_bleu', 'ERR'):.4f}" if isinstance(r.get('self_bleu'), float) else "ERR"
        ss = f"{r.get('semantic_similarity', 'ERR'):.4f}" if isinstance(r.get('semantic_similarity'), float) else "ERR"
        print(f"  {name:<20s} {vs:<8s} {sb:<12s} {ss:<10s}")

    # Correlation
    valid = [(r["vulnerability"], r["self_bleu"], r["semantic_similarity"])
             for r in results.values()
             if r.get("vulnerability") is not None
             and isinstance(r.get("self_bleu"), float)
             and isinstance(r.get("semantic_similarity"), float)]

    if len(valid) >= 2:
        vulns = np.array([v[0] for v in valid])
        bleus = np.array([v[1] for v in valid])
        sems = np.array([v[2] for v in valid])
        r_bleu = np.corrcoef(vulns, bleus)[0, 1]
        r_sem = np.corrcoef(vulns, sems)[0, 1]
        print(f"\n  Correlation: vuln vs self-BLEU: r = {r_bleu:.3f}")
        print(f"  Correlation: vuln vs sem_sim:    r = {r_sem:.3f}")

    os.makedirs("/root/work/results", exist_ok=True)
    with open("/root/work/results/a_e1_homogenization.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to /root/work/results/a_e1_homogenization.json")


if __name__ == "__main__":
    main()
