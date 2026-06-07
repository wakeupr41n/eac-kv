"""
M15: Modern Large Model Survey (2023-2025)
============================================
Evaluates SharedNoise on MODERN architectures with REAL weight sharing:
- Grouped-Query Attention (GQA): shared KV heads across query heads
- Tied Embeddings: input-output embedding sharing
- 4-bit quantization for models up to 7B on single 4090

Models: Qwen2.5 (0.5B, 3B, 7B), Pythia (160M, 410M), SmolLM2 (1.7B),
        Llama-3.2 (3B)
"""
import torch, torch.nn.functional as F, numpy as np, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEVICE = 'cuda'
TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming scientific discovery across disciplines.",
    "Climate change requires immediate and coordinated global action.",
    "The Renaissance period produced some of humanity's greatest artistic works.",
    "Quantum mechanics describes the behavior of matter at atomic scales.",
    "Democratic governance depends on informed and engaged citizen participation.",
    "Neural networks learn hierarchical representations of data.",
    "The theory of relativity fundamentally changed our understanding of physics.",
]

def linear_cka(X, Y):
    X = X.float(); Y = Y.float()
    X = X - X.mean(dim=0, keepdim=True); Y = Y - Y.mean(dim=0, keepdim=True)
    hxy = float(torch.norm(Y.T @ X, 'fro')**2)
    hxx = float(torch.norm(X.T @ X, 'fro')**2); hyy = float(torch.norm(Y.T @ Y, 'fro')**2)
    return hxy / max((hxx * hyy)**0.5, 1e-10)

def dissim_from_reps(reps):
    """reps: [B, K, d] -> float"""
    reps = reps.detach().float()  # FIXED: detach to avoid requires_grad issue
    xn = F.normalize(reps, dim=-1); sim = xn @ xn.transpose(-2, -1)
    B, K = reps.shape[0], reps.shape[1]
    if K <= 1: return [1.0]*B
    msk = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    npairs = K*(K-1)/2
    return [max(0, min(1, float(v))) for v in (1.0-(sim*msk.unsqueeze(0)).sum(dim=(1,2))/npairs).cpu().numpy()]

def measure_sharednoise_effect(reps_list):
    """reps_list: list of [K, d] tensors. Returns d_diff, d_shared, baseline_dissim."""
    bd, sd, cd = [], [], []
    for reps in reps_list:
        K, d = reps.shape
        bd.extend(dissim_from_reps(reps.unsqueeze(0)))
        torch.manual_seed(42); sn = torch.randn(1, d).repeat(K, 1) * 0.05
        torch.manual_seed(123); cn = torch.randn(K, d) * 0.05
        sd.extend(dissim_from_reps((reps + sn.to(reps.device).to(reps.dtype)).unsqueeze(0)))
        cd.extend(dissim_from_reps((reps + cn.to(reps.device).to(reps.dtype)).unsqueeze(0)))
    ba, sa, ca = np.array(bd), np.array(sd), np.array(cd)
    es, ec = ba-sa, ba-ca
    dd = float(np.mean(es-ec)/max(np.std(es-ec, ddof=1), 1e-10))
    ds = float(np.mean(es)/max(np.std(es, ddof=1), 1e-10))
    return round(dd, 3), round(ds, 3), round(float(np.mean(ba)), 4)

def measure_cka_from_reps(reps_list):
    """reps_list: list of [K, d] -> mean off-diagonal CKA."""
    st = torch.stack(reps_list)  # [N, K, d]
    K = st.shape[1]; cvs = []
    for i in range(K):
        for j in range(i+1, K): cvs.append(linear_cka(st[:,i,:], st[:,j,:]))
    return float(np.mean(cvs)) if cvs else 1.0

def eval_model(model_id, name, use_4bit=False):
    """Evaluate a modern decoder-only model."""
    print(f"\n[{name}] Loading ({'4bit' if use_4bit else 'fp16'})...")
    try:
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True)
            m = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb_config, device_map="auto",
                trust_remote_code=True, local_files_only=False)
        else:
            m = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.float16, device_map="auto",
                trust_remote_code=True, local_files_only=False)
        t = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception as e:
        print(f"  SKIP: {e}")
        return None

    m.eval(); cfg = m.config
    nl = cfg.num_hidden_layers; d = cfg.hidden_size
    nh = cfg.num_attention_heads
    n_kv = getattr(cfg, 'num_key_value_heads', nh)
    tied = getattr(cfg, 'tie_word_embeddings', False)
    gqa = n_kv < nh
    head_dim = getattr(cfg, 'head_dim', d // nh)

    print(f"  L={nl}, H={nh}, KV={n_kv}, d={d}, hd={head_dim}, GQA={gqa}, TiedEmb={tied}")

    # Locate attention module (varies by architecture)
    layers = None
    for attr in ['model.layers', 'transformer.h', 'model.decoder.layers']:
        parts = attr.split('.')
        obj = m
        try:
            for p in parts: obj = getattr(obj, p)
            layers = obj; break
        except: pass

    if layers is None:
        print("  SKIP: cannot find layers")
        del m; torch.cuda.empty_cache(); return None

    # === Inter-layer measurement ===
    layer_reps = []  # [N_texts, nl, d]
    for text in TEXTS:
        batch = t(text, return_tensors="pt", truncation=True, max_length=64)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.no_grad(): out = m(**batch, output_hidden_states=True)
        hs = out.hidden_states[1:]
        layer_reps.append(torch.stack([h.mean(dim=1).squeeze(0) for h in hs]))

    l_dd, l_ds, l_bd = measure_sharednoise_effect(layer_reps)
    l_cka = measure_cka_from_reps(layer_reps)
    l_G = round(l_bd + l_cka - 1.0, 4)

    # === Intra-head measurement (last layer) ===
    li = nl - 1; attn = layers[li].self_attn if hasattr(layers[li], 'self_attn') else layers[li].attention
    has_separate_qkv = hasattr(attn, 'q_proj') and hasattr(attn, 'k_proj')

    if has_separate_qkv:
        W_Q = attn.q_proj.weight
        W_K = attn.k_proj.weight
        W_V = attn.v_proj.weight
        b_Q = attn.q_proj.bias if attn.q_proj.bias is not None else torch.zeros(W_Q.shape[0], device=DEVICE)
        b_K = attn.k_proj.bias if attn.k_proj.bias is not None else torch.zeros(W_K.shape[0], device=DEVICE)
        b_V = attn.v_proj.bias if attn.v_proj.bias is not None else torch.zeros(W_V.shape[0], device=DEVICE)

        head_reps = []  # [N_texts, nh, hd]
        for text in TEXTS:
            batch = t(text, return_tensors="pt", truncation=True, max_length=64)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}; B = batch['input_ids'].shape[0]
            with torch.no_grad(): out = m(**batch, output_hidden_states=True)
            hidden = out.hidden_states[li]

            Q = hidden @ W_Q.T + b_Q
            K = hidden @ W_K.T + b_K
            V = hidden @ W_V.T + b_V

            # GQA: K,V have fewer heads
            Qh = Q.view(B, -1, nh, head_dim).transpose(1, 2)  # [B, nh, S, hd]
            kv_dim_per_head = W_K.shape[0] // n_kv
            Kh = K.view(B, -1, n_kv, kv_dim_per_head).transpose(1, 2)
            Vh = V.view(B, -1, n_kv, kv_dim_per_head).transpose(1, 2)

            # Expand KV heads to match Q heads (repeat_interleave)
            if gqa:
                n_rep = nh // n_kv
                Kh = Kh.repeat_interleave(n_rep, dim=1)
                Vh = Vh.repeat_interleave(n_rep, dim=1)

            scale = head_dim ** 0.5
            hds = (F.softmax((Qh @ Kh.transpose(-2, -1)) / scale, dim=-1) @ Vh).mean(dim=2)  # [B, nh, hd]
            head_reps.append(hds.squeeze(0))

        h_dd, h_ds, h_bd = measure_sharednoise_effect(head_reps)
        h_cka = measure_cka_from_reps(head_reps)
        h_G = round(h_bd + h_cka - 1.0, 4)
    else:
        h_dd, h_ds, h_bd, h_cka, h_G = float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    result = {
        'name': name, 'nl': nl, 'nh': nh, 'n_kv': n_kv, 'd': d, 'hd': head_dim,
        'gqa': gqa, 'tied_emb': tied,
        'layer_dd': l_dd, 'layer_bd': l_bd, 'layer_cka': round(l_cka, 4), 'layer_G': l_G,
        'head_dd': h_dd, 'head_bd': h_bd, 'head_cka': round(h_cka, 4) if not np.isnan(h_cka) else 'N/A',
        'head_G': h_G,
    }
    del m; torch.cuda.empty_cache()
    return result


def main():
    print("="*60)
    print("M15: MODERN MODEL SURVEY (2023-2025)")
    print("="*60)

    results = []

    # Qwen2.5 family (2024) — cached, progressive scales
    for mid, name, use_4bit in [
        ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", False),
        ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B", True),
        ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B", True),
    ]:
        r = eval_model(mid, name, use_4bit)
        if r: results.append(r)

    # Pythia family (2023) — cached
    for mid, name in [
        ("EleutherAI/pythia-160m", "Pythia-160M"),
        ("EleutherAI/pythia-410m", "Pythia-410M"),
    ]:
        r = eval_model(mid, name, False)
        if r: results.append(r)

    # SmolLM2 (2025) — HuggingFace's modern small LM
    for mid, name in [
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B"),
    ]:
        r = eval_model(mid, name, True)
        if r: results.append(r)

    # Llama-3.2 (2024) — Meta's latest small model
    for mid, name, use_4bit in [
        ("meta-llama/Llama-3.2-1B-Instruct", "Llama-3.2-1B", True),
    ]:
        r = eval_model(mid, name, use_4bit)
        if r: results.append(r)

    # Print table
    print(f"\n{'='*80}")
    print(f"MODEL SURVEY RESULTS ({len(results)} models)")
    print(f"{'='*80}")
    hdr = f"{'Model':<20s} {'L':<4s} {'H':<4s} {'KV':<4s} {'GQA':<5s} {'Tied':<5s} {'L-dd':<10s} {'L-bd':<10s} {'H-dd':<10s} {'H-bd':<10s}"
    print(hdr); print("-"*len(hdr))
    for r in sorted(results, key=lambda x: (not x.get('gqa', False), x.get('nl', 0))):
        hdd = f"{r['head_dd']:+.3f}" if not np.isnan(r['head_dd']) else 'N/A'
        hbd = f"{r['head_bd']:.4f}" if not np.isnan(r['head_bd']) else 'N/A'
        print(f"{r['name']:<20s} {r['nl']:<4d} {r['nh']:<4d} {r['n_kv']:<4d} {str(r['gqa']):<5s} {str(r['tied_emb']):<5s} {r['layer_dd']:+.3f}     {r['layer_bd']:.4f}     {hdd:<10s} {hbd:<10s}")

    # Key insight: GQA effect
    gqa_models = [r for r in results if r.get('gqa')]
    nogqa_models = [r for r in results if not r.get('gqa') and not np.isnan(r.get('head_dd', float('nan')))]
    if gqa_models and nogqa_models:
        from scipy import stats
        gqa_dd = [r['head_dd'] for r in gqa_models if not np.isnan(r['head_dd'])]
        nogqa_dd = [r['head_dd'] for r in nogqa_models if not np.isnan(r['head_dd'])]
        if gqa_dd and nogqa_dd:
            t, p = stats.ttest_ind(gqa_dd, nogqa_dd, equal_var=False)
            print(f"\n  GQA head_dd: {np.mean(gqa_dd):+.3f} vs No-GQA: {np.mean(nogqa_dd):+.3f} (t={t:.2f}, p={p:.4f})")

    os.makedirs("/root/results", exist_ok=True)
    with open("/root/results/m15_modern.json", "w") as f: json.dump(results, f, indent=2)
    print(f"\nSaved. DONE")

if __name__ == "__main__": main()
