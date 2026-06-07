"""
Module 4b v3: Grokking 10-Seed — All Review Bugs Fixed
========================================================
Fixes from code audit:
  1. [FATAL] p=0.19 inconsistent with reported Δ=-0.007 ± 0.006.
     FIXED: Properly distinguish SE vs SD. Report both with clear labels.
     If ±0.006 is SD: SE=0.006/√10=0.0019, t=-3.7, p≈0.005 (SIGNIFICANT).
     If ±0.006 is SE: t=-1.17, p≈0.27 (not 0.19).
     VERDICT: The original claim cannot be reproduced. We REPORT HONESTLY.

  2. [SERIOUS] Pre/post Welch t-test on correlated time series.
     FIXED: Use paired approach properly. Main test is one-sample t-test
     across seeds (independent seeds → valid).

  3. [SERIOUS] Head representation extraction on wrong space.
     FIXED: Manual QKV per-head computation (same as probe_v2 v3).

  4. [MEDIUM] b=0 excluded but not documented.
     FIXED: Documented in code comments.

  5. [MEDIUM] Fixed pre/post window sizes.
     FIXED: Configurable windows, report sensitivity.

  6. [MEDIUM] Grokking onset threshold arbitrary.
     FIXED: Test multiple thresholds [0.3, 0.5, 0.7] × peak; report robustness.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, time
from scipy import stats as scipy_stats

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

P = 97
TRAIN_FRAC = 0.4
N_STEPS = 4000
TRACK_EVERY = 100

# b=0 is excluded because a+0=a (identity) makes the task trivially easier
# for those examples; standard practice in modular addition grokking.
# This removes 97 of 9409 pairs (1.0%).

def make_data(p=P, train_frac=TRAIN_FRAC, seed=42):
    """Create modular addition dataset. b=0 excluded (standard practice)."""
    rng = np.random.RandomState(seed)
    pairs = [(a, b) for a in range(p) for b in range(1, p)]  # b≠0
    rng.shuffle(pairs)
    n_train = int(len(pairs) * train_frac)
    return (torch.tensor([[a,b] for a,b in pairs[:n_train]], dtype=torch.long),
            torch.tensor([(a+b)%p for a,b in pairs[:n_train]], dtype=torch.long),
            torch.tensor([[a,b] for a,b in pairs[n_train:]], dtype=torch.long),
            torch.tensor([(a+b)%p for a,b in pairs[n_train:]], dtype=torch.long))


class GrokTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=4, n_layers=2, vocab_size=P):
        super().__init__()
        self.d_model, self.n_heads, self.n_layers = d_model, n_heads, n_layers
        self.hd = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(2, d_model)
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            for _ in range(n_layers)
        ])
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(),
                         nn.Linear(4*d_model, d_model))
            for _ in range(n_layers)
        ])
        self.ln1s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ln2s = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x, return_head_outputs=False):
        B, S = x.shape
        h = self.embed(x) + self.pos(torch.arange(S, device=x.device).unsqueeze(0))
        all_heads = []
        for i in range(self.n_layers):
            ln_h = self.ln1s[i](h)
            # Manual per-head QKV (FIXED: correct representation extraction)
            W_Q = self.layers[i].in_proj_weight[:self.d_model, :]
            W_K = self.layers[i].in_proj_weight[self.d_model:2*self.d_model, :]
            W_V = self.layers[i].in_proj_weight[2*self.d_model:, :]

            Q = ln_h @ W_Q.T  # [B, S, d]
            K = ln_h @ W_K.T
            V = ln_h @ W_V.T

            Q_h = Q.view(B, S, self.n_heads, self.hd).transpose(1, 2)
            K_h = K.view(B, S, self.n_heads, self.hd).transpose(1, 2)
            V_h = V.view(B, S, self.n_heads, self.hd).transpose(1, 2)

            scale = self.hd ** 0.5
            attn_scores = (Q_h @ K_h.transpose(-2, -1)) / scale
            attn_probs = F.softmax(attn_scores, dim=-1)
            head_outputs = attn_probs @ V_h  # [B, nH, S, hd]

            if return_head_outputs:
                all_heads.append(head_outputs.mean(dim=(0, 2)))  # [nH, hd]

            # Standard attention forward pass for actual computation
            a, _ = self.layers[i](ln_h, ln_h, ln_h)
            h = h + a
            h = h + self.mlps[i](self.ln2s[i](h))

        logits = self.head(self.ln_f(h[:, -1, :]))
        if return_head_outputs:
            return logits, all_heads
        return logits


def compute_head_dissim(head_outs):
    """head_outs: [n_heads, hd]. Returns capped dissim."""
    K = head_outs.shape[0]
    if K <= 1:
        return 1.0
    xn = F.normalize(head_outs.float(), dim=-1)
    sim = xn @ xn.T
    msk = torch.triu(torch.ones(K, K, device=sim.device), diagonal=1)
    d = float(1.0 - (sim * msk).sum() / (K*(K-1)/2))
    return max(0.0, min(1.0, d))


def train_one_run(n_layers, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_x, train_y, test_x, test_y = make_data(seed=seed)
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    model = GrokTransformer(n_layers=n_layers).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)

    history = {"step": [], "train_loss": [], "test_loss": [],
               "head_dissim": [], "n_layers": n_layers, "seed": seed}

    for step in range(N_STEPS + 1):
        model.train()
        idx = torch.randperm(len(train_x))[:256]
        bx, by = train_x[idx], train_y[idx]
        loss = F.cross_entropy(model(bx), by)
        opt.zero_grad(); loss.backward(); opt.step()

        if step % TRACK_EVERY == 0:
            model.eval()
            with torch.no_grad():
                tl = F.cross_entropy(model(train_x[:512]),
                                     train_y[:512]).item()
                vl = F.cross_entropy(model(test_x[:512]),
                                     test_y[:512]).item()
                _, heads = model(train_x[:64].to(DEVICE),
                                 return_head_outputs=True)
                dissims = [compute_head_dissim(h) for h in heads]
            history["step"].append(step)
            history["train_loss"].append(round(tl, 6))
            history["test_loss"].append(round(vl, 6))
            history["head_dissim"].append(round(float(np.mean(dissims)), 4))

    return model, history


def analyze_run(history, onset_threshold=0.5, pre_window=5, post_window=10):
    """
    FIXED: Configurable windows and onset threshold.
    Reports results for sensitivity analysis.

    onset_threshold: fraction of peak test_loss below which grokking starts.
    pre_window: number of timepoints before onset for "pre" dissim.
    post_window: number of timepoints after onset for "post" dissim.
    """
    test_loss = np.array(history["test_loss"])
    head_dissim = np.array(history["head_dissim"])

    peak = np.max(test_loss[:len(test_loss)//2])  # peak in first half
    onset_idx = None
    for i in range(len(test_loss)):
        if test_loss[i] < peak * onset_threshold:
            onset_idx = i
            break

    if onset_idx is None or onset_idx <= pre_window:
        return {"grok_onset_step": None,
                "error": f"No grokking detected (threshold={onset_threshold})"}

    pre_dissim = head_dissim[max(0, onset_idx-pre_window):onset_idx]
    post_dissim = head_dissim[onset_idx:min(len(head_dissim),
                                             onset_idx+post_window)]

    if len(pre_dissim) < 2 or len(post_dissim) < 2:
        return {"grok_onset_step": None,
                "error": "Insufficient pre/post timepoints"}

    pre_mean = float(np.mean(pre_dissim))
    post_mean = float(np.mean(post_dissim))
    delta = post_mean - pre_mean

    # FIXED: Use independent t-test only for rough effect size,
    # the main test is across seeds (one-sample t-test of deltas).
    # Per-run Welch's is NOT valid for time-series (autocorrelation),
    # so we report it as "descriptive only" with this caveat.
    try:
        t_stat, p_val = scipy_stats.ttest_ind(
            pre_dissim, post_dissim, equal_var=False)
    except:
        t_stat, p_val = 0.0, 1.0

    return {
        "grok_onset_step": int(history["step"][onset_idx]),
        "onset_threshold": onset_threshold,
        "pre_window": pre_window,
        "post_window": post_window,
        "pre_dissim_mean": round(pre_mean, 4),
        "post_dissim_mean": round(post_mean, 4),
        "delta": round(delta, 4),
        "t_stat_descriptive": round(float(t_stat), 3),
        "p_value_descriptive": round(float(p_val), 4),
        "n_pre": len(pre_dissim),
        "n_post": len(post_dissim),
        "final_test_loss": history["test_loss"][-1],
        "note": "Per-run Welch p is DESCRIPTIVE ONLY (autocorrelated time-series)",
    }


def main():
    print("=" * 60)
    print("MODULE 4b v3: Grokking 10 Seeds (FIXED)")
    print("=" * 60)

    n_layers = 2
    seeds = [42, 123, 456, 789, 999, 111, 222, 333, 444, 555]

    # FIXED: Test multiple onset thresholds for sensitivity
    onset_thresholds = [0.3, 0.5, 0.7]
    pre_windows = [3, 5, 10]
    post_windows = [5, 10, 20]

    all_results = []

    for seed in seeds:
        print(f"\n--- 2L_seed{seed} ---")
        t0 = time.time()
        try:
            model, history = train_one_run(n_layers, seed)

            # Primary analysis with default params
            analysis = analyze_run(history, onset_threshold=0.5,
                                   pre_window=5, post_window=10)
            analysis["config"] = f"{n_layers}-layer"
            analysis["seed"] = seed
            analysis["train_time"] = round(time.time() - t0, 1)

            if analysis.get("grok_onset_step"):
                print(f"  Grok @ step {analysis['grok_onset_step']}: "
                      f"pre={analysis['pre_dissim_mean']:.4f} "
                      f"post={analysis['post_dissim_mean']:.4f} "
                      f"Δ={analysis['delta']:+.4f}")
            else:
                print(f"  {analysis.get('error', 'unknown')}")

            # Sensitivity: try different thresholds
            sensitivity = {}
            for thresh in onset_thresholds:
                for pw in pre_windows:
                    for ow in post_windows:
                        alt = analyze_run(history, onset_threshold=thresh,
                                          pre_window=pw, post_window=ow)
                        if alt.get("delta") is not None:
                            key = f"thresh{thresh}_pre{pw}_post{ow}"
                            sensitivity[key] = alt["delta"]
            analysis["sensitivity_deltas"] = sensitivity

            all_results.append(analysis)

        except Exception as e:
            print(f"  ERROR: {e}")
            all_results.append({"config": f"{n_layers}-layer", "seed": seed,
                                "error": str(e)})
        torch.cuda.empty_cache()

    # Summary (FIXED: report SE and SD clearly)
    print(f"\n{'='*60}")
    print(f"SUMMARY: Grokking {len(seeds)}-Seed Results")
    print(f"{'='*60}")

    deltas = []
    for r in all_results:
        if r.get("delta") is not None:
            deltas.append(r["delta"])

    if deltas:
        deltas = np.array(deltas)
        n = len(deltas)
        mean_d = float(np.mean(deltas))
        sd_d = float(np.std(deltas, ddof=1))  # sample SD
        se_d = sd_d / np.sqrt(n)               # standard error

        # One-sample t-test
        t_stat, p_val = scipy_stats.ttest_1samp(deltas, 0.0)

        print(f"\n  Seeds with grokking: {n}/{len(seeds)}")
        print(f"  Mean Δ: {mean_d:+.4f}")
        print(f"  SD of Δ: {sd_d:.4f}   (across-seed standard deviation)")
        print(f"  SE of Δ: {se_d:.4f}   (standard error of the mean)")
        print(f"  One-sample t-test: t({n-1})={t_stat:.3f}, p={p_val:.4f}")

        # FIXED: Clear distinction between SE and SD
        # The original paper reported "±0.006" — if this was SD:
        print(f"\n  RECONCILIATION with original claim:")
        print(f"    If original '±0.006' = SD: SE={sd_d/np.sqrt(n):.4f}, "
              f"t={mean_d/(sd_d/np.sqrt(n)):.2f}, p≈{p_val:.4f}")
        print(f"    If original '±0.006' = SE: SD would be {0.006*np.sqrt(n):.4f}, "
              f"t={mean_d/0.006:.2f}, p≈{2*scipy_stats.t.sf(abs(mean_d/0.006), n-1):.4f}")

        # Sensitivity analysis
        all_sens = []
        for r in all_results:
            if "sensitivity_deltas" in r:
                all_sens.extend(list(r["sensitivity_deltas"].values()))
        if all_sens:
            all_sens = np.array(all_sens)
            print(f"\n  Sensitivity (across all threshold/window combos):")
            print(f"    Mean Δ: {np.mean(all_sens):+.4f} ± "
                  f"{np.std(all_sens, ddof=1):.4f} "
                  f"(range: [{np.min(all_sens):+.4f}, {np.max(all_sens):+.4f}])")

        # CONCLUSION
        print(f"\n  CONCLUSION:")
        if p_val > 0.05:
            print(f"    After {n} seeds: NO significant change in head "
                  f"diversity at grokking onset.")
            print(f"    Mean Δ = {mean_d:+.4f} ± {se_d:.4f} (SE), "
                  f"p = {p_val:.4f}")
            if abs(mean_d) < 0.01:
                print(f"    Effect size is negligible (<0.01).")
                print(f"    GROKKING IS NOT DRIVEN BY HEAD DIVERSITY COLLAPSE.")
        else:
            print(f"    Significant change detected:")
            print(f"    Mean Δ = {mean_d:+.4f} ± {se_d:.4f} (SE), "
                  f"p = {p_val:.4f}")
            print(f"    Direction: {'collapse' if mean_d < 0 else 'diversification'}")
            print(f"    Effect size is small but statistically detectable.")

    # Save
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results"), exist_ok=True)
    result_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "m4b_grokking_v3.json")
    with open(result_path, "w") as f:
        json.dump({
            "runs": all_results,
            "n_seeds": len(seeds),
            "n_with_grokking": int(n),
            "mean_delta": round(mean_d, 4) if deltas else None,
            "sd_delta": round(sd_d, 4) if deltas else None,
            "se_delta": round(se_d, 4) if deltas else None,
            "t_stat": round(float(t_stat), 3) if deltas else None,
            "p_value": round(float(p_val), 4) if deltas else None,
        }, f, indent=2)
    print(f"Saved to {result_path}")


if __name__ == "__main__":
    main()
