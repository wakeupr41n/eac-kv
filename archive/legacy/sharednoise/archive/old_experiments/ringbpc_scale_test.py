"""Quick test: RingBPC at d=32 with properly scaled bn_dim"""
import sys
exec(open('/Users/liqiulin/desktop/late_reasoning/mplr/scale_verify.py').read().split("# Main")[0])

out = open("/Users/liqiulin/desktop/late_reasoning/mplr/ringbpc_scaled.txt", "w")
def p(*args, **kw):
    print(*args, **kw)
    print(*args, **kw, file=out)

data = gen_data(5, 100, 1, 50)

p("RingBPC at d=32 with scaled bn_dim")
p("="*50)
for bn in [2, 4, 6, 8, 10, 12, 16]:
    seed(42)
    al, di = run_config(f"RingBPC(bn={bn},d=32)", {
        "K":5, "T":5, "d":32, "comm_mode":"ringbpc", "bn_dim":bn, "lr":0.02
    }, data, 80, 42)
    if di:
        state = "COLLAPSED" if di["dissim"] < 0.05 else ("DIVERSE" if di["dissim"] > 0.1 else "INTERMED")
        p(f"  bn={bn:2d}: loss={al:.4f}  drift_align={di['drift_align']:.4f}  dissim={di['dissim']:.4f}  {state}")

p("\nAlso test larger K for RingBPC at d=32")
for K in [3, 5, 8]:
    seed(42)
    al, di = run_config(f"RingBPC(d=32,K={K},bn=10)", {
        "K":K, "T":5, "d":32, "comm_mode":"ringbpc", "bn_dim":10, "lr":0.02
    }, data, 80, 42)
    if di:
        state = "COLLAPSED" if di["dissim"] < 0.05 else ("DIVERSE" if di["dissim"] > 0.1 else "INTERMED")
        p(f"  K={K}: loss={al:.4f}  drift_align={di['drift_align']:.4f}  dissim={di['dissim']:.4f}  {state}")

out.close()
p("\nDone.")
