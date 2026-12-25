"""Compact view of lgan_bench logs: quality, latent spectrum, and per-critic health."""
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1])):
    print("==", f)
    for l in open(f):
        r = json.loads(l)
        crit = ""
        for c in ("img", "lat"):
            if f"{c}/d_loss" in r:
                dg = r[f"{c}/d_loss"] + r[f"{c}/g_loss"]
                crit += f" | {c} d={r[f'{c}/d_loss']:.2f} g={r[f'{c}/g_loss']:.2f} d+g={dg:.2f} gap={r[f'{c}/gap']:+.2f}"
                if f"{c}/pair_std" in r:
                    crit += f" pstd={r[f'{c}/pair_std']:.2f} lvl={r[f'{c}/logit_mean']:+.1f}"
        print(f"{r['step']:5d} fd={r['fd']:6.1f} fd_dec={r['fd_dec']:6.1f} P={r['precision']:.2f} R={r['recall']:.2f} "
              f"hf={r['hf_fake']:.2f}/{r['hf_real']:.2f} ot={r.get('ot', 0):.2f}{crit} t={r['elapsed']:.0f}")
