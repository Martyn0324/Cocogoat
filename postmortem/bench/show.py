import json, sys, glob
for f in sorted(glob.glob(sys.argv[1])):
    print("==", f)
    for l in open(f):
        r = json.loads(l)
        div = f" div={r['div_ema']:.2f}/{r['div_raw']:.2f}" if "div_ema" in r else ""
        if "proj_std" in r:
            div += (f" | pair std unc={r['pair_unc_std']:.2f} proj={r['pair_proj_std']:.2f} "
                    f"emb={r['emb_norm']:.1f} phi={r['phi_norm']:.1f}")
        dg = r.get('img/d_loss', 0) + r.get('img/g_loss', 0)
        print(f"{r['step']:5d} fd={r['fd']:7.1f} P={r['precision']:.2f} R={r['recall']:.2f} ovf={r['overfit_gap']:+.2f} "
              f"dfk={r['d_fake_mean']:+.2f} dstd={r['d_train_std']:.2f} "
              f"dl={r.get('img/d_loss',0):.2f} gl={r.get('img/g_loss',0):.2f} d+g={dg:.2f} gap={r.get('img/gap',0):+.2f}"
              + (f" pstd={r['img/pair_std']:.2f} lvl={r['img/logit_mean']:+.2f}" if 'img/pair_std' in r else "")
              + f"{div} t={r['elapsed']:.0f}")
