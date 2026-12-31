"""Latent-cell seams of a vae_bench checkpoint: seam_ratio of reconstructions vs real test images.

Usage: python seam_check.py <run_dir>/resume.pt [more.pt ...] --data <images.npy>
Each .pt is a vae_bench resume.pt (its args.json is read from the same folder). Prints seam_v/seam_h at the latent
cell (= downsampling factor) and at every halving of it down to 2 px (the 2x2 blocks of each up-sampling stage; the
last stage's are 2 px), for reconstructions and for the real images (natural images score ~1.0).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cocogoat.models.vae import VAE, VAEConfig  # noqa: E402
from cocogoat.metrics.artifacts import seam_ratio  # noqa: E402


def load(path: Path):
    args = json.loads((path.parent / "args.json").read_text())
    st = torch.load(path, map_location="cpu", weights_only=False)
    split = lambda s: tuple(int(v) for v in s.split(",")) if s else None  # noqa: E731
    cfg = VAEConfig(latent_channels=args["latent"], channels=split(args["channels"]), blocks=split(args["blocks"]),
                    mid_blocks=1, attn=bool(args["attn"]), heads=4, expansion=args["expansion"], kernel=args["kernel"],
                    decoder_channels=split(args.get("dec_channels")), decoder_blocks=split(args.get("dec_blocks")),
                    up=args.get("up", "subpixel"))
    vae = VAE(cfg)
    vae.load_state_dict(st["vae"])
    return vae.eval(), args, st.get("step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=512)
    a = ap.parse_args()
    data = np.load(a.data)
    torch.set_num_threads(1)
    for p in map(Path, a.ckpts):
        vae, args, step = load(p)
        x = torch.from_numpy(data[-args["n_test"]:][: a.n]).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.no_grad():
            rec = torch.cat([vae.decode(vae.encode(x[i:i + 64])[0]) for i in range(0, len(x), 64)]).clamp(-1, 1)
        f = vae.cfg.downsample
        row = {"ckpt": str(p), "step": step}
        for cell in [f >> i for i in range(f.bit_length()) if f >> i >= 2]:  # f, f/2, ..., 2
            for name, img in (("rec", rec), ("real", x)):
                s = seam_ratio(img, cell)
                row[f"{name}_c{cell}"] = [round(s["seam_v"], 3), round(s["seam_h"], 3)]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
