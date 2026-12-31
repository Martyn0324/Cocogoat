"""Export a vae_bench resume.pt (mid-training) to the vae.pt format load_vae reads, with fitted latent stats."""
import argparse, dataclasses, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/user/Cocogoat")
from cocogoat.models.vae import VAE, VAEConfig

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/tmp/claude-0/s/371080440901/scratchpad/data/anime64.npy")
a = ap.parse_args()
run = Path(a.run)
args = json.loads((run / "args.json").read_text())
st = torch.load(run / "resume.pt", weights_only=False)
vcfg = VAEConfig(latent_channels=args["latent"], channels=tuple(int(c) for c in args["channels"].split(",")),
                 blocks=tuple(int(b) for b in args["blocks"].split(",")), mid_blocks=1, attn=bool(args["attn"]),
                 heads=4, expansion=args["expansion"], kernel=args["kernel"],
                 decoder_channels=tuple(int(c) for c in args["dec_channels"].split(",")) if args.get("dec_channels") else None,
                 decoder_blocks=tuple(int(b) for b in args["dec_blocks"].split(",")) if args.get("dec_blocks") else None,
                 up=args.get("up", "subpixel"))
vae = VAE(vcfg); vae.load_state_dict(st["vae"]); vae.eval()
x = torch.from_numpy(np.load(a.data)[: -args["n_test"]][:4000]).permute(0, 3, 1, 2).float() / 127.5 - 1
with torch.no_grad():
    vae.fit_latent_stats(x[i:i + 500] for i in range(0, 4000, 500))
torch.save({"vae": vae.state_dict(), "vae_config": dataclasses.asdict(vcfg)}, a.out)
print(f"exported step {st['step']} -> {a.out}")
