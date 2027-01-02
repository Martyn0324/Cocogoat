# Task 3: latent GAN, `z -> G -> z' -> Decoder -> fake image -> D`

**Goal.** This task builds a class-conditional GAN whose generator works in the latent space of a VAE (its encoder frozen; since 2 January 2027 its decoder trains with the generator). The data is the same Genshin set and the same CLIP pseudo-classes as Task 1, so its numbers are directly comparable.

**Idea.** Two failure modes are typical of latent GANs, and both are designed out:
1. **The discriminator wins on VAE blur.** If D compares decoded fakes with *raw* reals through a frozen decoder, it can always spot the decoder's blur, which G cannot fix (on the post-mortem's bench the critic's gap kept growing). The first design had the image critic compare `Dec(z')` with *decoded reals* `Dec(E(x))`. Since 2 January 2027 the critic sees the real images and the decoder trains too, anchored to its reconstructions, so the blur can be fixed ("Decoder fine-tuning" below).
2. **G drifts off the latent manifold.** Off-manifold latents decode to look-alike images. A second, latent critic judges `z'` against real posterior latents.

## Architecture

```mermaid
flowchart LR
  subgraph Pre["Stage 1 (encoder frozen after training)"]
    X[real image] --> ENC[VAE encoder, as in Task 2] --> ZR["z_real 8x8x16 (normalised)"]
  end
  subgraph Gen["Latent generator"]
    N["spatial noise z 8x8x16"] --> BLK["isotropic stack at 8x8:<br/>depthwise inverted bottleneck<br/>+ self-attention, FiLM(w)"]
    G0["global noise + class c to mapping MLP to w"] -.-> BLK
    BLK --> RES["z' = z + G(z, c)"]
  end
  RES --> DL["latent critic D_lat<br/>z' vs z_real"]
  ZR --> DL
  RES --> DEC["decoder (fine-tuned)"] --> FI["fake = Dec(z')"]
  ZR -.->|"anchor: L1 + LPIPS vs the image"| DEC
  X --> RI["real image (mirrored like its latent)"]
  FI & RI --> DA[DiffAugment] --> DI["image critic D_img<br/>(Task 1 D, projection on c)"]
```

## Optimisation

```mermaid
flowchart TB
  DI["D_img: RpGAN + R1/R2 (gamma 2, held)"] --> LG
  DL["D_lat: RpGAN + R1/R2 (gamma 1, held)"] --> LG
  OT["OT penalty lambda * ||z' - z||^2<br/>(lambda 0.1 to 0.01)"] --> LG
  LG["G loss = adv_img + 1.0 * adv_lat + OT"] --> EMA[EMA G]
  LG -.->|"its image-critic gradient, scaled by w"| DD
  AN["anchor: L1 + LPIPS on posterior samples<br/>of training images (not the VAE holdout)"] --> DD
  DD["decoder update (AdamW 2e-5)<br/>w = dec_adv x |grad anchor| / |grad adv| at its last layer"]
```

The OT penalty biases G towards the shortest map from noise to data. Its source is Adversarial Flow Models (Lin et al.). The idea is that this makes the adversarial game better posed.

## Measurement

FID, KID, precision and recall of `Dec(G(z))` are measured against:
- the real images, which is comparable with Task 1;
- the decoded reals (by the VAE's own decoder);
- the VAE's own rFID, the floor that any latent model inherits (again its own decoder).

With the fine-tuned decoder, each evaluation also scores its reconstructions of the VAE's held-out images:
`rec_fid` and `rec_psnr`, beside the VAE's own decoder's `rec_fid_start` and `rec_psnr_start`. The anchor never
trains on those images, and no checkpoint is chosen on them (the best checkpoint is chosen on FID vs reals). It
also decodes the same generated latents with the VAE's own decoder and scores them the same way: `dec0_fid`,
`dec0_kid_x1000`, `dec0_precision`, `dec0_recall`.

## After the post-mortem (December 2026)

The image critic diverged once its R1/R2 weight decayed (gamma 2 -> 0.2), and training stalled from 11.8k steps:
gamma_img = 2.0 and gamma_lat = 1.0 are now held constant (the default). On a small CPU latent-GAN bench the decayed
schedule stalled at the same point of its schedule (~75%) and ended 6% behind the held one. The VAE decoder caps
FID against real images, so retrain in a new `RUN_DIR` with the longest VAE budget you can afford, keeping the
VAE's adversarial weight at 0.1 (`postmortem/postmortem.md`, Task 3). The VAE's decoder now up-samples by
resize-convolution (`up="resize"`). On a 64 px bench it had no latent-cell seams and was sharper than the old
sub-pixel decoder, at equal steps and at equal compute. The VAE also trains on 32 px random crops of the 64 px
images: about 3x fewer FLOPs per step, so about 3x more steps in the same budget (evaluation, samples and latent
statistics use whole images). On a bench VAE with Task 3's latent shape, crops beat whole images at equal compute;
`OVERRIDE = '{"vae_stage": {"vae_crop": 0}}'` turns them off. The best periodic checkpoint is now exported with a
full 50k evaluation (`gan/G_ema_best.pt`, `gan/samples/best.png`); the final evaluation no longer competes with it
for "best".

## Decoder fine-tuning (2 January 2027)

**What changed.** The GAN stage now trains the decoder with the generator (`dec_ft`, encoder frozen) against an
image critic that sees the real images (`img_real = "pixels"`). The decoder's gradient from the generator's
samples is rescaled at its last layer to `dec_adv` times a reconstruction anchor's (L1 + LPIPS on posterior
samples of the training images, as in the VAE's own training), and the anchor's gradient is added. `dec_adv` is
one value (a constant) or two (a cosine from the first at the start to the second at the end). The default is
the constant 0.1, the VAE's own adversarial weight. A bench arm with a ramp from 0 to 0.2 (F4, the same average
weight) ended at 0.95x the constant's FD, inside the +-10% band that counts as no difference, so the constant
stays.

**Why, and what the bench showed.** The decoder caps image quality: its rFID is the floor of FID vs reals. On
the post-mortem's CPU bench (`postmortem/postmortem.md`, Task 3 root cause 2 (g)) the fine-tuned decoder
reconstructed held-out images better (reconstruction FD 209 -> 155, PSNR +1.2 dB), but the generated samples it
decoded scored worse (FD 1.24x the frozen-decoder control's at 4000 steps). The anchor alone did most of that,
and the bench did not reach convergence. The user adopted fine-tuning anyway: the decoder is the bottleneck,
it was improving, and the generator cannot get past it alone. At this task's scale the effect is not measured.

**What to watch.** `rec_fid` / `rec_psnr` against `rec_fid_start` / `rec_psnr_start`: the decoder must not get
worse at reconstruction. `fid` (vs reals) is the verdict, as before. `dec0_fid` is the bench's decoder swap at
this scale: if `fid` stays above it, the tuned decoder renders the generator's samples worse than the VAE's own
decoder would (on the bench: FD 15-20% higher at step 4,000, and the gap did not close from step 2,500 to
4,000). Whether it closes over a longer run is not known.

**Using the results.** `gan/G_ema_best.pt` and `gan/G_ema_final.pt` hold the decoder their generator trained with
(key `decoder`); `fid` and the sample grids come from it. If `dec0_fid` ends below `fid`, the VAE's own decoder
renders that generator's samples better, by FID against the same real images (the whole dataset, as for the best
checkpoint). A run resumed from a checkpoint keeps that decoder.

**Cost.** About 1.2x the FLOPs per step (estimate, `postmortem/bench/task3_cost.py`: ~108 vs ~90 GFLOPs per
sample): the real images replace two decodes of real latents, and the anchor adds a decoder pass and LPIPS.
Each evaluation decodes its samples twice (`dec0_*`: one more decoder and feature pass per sample).
Expect fewer steps in the same `GAN_HOURS`; the GPU's speed is not measured.

**Turning it off.** `OVERRIDE = '{"img_real": "decoded", "dec_ft": false}'` runs the frozen-decoder stage exactly
as before.
