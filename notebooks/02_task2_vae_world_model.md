# Task 2: per-frame VAE + latent world model (next-frame prediction)

**Goal.** This task learns a compact latent space for video frames and a model that predicts the *next* latent from the past ones. Rolled out step by step and decoded, the predicted latents become a generated continuation of a video. Data: Colored Moving MNIST (synthetic, deterministic motion) first, then the Shelter music-video frames, both at 64x64.

**Idea.** This follows the author's ViVAE design. The VAE is strictly 2D and per-frame, with no temporal convolutions. All dynamics live in a separate transition model. The VAE is trained first and then **frozen**, so the world model regresses fixed targets. Plain MSE is then enough, with no anti-collapse regulariser.

## Stage 1: VAE (64x64 to 8x8x16 latent, f=8)

```mermaid
flowchart LR
  X[frame 64x64x3] --> STEM[conv 3x3]
  STEM --> E1["ConvNeXt blocks<br/>(depthwise 7x7 + MLP)"] --> D1["ResidualDown<br/>PixelUnshuffle + 1x1<br/>+ space-to-channel shortcut"]
  D1 --> E2[... x3 levels] --> BOT["bottleneck 8x8<br/>ConvNeXt + multi-head self-attention"]
  BOT --> MU["1x1 to mean, logvar"] --> ZS["z = mean + sigma * eps<br/>8x8x16"]
  ZS --> DEC["Decoder (mirror)<br/>ResidualUp = 1x1 + PixelShuffle<br/>+ channel-to-space shortcut"] --> XR[reconstruction]
```

The loss is the sum of these terms:
- L1 + LPIPS(VGG).
- beta·KL, with warm-up.
- An EQ-VAE term: decoding a downscaled latent must give the downscaled image, which keeps the latent smooth.
- An RpGAN patch-adversarial term after 35% of the budget, with VQGAN-style adaptive weight.

After training, the per-channel latent mean and std are stored, and the world model sees normalised latents.

## Stage 2: world model (frozen VAE)

```mermaid
flowchart LR
  subgraph In["Input per frame t (window of the last 15 frames)"]
    ZT["z_t (8x8x16)"]
    M1["EMA a=0.5 (~2 frames)"]
    M2["EMA a=0.9 (~10 frames)"]
    M3["EMA a=0.98 (~50 frames)"]
  end
  ZT & M1 & M2 & M3 --> CAT["concat channels to 64 tokens/frame"] --> LIN["linear + spatial pos + temporal pos"]
  LIN --> ST["8 x space-time block:<br/>spatial attention (within frame)<br/>causal temporal attention (per token)<br/>MLP; RMSNorm, QK-norm"]
  ST --> HEAD["zero-init head to delta"] --> NEXT["z_hat(t+1) = z_t + delta"]
```

```mermaid
flowchart TB
  CLIP["clip of 16 frames, encode, normalise"] --> NOISE["context noise sigma=0.1"]
  NOISE --> TF["teacher-forced: MSE(z_hat t+1, z t+1) for all t"]
  NOISE --> RO["self-rollout k=3 steps on 25% of batches:<br/>feed own predictions back, MSE vs truth"]
  TF & RO --> OPT["AdamW, cosine lr 3e-4 to 3e-5"]
```

The memory has two parts:
- **Very short term:** exact attention over the last 15 latents. Training clips have 16 frames and the last
  one is only a target, so temporal positions 0..14 are the ones training supervises; the window never uses
  any other position.
- **Short to medium term:** three EMA channels, which carry information beyond the window.

Task 2 does not use the surprise-gated long-term buffer from the ViVAE notes; Task 2.1 adds and tests it
(`cocogoat/models/ltm.py`, guide `02b_task2_1_ltm.md`).

## Measurement

The VAE is scored with rPSNR, rSSIM, LPIPS and rFID. The world model is scored on held-out clips, entirely inside one shot (no scene cut), at each horizon step:
- Latent MSE.
- Decoded PSNR, SSIM and LPIPS.

The best world-model checkpoint is chosen on a **validation block** cut from the end of the training frames (on
shot boundaries); the test clips only report (`report_best_val.md`; `report.md` is the final model).

Every number is compared with the **copy-last-frame baseline**: a model that has not learned motion cannot beat it. Rollouts are saved as a PNG grid and as a GIF, with real frames above the model's frames and context and generated frames marked.

## Known limitation

Rollouts degrade suddenly once they go much past the training clip length of 16 frames. The causes:
- Exposure bias: the model practises only 3 self-rollout steps in training.
- Temporal positions that were never trained (fixed after the first Colab run: the window used to be
  `eval_context + 1` frames, so every evaluation prediction came from an untrained position; see
  `postmortem/postmortem.md`).
- MSE, which averages the possible futures into blur.

Remedies to try: a rollout curriculum, relative time embeddings, a stochastic or adversarial predictor (Task 5 uses one), and the long-term memory.

## After the post-mortem (December 2026)

The world model never beat copy-last-frame on Shelter: every evaluation prediction came from a temporal position
that training never supervised, and the model memorised its 5,130 training frames. Both are fixed (the model only
sees trained positions; the checkpoint is chosen on a validation block cut from the end of the training frames).
To rerun: in Drive, rename `runs/task2/shelter/wm` (e.g. to `wm_run1`), keep the VAE, set `WM_OVERRIDE` in the
settings cell (dropout 0.1 is the default suggestion) and run cell 7. Results: `wm/report_best_val.md`. Details:
`postmortem/postmortem.md`, Task 2.
