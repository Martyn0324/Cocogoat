# Cocogoat post-mortem (December 2026)

Status: in progress. Sections marked OPEN are still being tested.

## How this was done

- Evidence: the metrics, samples and logs each Colab run wrote to Drive (Tasks 1-5, Task 2.1).
- Method: one hypothesis at a time, tested with the smallest experiment that can falsify it, on CPU, with the
  project's own modules. Small benches (32 px GAN, 64 px VAE, latent GAN) cannot reproduce everything a
  3-hour GPU run does; where they could not, this report says so.

## Results at a glance

| Task | Best result | What went wrong | Root cause | Fix |
|---|---|---|---|---|
| 1. GAN 64 px | FID 40.3 (50k) at 8.8k steps, then collapse to FID 169 | Within-class mode collapse after ~9k steps | OPEN (leading: conditioning with few images per class) | OPEN |
| 2. VAE + world model | WM worse than "copy last frame" at t+1..t+5 | Over-fitting: train MSE 0.002 vs test 0.039 | 19M params on 5,130 frames | OPEN |
| 2.1 Long-term memory | No measurable difference | Comparison had no confidence intervals | - | Paired bootstrap CIs added |
| 3. Latent GAN | FID 64.8 vs real, 27.2 vs decoded reals | Image critic diverged after 10k steps; training stalled | OPEN (leading: gamma_img decayed to 0.2 with aug p > 0.5) | OPEN |
| 4. 1024 px GAN | FID_1024 11.4 | Super-resolution stage weak (+0.7 dB over bicubic) | 1.09M-param SR net | OPEN |
| 5. World GAN 1024 | Never trained | CUDA out of memory on the first batch | 3.1 GB of saved activations per clip (100 GB at batch 32) | Fixed: gradient checkpointing, 0.51 GB per clip |

## Task 1

Evidence (Colab, 27k steps, batch 256):
- FID(10k): 79.7 (2.9k) -> 52.8 (5.8k) -> 42.2 (8.8k, best; 50k FID 40.3) -> 43.7 -> 63.6 -> 98.5 -> 152.5 -> 173 -> 168.7.
- Recall fell from 0.115 (8.8k) to 0 (end). In the final grid every class row is one image repeated: the
  generator stopped using z within each class.
- From ~8.5k steps the sum of critic and generator losses rose from 1.7 to 5.7 while the mean logit gap stayed
  near 0: the critic's verdicts on single images grew extreme without becoming more correct.

Hypotheses tested and rejected:
- R1/R2 weight decay: the run held gamma at 2.0 the whole time (a guard fired at step 100) and still collapsed.
- Lazy regularisation (every 8 steps) weakening R1: a toy with Adam (beta1 = 0) reaches the same equilibrium for
  k = 4, 8, 16 (ratio 1.00).
- bf16 penalty: R1+R2 parameter gradient in bf16 vs fp32 on the real Task 1 critic: cosine 0.9995, 3% relative
  error. Too small to matter.
- The CUDA-only depthwise "shift" path used on regularisation steps: identical to the native convolution in fp32
  (relative error 1e-4).
- An unconditional 32 px bench (same trainer, critic, schedules, augmentation) does not collapse in 6000 steps.

OPEN: conditioning. Shahbazi et al. (ICLR 2022, arXiv 2201.06578) report that class-conditional GANs trained with
few images per class collapse within classes while unconditional ones on the same data do not, and fix it by
starting unconditional and phasing the condition in. Bench runs: 20 and 100 pseudo-classes on 2,000 images vs the
unconditional baseline.

## Task 3

Evidence (Colab, 15.9k steps):
- Latent statistics of fakes match the data throughout (mean 0.00, std 1.00, same batch diversity): no collapse.
  Per-class sample grids are diverse; quality is the problem.
- FID vs decoded reals: 56.5 (3.9k) -> 37.3 (7.8k) -> 27.1 (11.8k) -> 28.4 (15.7k). Training stopped improving at
  11.8k.
- Image critic: loss sum 1.6-1.7 until 6k, then 1.9-2.7 (6k-10k, gamma_img 0.87 -> 0.45), then 5.5, 10, 16,
  13, 39, 101 (gamma_img 0.36 -> 0.20, aug p 0.50 -> 0.60). Latent critic: gap rose steadily 0.55 -> 2.52.
- The image critic compares decoded reals with decoded fakes, so it cannot win by spotting VAE blur (checked in
  the code).
- The two critics shared the R1/R2 decay (to 10% of the start) and the augmentation ramp (p 0.2 -> 0.6), yet
  behaved oppositely. Latent critic (translation only): critic loss fell steadily 0.5 -> 0.11, gap rose
  smoothly to 2.9. Image critic (colour + translation + cutout): critic loss rose past chance (0.693) from 9k
  steps, then 2-23, with generator-loss spikes of 19.5 and 145 and the gap changing sign between log lines,
  i.e. single optimiser steps moved its logits by ~100. Low gamma alone does not explain the difference; the
  pixel critic with colour/cutout augmentation at high p does. Task 1 (gamma held at 2) shows the same
  signature, milder (critic loss 2-3.4 at gap ~0 from 11k steps), before its collapse.
- Decoder ceiling (vae_metrics.json of the run): PSNR 25.5, LPIPS 0.096, rFID 33.3 at n = 2000. The best
  generator FID against reals was 63.8, so the decoder alone accounts for a large share of it. The decoder's
  adversarial term was ineffective: its adaptive weight settled at 0.005-0.01 and its critic kept winning (VAE
  critic generator loss 1.6 -> 4.4). The base weight is 0.1; the LDM KL-autoencoder configs use 0.5
  (autoencoder_kl_32x32x4.yaml and _64x64x3.yaml: disc_weight 0.5, kl_weight 1e-6, disc_start 50001).
  Evaluations now report the decoder ceiling at the evaluation's own sample size (vae_floor_*).

Numerical hygiene found while reading the trainer: RpGAN only sees real-fake logit differences, so nothing
anchors the critic's output level (ProGAN added a drift penalty for the same property of WGAN). The Colab runs
evaluated the critic head in bf16 (8 significant bits): with a drifted level, rounding noise swamps the
differences (test: level 1000 -> rounding error 1.8 against a signal spread of 2.4). The head now runs in fp32
(error 0.035; compiles under torch.compile) and the trainer logs the logit level and the pair spread, so the
next run shows whether drift happened. The Colab logs did not record the level, so whether it contributed to
the failures above is unknown.

OPEN: bench A/B of gamma decayed vs held (running); VAE adversarial weight 0.1 vs 0.5 (running, forked from
one step-1000 checkpoint so only the weight differs); OT term on/off; VAE f8 vs f4.

## Task 5

VAE (task5/vae/vae_metrics.json): PSNR 25.7, LPIPS 0.187, rFID 51.2 (n = 2000), and visible horizontal seams at
latent-cell boundaries (row-boundary jumps 1.34x the rest; columns 0.95x; real frames 1.01x). The up-sampling
shortcut (channel repeat, then pixel shuffle; DC-AE style) treats rows and columns differently when it halves
the channels: the two columns of each 2x2 block are copies, the two rows come from different channels. The
encoder's shortcut mirrors this. A bench VAE early in training shows the column version of the artifact
(column-boundary jumps 1.45x, rows 0.94x); that the asymmetry causes the trained Task 5 row seams is not shown.

The world-GAN stage ran out of memory on the first batch even with one training clip. Measured on CPU with a
saved-tensor meter on the real configs, per clip in bf16: G 0.19 GB, world-model rollout 2.25 GB, 256 px decode
0.57 GB, critic 0.12 GB = 3.1 GB (100 GB at batch 32; the GPU has 95 GB). The rollout re-runs the whole window
with gradients at every step. Fix: gradient checkpointing of the world-model blocks and the decoder blocks
(identical outputs and gradients, tested): 0.51 GB per clip, 16 GB at batch 32.

## Task 2 / 2.1

- The "copy last frame" baseline used real pixels (49 dB at t+1), which no latent model can reach since the VAE
  alone tops out at 30 dB. The baseline now decodes the copied latent with the same VAE; the pixel copy is kept
  as a labelled reference.
- Task 2.1 differences between the arms were within noise; the comparison now reports paired bootstrap 95%
  confidence intervals over held-out clips (they cover clip noise only: one training run per arm).
- OPEN: the world model over-fits (train MSE 0.002 vs test 0.039).

## Other fixes

- lpips ships its calibration weights in the legacy torch format, which torch >= 2.6 refuses under the
  weights_only default; build_lpips loads them explicitly (tested).
