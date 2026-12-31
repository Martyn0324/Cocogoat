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

OPEN: conditioning. Shahbazi et al., "Collapse by Conditioning: Training Class-conditional GANs with Limited
Data" (arXiv 2201.06578, ICLR 2022): with few images per class (their sets: 20 classes x ~100 images), conditional
GANs collapse within classes where unconditional ones do not; they start unconditional and phase the condition in:
G(S(z) + lambda_t E(c)), critic loss L_uc + lambda_t L_c with separate unconditional and class branches, lambda_t
ramping 0 -> 1 linearly between T_s and T_e (verified on the arXiv HTML; the units of T_s = 2k, T_e = 4k are not
stated there). Evidence against it being Task 1's cause: Task 1 had 45,935 images in 100 CLIP k-means classes
(~460 per class on average, unequal), above the paper's regime, and Task 3 trained on the same images and labels
without within-class collapse. Bench: k-means pseudo-classes on 2,000 images, conditional control vs transitional
(two-branch objective as in the paper).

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
- VAE training log (2 h, batch 128): 39.5k steps; throughput halves when the adversarial term starts (8.1 -> 4.1
  it/s at 35% of the budget), so the last 65% of the time buys ~19k steps. Training LPIPS was still falling at the
  end (0.0995 at 20k -> 0.076 at 39.5k, learning rate already at its 2e-5 floor): a longer budget would help; by
  how much is a Colab question. The KL term is small (~3% of the loss; posterior std ~1% of the latent std), so it
  is not a blur source.

Numerical hygiene found while reading the trainer: RpGAN only sees real-fake logit differences, so nothing
anchors the critic's output level (ProGAN added a drift penalty for the same property of WGAN). The Colab runs
evaluated the critic head in bf16 (8 significant bits): with a drifted level, rounding noise swamps the
differences (test: level 1000 -> rounding error 1.8 against a signal spread of 2.4). The head now runs in fp32
(error 0.035; compiles under torch.compile) and the trainer logs the logit level and the pair spread, so the
next run shows whether drift happened. The Colab logs did not record the level, so whether it contributed to
the failures above is unknown.

OPEN: bench A/B of gamma decayed vs held (running); VAE adversarial weight 0.1 vs 0.5 (running, forked from
one step-1000 checkpoint so only the weight differs); OT term on/off; VAE f8 vs f4.

## Task 4

Base 256 px stage (FID 53.4 at 1 h -> 35.1 -> 22.9 -> 17.4 -> 14.8 -> 12.3 -> 11.15 -> final 11.06): still
improving at the end, so its budget, not a defect, set the result. Critic logs (gamma_pix 30 -> 3, gamma_proj
1 -> 0.1): pixel critic d_loss 0.25-0.4 early and 0.6-1.6 late (one spike of 2.9 at 31k), no divergence; the
projection critic wins throughout (d_loss ~0.01, gap 5-7). Unlike Task 3, the pixel gamma never goes below 3, so
there is no evidence for changing these schedules.

Super-resolution stage (SRNet 1.09M parameters, critic 4.03M; 14,500 train / 500 validation images): validation
PSNR 35.29 dB at step 8,073 against 34.02 for bicubic, then 34.4-34.9 once the adversarial term ramped up, final
34.71; LPIPS flat at 0.167-0.170 (bicubic 0.304); training L1 flat at 0.025-0.033 from step 1k. A loss that
stops falling after 1k steps points at capacity (or an over-hard degradation pipeline), not at the critic.
OPEN: bench/sr_bench.py (16 -> 64 px, same SRNet and degrade()) default vs wider, and degradation off.

## Task 5

VAE (task5/vae/vae_metrics.json): PSNR 25.7, LPIPS 0.187, rFID 51.2 (n = 2000), and visible horizontal seams at
latent-cell boundaries (row-boundary jumps 1.34x the rest; columns 0.95x; real frames 1.01x). Its log shows why
it is the weakest VAE of the project: at 256 px it ran 1.3-1.8 it/s and got 7,500 steps in its 1.5 h, against
39.5k steps for Task 3's VAE (same architecture, 64 px). Training LPIPS was still falling ~0.01 per 500 steps at
the end (0.213 at 4k -> 0.164 at 7.5k) with the learning rate already at its floor: undertrained.
Seams: the up-sampling shortcut (channel repeat, then pixel shuffle; DC-AE style) treats rows and columns
differently when it halves the channels (the two columns of each 2x2 block are copies, the two rows come from
different channels). Bench VAEs show strong seams early in training, in either direction (one run: columns
1.45x at step 1000; the current run: rows 1.33x at step 1000, matching Task 5), while Task 3's VAE ends nearly
clean (1.05/1.07) after 39.5k steps. OPEN-SEAMS (bench checkpoints at 2000/3000 steps).

The world-GAN stage ran out of memory on the first batch even with one training clip. Measured on CPU with a
saved-tensor meter on the real configs, per clip in bf16: G 0.19 GB, world-model rollout 2.25 GB, 256 px decode
0.57 GB, critic 0.12 GB = 3.1 GB (100 GB at batch 32; the GPU has 95 GB). The rollout re-runs the whole window
with gradients at every step. Fix: gradient checkpointing of the world-model blocks and the decoder blocks
(identical outputs and gradients, tested): 0.51 GB per clip, 16 GB at batch 32.

## Task 2 / 2.1

Evidence (Colab, Shelter, 17.2k steps): held-out t+1 latent MSE 0.028 at the first evaluation (2.1k steps), rising
to 0.039; copying the last frame scores 0.0197. Training MSE fell 0.016 -> 0.002. The model is residual with a
zero-initialised head (it starts as "copy"), so it got worse than copy within the first 2k steps and never
recovered.

Root cause 1 - every evaluation prediction came from an untrained temporal position. Training uses 16-frame
clips with the loss on outputs 0..14 (the output at the last frame has no target), so the learned temporal
position embeddings pos_t[15..] never receive a gradient; they stay at their random initialisation, shrunk by
weight decay. The Colab run set max_frames = eval_context + 1 = 65 and gave the model 42 context frames, so each
t+1 prediction came from position 41 and the later horizon steps from positions 42..64. The CPU proxy (Moving
MNIST, same model code and training step) measures the cost on the same model and the same target frames:
OPEN-NUMBERS (bench/wm_posthoc.py). Fix: the model is only given clip_len - 1 frames (training feeds clip[:, :-1];
max_frames = clip_len - 1); rollouts slide that window and older frames reach the model through its EMA memory.
Task 5 had the same issue in long generations (fixed: max_frames = ctx + roll - 1). Tests:
test_world_model_is_only_given_temporal_positions_that_training_supervises and
test_task2_sizes_the_world_model_window_to_the_training_clips.

Root cause 2 - memorisation: 19M parameters on 5,130 frames (~3.7k parameters per training frame). The proxy at
the same ratio (32 training sequences, 2.45M parameters) reproduces the Colab curve's shape: held-out error
bottoms out early and then rises while training error keeps falling; with 8x more sequences most of the gap
closes. Dropout 0.1 helps a little. OPEN-NUMBERS. Fixes: the best checkpoint is now chosen on a validation block
cut from the end of the training frames, on shot boundaries (it used to be chosen on the test clips; the reported
metrics were from the final model, so nothing leaked); optional dropout (WorldModelConfig.dropout).

Already fixed earlier: the "copy last frame" baseline used real pixels (49 dB at t+1), which no latent model can
reach since the VAE alone tops out at 30 dB; it now decodes the copied latent with the same VAE. Task 2.1
differences were within noise; the comparison reports paired bootstrap 95% confidence intervals over held-out
clips (clip noise only: one training run per arm). Task 2.1 uses rotary time positions, so root cause 1 does not
apply to it.

## Other fixes

- lpips ships its calibration weights in the legacy torch format, which torch >= 2.6 refuses under the
  weights_only default; build_lpips loads them explicitly (tested).
