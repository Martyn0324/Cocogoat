# Post-mortem evidence (from Drive run folders, read 2026-12-25)

## Task 1 (runs/task1, re-run WITH f336fd9 fixes, 3h, 27k steps, batch 256, RTX PRO 6000)
- guard fired at step 100 (warm-up gap 3.48) -> gamma held at 2.0 for the WHOLE run (accidental ablation: constant gamma still collapses)
- FID(10k)/P/R: 2.9k 79.7/.33/.063; 5.8k 52.9/.39/.131; 8.8k 42.2/.44/.115 (best; 50k FID 40.33); 11.8k 43.7/.45/.109;
  14.8k 63.6/.37/.079; 17.8k 98.5/.37/.021; 20.8k 152/.35/.0008; 23.8k 173/.32/.0003; 26.8k 173/.22/0; final(50k) 168.7
- train stats: d_loss & g_loss both >1.5 around 9k-14k (high-variance logits), late: d_loss 0.44, gap 2.2 (D winning)
- schedules: lr 2e-4->5e-5, beta2 .9->.99, aug_p .2->.6, ema_kimg 10->300, reg_every 8, amp bf16, reg_fp32 False, compile True
## Task 3 (runs/task3, VAE 2h + GAN 3h)
- VAE 64px f8 c16 (8x8x16): PSNR 25.5, SSIM .889, LPIPS .096, rFID 33.3 (floor); posterior std 0.008 (normalised)
- GAN FID 64.8 vs real; 27.2 vs decoded; P .29 R .14; 15.9k steps @1.5 it/s
- img D: d_loss/g_loss explode late (13.5/16.0 at 15k) as gamma_img -> 0.2; lat D wins steadily (d_loss .15, gap 2.5)
## Task 2 (shelter only; mmnist not run)
- 5701 frames (271 cuts), train 5130/test 571; VAE PSNR 28.2 SSIM .85 LPIPS .28 rFID 273 (571 frames)
- WM 19M params: tf_mse 0.002 (train) vs eval latent MSE t+1 0.039 (copy 0.020) -> worse than copy for t+1..t+5
- overall latent MSE 0.231 vs copy 0.271; PSNR 24.6 vs copy 25.3 (copy uses REAL pixels: 49 dB at t+1; VAE upper bound 30.2)
## Task 2.1 (shelter, 64 ctx + 64 gen, cross cuts)
- base PSNR 13.7 / ltm 13.9 vs copy 19.1; latent MSE .843/.845 vs copy 1.08; differences = noise
## Task 4 (FFHQ CLIP-cond, base 256 7h + SR 2h)
- base FID 53->35->23->17->15->12.3->11.15->11.06 (still improving); FID_1024 11.4, P .80 R .30, patch FID 25.2
- proj D always winning (d_loss ~.01, gap ~6); SR net 1.09M: +0.7 dB over bicubic, LPIPS .168 vs .304
## Task 5 (Inter4K)
- VAE 256px f8 c16: PSNR 25.7 LPIPS .187 rFID 51, seam_h 1.34 (!); VAE D ran away (d_loss .016, adv_w .02-.06)
- world-GAN stage: CUDA OOM on the first batch even with 1 train clip -> NEVER TRAINED (make_batch decode with grad)

## Task 5 OOM - measured root cause (CPU, saved-tensor meter, real Task 5 configs, per sample)
fp32: G_img 0.334 GB, wm_rollout 3.267 GB, decode(256px) 0.959 GB, D_img(fake) 0.245 GB = 4.80 GB/sample
bf16: G_img 0.185 GB, wm_rollout 2.250 GB, decode 0.569 GB, D_img 0.123 GB = 3.13 GB/sample -> 100 GB at batch 32
GPU had 95 GB -> OOM on first G step, always. Rollout = 72%: each of 4 rollout steps re-runs the full
sequence (4, 5, 6 and 7 frames = 22 frame-passes x 256 tokens) with grad, no KV cache. Fix: KV-cached rollout with
detached history and/or checkpointing; decode only a subset with grad.
FIX (Task 5): run_block checkpointing (WorldModel blocks + VAE decoder blocks), Task5Config.grad_checkpoint=True.
Re-measured per sample: fp32 0.849 GB (27.2 GB @32), bf16 0.513 GB (16.4 GB @32): rollout 2.25 -> 0.116 GB (19x),
decode 0.569 -> 0.089 GB. Tests: test_world_model_rollout_checkpointing_is_exact_and_saves_memory,
test_decoder_checkpointing_is_exact_and_saves_memory (identical outputs/grads, <35% saved bytes).
Also fixed: lpips vgg.pth legacy format refused by torch>=2.6 weights_only default on newer torch (build_lpips).

## Task 2 WM trajectory (drive/task2_wm_metrics.jsonl, 17.2k steps)
- test t+1 latent MSE: 0.028 (2.1k) 0.032 0.034 0.029 0.035 0.034 0.037 0.039 0.039 (final); copy 0.0197 throughout
- mean over 41-step horizon: model 0.254 -> 0.231; copy 0.271 (model better only at long horizons: mean-reversion)
- train tf_mse 0.016 -> 0.002; rollout_mse 0.031 -> 0.0009
- WM is already residual (z_{t+1} = z_t + head, zero-init head = copy at init) -> learned deltas HURT on test from 2k steps
- split is temporal: last 10% of the video = unseen ending scenes -> generalisation to new scenes from ~244 cuts
- fix directions: pixel-space augmentation (crop/zoom/flip/colour, re-encode), frame-stride jitter, dropout,
  smaller model, early stopping on held-out cuts from inside the training range; more video (user's call)

## Task 3 GAN trajectory (drive/task3_gan_metrics.jsonl)
- vs-decoded FID 56.5 (3.9k) 37.3 (7.8k) 27.1 (11.8k) 28.4 (15.7k) 27.2 final; P ~.55 R .17->.35
- img critic d+g 1.6-1.7 until 6k; 1.9-2.7 6-10k (gamma_img .87->.45); 5.5,10,16,13,39,101 after (gamma .36->.2, aug .5->.6)
- lat critic gap .55 -> 2.52 monotonically; fake latent mean/std/batch-div match real exactly (no collapse)
- per-class grid: diverse within class (unlike Task 1) -> quality problem, not collapse
- OT (z'-z)^2 rose .79 -> 1.56 as ot_w decayed .1 -> .01 (2.0 = independent): OT inactive late

## VAE stage metrics (vae_metrics.json, downloaded 2026-12-25)
- task3/vae: psnr 25.48, ssim 0.889, lpips 0.0963, rfid 33.28 (n=2000 holdout vs its recons), seams v/h 1.049/1.069 (real 1.036/1.019). 16 latent channels.
- task5/vae: psnr 25.73, ssim 0.813, lpips 0.187, rfid 51.22 (n=2000), seams v/h 0.947/1.339 (real 1.001/1.006) -> visible horizontal latent-cell seams.
- (task2 or 2.1 video VAE: psnr 28.18, lpips 0.283, rfid 273 at n=571 - small-n, other domain)
- Task 3 GAN best FID vs real 63.8 (10k) vs decoder rFID 33.3 (n=2000): decoder ceiling is roughly half the gap.
- LDM reference (verified from CompVis configs autoencoder_kl_32x32x4.yaml / _64x64x3.yaml): disc_weight 0.5, kl_weight 1e-6, disc_start 50001. Ours: adv_weight 0.1, kl 1e-3.

## Decoder seams (2026-12-25)
- Code fact: ResidualUp shortcut = repeat_interleave(channels) then pixel_shuffle. When cout*4/cin = 2 (256->128, 128->64),
  pixel_shuffle puts input channel 2c in the top row of each 2x2 block and 2c+1 in the bottom row; the two columns are copies.
  ResidualDown shortcut mirrors it (averages within a row, keeps rows apart). Rows and columns are not treated alike.
- Bench VAE f4 (32,64,128) at step 1000, 512 test images: seam_v 1.45, seam_h 0.94 at cell 4; at cell 2: seam_v 1.41, seam_h 0.82.
  Real: 1.00 everywhere. Early-training signature of the shortcut (columns duplicated). Direction opposite to task5/vae (seam_h 1.34).
  Not yet shown that the asymmetry causes the trained Task 5 seams. Track seams across bench checkpoints.

## Stress test of the pixel critic (32 px bench, branched from c100 step 3500; 2026-12-25)
Arms: S0 control (gamma 2, p ramp 0.2->0.6), S1 gamma 0.2, S2 p 0.8, S3 gamma 0.2 + p 0.8.
step 4000: FD 405/415/387/400; pair_std 0.31/0.64/0.25/0.49; logit level -0.87/-2.14/-0.64/-1.50; d+g 1.44/1.62/1.42/1.49
step 4500: FD 359/383/379/389; pair_std 0.28/0.71/0.21/0.53; overfit gap 0.16/0.34/0.13/0.30; phi norm 11.7/18.5/10.5/15.7
S2 to 5500: pair_std 0.20, d+g 1.40, FD 344 (healthy).
Reading: low gamma doubles the pair spread, grows features and logit level, raises overfitting, worsens FD.
High augmentation does none of this at this scale. Matches Task 3 (image critic exploded after gamma decay).

## VAE adversarial weight A/B (forked at step 1000, adv starts 1050)
step 1500: 0.1 -> PSNR 19.49 LPIPS 0.213 FD 688 | 0.5 -> 18.58 0.231 730
step 2000: 0.1 -> PSNR 19.66 LPIPS 0.199 FD 564 | 0.5 -> 19.00 0.214 534

### Correction (21:50 UTC): FD does not separate the stress arms
step 5000: FD S0 354.4 / S1 344.7 / S2 361.7 / S3 343.5 (low-gamma arms now best); S2 reached 327 at 6000.
At 4000-4500 the low-gamma arms had worse FD; by 5000 they are ahead. Bench FD (small eval set) is too noisy to
rank these arms. What stays consistent from 4000 to 5000: low gamma doubles pair_std (0.28 vs 0.71 at 5000),
doubles the overfit gap (0.14 vs 0.31) and grows the logit level (-0.83 vs -2.27).
Commit 0d0b7af's message says low gamma "gave a worse FD": that holds at 4000/4500 only. The case for holding
gamma rests on the Colab divergence (Task 3 image critic) plus these critic-health signals, not on bench FD.

## Task 3 VAE training log (Drive task3 vae/log.txt, read 2026-12-31)
- Colab VAE: 9.78M params (channels 64,128,256,256, f8, 16 latent ch), D 3.93M, batch 128, 2 h = 39,500 steps.
- 8.1 it/s until the adversarial term starts (35% of the time budget = step ~20.5k), then 4.1 it/s: the
  adversarial phase halves throughput (so 65% of the budget buys only ~19k of the 39.5k steps).
- train LPIPS 0.383 (500) -> 0.170 (4k) -> 0.121 (10k) -> 0.0995 (20k, before adv) -> 0.090 (21k) -> 0.076 (39.5k);
  rec_l1 0.178 -> 0.078 (20k) -> 0.070 (39.5k). Still falling slowly at the end (LR already 2e-5).
- VAE critic: d_loss 0.30 (21k) -> 0.02 (37k+), gap 1.1 -> 4.0; g_adv 1.4 -> 4.1. adv_w (= 0.1 x adaptive
  weight) 0.024 -> 0.002-0.008. By construction (VQGAN adaptive weight) the adversarial gradient at the
  decoder's last layer is 0.1 x the reconstruction gradient there; LDM KL autoencoders use 0.5.
- Final holdout (n=2000): PSNR 25.48, LPIPS 0.096 (train batches 0.076), rFID 33.3.
- KL: kl ~5.4 nats per latent element at beta 1e-3 (posterior std ~0.003 raw vs latent std ~0.35): nearly
  deterministic latents; KL term ~3% of the loss. Not a blur source.

## Task 2: evaluation used untrained temporal positions (found 2026-12-31)
- Training loss is on pred[:, :-1] of 16-frame clips: outputs 0..14 are supervised, so pos_t rows 15.. never get
  a gradient (only weight decay). Colab: max_frames = max(clip_len, eval_context + 1) = 65 and the evaluation
  gave 42 context frames, so every t+1 prediction came from position 41 and later horizon steps from 42..64.
- Fix: the model is only given clip_len - 1 frames (training forward on clip[:, :-1]; max_frames = clip_len - 1;
  rollouts slide that window, EMA memory carries older frames). Task 5 had the same issue in long generation
  (window = max_frames = ctx + roll, trained positions 0..ctx+roll-2): now max_frames = ctx + roll - 1.

## Seams across bench checkpoints (bench/seam_check.py, 512 test images; 2026-12-31)
- t3/V0 (f4 32,64,128, anime64_dedup), step 1000 (reconstruction only): cell 4 seam_v/h 0.997/1.327, cell 2
  0.918/1.184; real 1.00. Row seams, the same direction and size as task5/vae (0.947/1.339). The earlier bench
  VAE (2026-12-25, other data file) had column seams at step 1000 (1.45/0.94): the direction is not fixed by the
  architecture. Task 3's VAE (same architecture as Task 5's, 39.5k steps at 64 px) ends nearly clean (1.05/1.07).
- t3/V_resize (args.json identical to V0's except `up=resize`, same seed), step 1000: PSNR 21.62, LPIPS 0.142,
  FD 238 (V0 at step 1000: 20.43, 0.187, 463; FD floor 123.1); cell 4 seam_v/h 1.01/0.905, cell 2 0.976/0.889
  (V0: 0.997/1.327 and 0.918/1.184). Rows slightly *below* 1: jumps across cell rows 10% smaller than
  elsewhere, i.e. mild smoothing; nearest-neighbour shortcuts alone would give > 1, so this comes from the
  learned layers. Step 2000 decides (V0 at 2000: 22.03, 0.126, 209; seams 1.141/1.308).
- t3/V_resize step 2000 (the run then stopped): PSNR 23.04, LPIPS 0.104, FD 133.9 (floor 123.1); cell 4
  seam_v/h 0.98/0.901, cell 2 0.989/0.915 (real 1.001/0.998). Against V0 at step 2000: +1.0 dB, LPIPS -18%, FD
  excess over the floor 10.8 vs 85.9; seams |1 - ratio| 0.02/0.10 vs 0.14/0.31.
  - At equal compute: V_resize's step costs ~8% more at this scale (below), so it matches V0 at step ~2160.
    V0 has no evaluation there. A linear projection from its steps 1000 and 2000 gives 22.3 dB, 0.116, FD 168,
    and it overstates V0 (its curves flatten), so V_resize still leads.
  - One run (seed) per arm; the two checkpoints agree in direction. A 64 px f4 VAE, not the f8 VAEs of Tasks 3
    and 5. The mechanism acts at every x2 stage, so I expect it to carry over: untested. Each output position of
    a sub-pixel convolution has its own weights, unequal from random initialisation on (Aitken et al., arXiv
    1707.02937); resize-convolution has none (Odena, Dumoulin and Olah, "Deconvolution and Checkerboard
    Artifacts", Distill 2016, doi 10.23915/distill.00003).
  - The old decoder's weight-free shortcut is row/column asymmetric as well. ResidualUp's channel duplication +
    pixel shuffle fills the top row of each 2x2 cell from input channel 2o and the bottom row from 2o + 1, with
    both pixels of a row equal. That fits seams that are mostly row seams (V0 and Colab's Task 5 VAE).
  - Rows stay ~10% smoother across cell edges than inside cells, at both checkpoints. Open; much weaker than V0's
    +31% and in the less visible direction. A candidate, not tested: the encoder's ResidualDown shortcut. When it
    doubles the channels (group 2: 32 -> 64 -> 128 here; 64 -> 128 -> 256 in Tasks 3/5), it averages the top and
    the bottom row of each 2x2 cell into separate channels, keeping vertical detail and dropping horizontal detail.
  - An untested alternative at the old cost: ICNR initialisation (Aitken et al.) starts the sub-pixel weights
    equal. It would leave the shortcut's asymmetry, which has no weights.
  - Decision: Tasks 3 and 5 train their VAEs with up="resize" (`_vae_stage_defaults()`, `_vae_stage()`; smoke
    runs too). VAEConfig's default stays "subpixel" for checkpoints saved without the field. Tests:
    `test_tasks_3_and_5_train_resize_vaes_and_saved_vaes_keep_their_up_sampler` and
    `test_task3_smoke_run_goes_end_to_end`.
- Task 5 VAE training log (Drive task5 vae/log.txt; 256 px, 9.78M params, D 4.03M): 7,500 logged steps in 1.5 h
  (1.83 it/s, 1.27 it/s once the adversarial term starts at step ~3,300) against 39.5k steps for Task 3's VAE.
  Train LPIPS 0.459 (500) -> 0.264 (2k) -> 0.213 (4k) -> 0.185 (6k) -> 0.164 (7.5k): still falling ~0.01 per 500
  steps at the end, LR already at its 2e-5 floor. VAE critic wins (d_loss 0.73 -> 0.016-0.035, gap 4-4.6).
  Holdout: PSNR 25.73, LPIPS 0.187, rFID 51.2, seams 0.947/1.339. Reading: undertrained (5x fewer steps than
  Task 3's VAE), and the bench shows row seams of the same size early in training.

## SR bench (bench/sr_bench.py, 16 -> 64 px, SRNet 1.09M, default degradation; 2026-12-31)
- step 1000: PSNR 18.25 (bicubic 18.06), LPIPS 0.228 (bicubic 0.442); train L1 0.177, LPIPS term 0.26. Stopped
  after this evaluation to free a core. Same pattern as Colab: small PSNR gain, LPIPS roughly halved (L1 + LPIPS
  loss trades PSNR for perceptual similarity).

## SR up-sampler A/B (bench/sr_bench.py --up subpixel / resize; 16 -> 64 px; 2026-12-31)
Same settings and training stream (the bench reseeds after building the net; equal FLOPs per step by
construction, tested). Parameters: sub-pixel 1.09M, resize 0.81M. Seam ratios (columns/rows) at the SR's 2 and
4 px cells; real test frames 1.00/1.00 and 1.00/1.00, bicubic 1.05/1.07 and 1.09/1.03.

| arm (step) | PSNR (bicubic 18.06) | LPIPS (bicubic 0.442) | seams 2 px | seams 4 px |
|---|---|---|---|---|
| S_sub (500) | 18.06 | 0.240 | 0.65/0.97 | 0.68/0.86 |
| S_res (500) | 18.18 | 0.242 | 0.73/1.35 | 0.73/1.30 |
| S_sub (1000) | 18.24 | 0.227 | 0.69/0.97 | 0.74/0.90 |
| S_res (1000) | 18.29 | 0.226 | 0.78/1.32 | 0.77/1.26 |
| S_sub (1500) | 18.28 | 0.220 | 0.70/0.97 | 0.72/0.91 |
| S_sub (2000) | 18.26 | 0.218 | 0.69/0.98 | 0.74/0.94 |

- A tie on PSNR and LPIPS at equal steps (one run each), but the resize SR draws row seams at its 2 and 4 px
  cells (1.32/1.26 at step 1000, steady since step 500), which the sub-pixel SR does not. Both smooth across
  column edges (0.69-0.78). Cause of the resize arm's row seams not investigated.
- S_res stopped at step 1000: a worker restart killed it and the bench has no resume. Not rerun, as a tie plus a
  seam pattern the other arm lacks gives no reason to switch. Decision: the SR keeps sub-pixel up-sampling.

## Task 2 proxy post-hoc (bench/wm_posthoc.py; 256 test sequences, same target frames per context)
- P2048 (2.45M params, 2048 train sequences): t+1 latent MSE at context 42: absolute positions (Colab) 0.525 vs
  trained 15-frame window 0.490 (+7.2%); context 64: 0.509 vs 0.473 (+7.5%); context 16: 0.484 vs 0.476; copy
  0.95-0.98. 41-step rollouts from 42 frames: window 65 (Colab) t1 0.530 / mean 1.027 vs window 15 t1 0.496 /
  mean 0.963; copy mean 1.841. The position bug costs ~7% here; Moving MNIST's copy baseline is weak (0.96, vs
  ~2% of the latent variance on Shelter), so this proxy does not reproduce "worse than copy".

## FID's ImageNet dependence and the CLIP-space check (Tasks 4 and 5; 2026-12-31)
- Source: Kynkaanniemi, Karras, Aittala, Aila, Lehtinen, "The Role of ImageNet Classes in Frechet Inception
  Distance", ICLR 2023, arXiv 2203.06026 (v3). Read from the arXiv abstract and the ar5iv HTML; part of the HTML
  came back only as a summary, so only numbers from the directly read part are used here.
  - FFHQ, StyleGAN2: FID 5.30.
    - Resampled to match the reals' Top-1 ImageNet class histogram (Table 1): 4.70.
    - Matching all "fringe features" (Table 2): 1.78.
    - FID_CLIP under the same matching: 2.76 -> 2.64. Their CLIP is ViT-B/32 (footnote 3).
  - Abstract: an ImageNet-pre-trained Projected FastGAN "achieves a FID comparable to StyleGAN2, while being
    worse in terms of human evaluation".
  - Section 3: "FID_SwAV drops substantially less, probably because it was never trained to classify the
    ImageNet data". DINO / DINOv2 are not discussed in the part that was read.
- Task 4's setup: FFHQ-1024; base critics are a pixel D and a projected D on frozen DINOv2-S features; the final
  verdict was Inception FID/KID only.
- New metric: `fd_clip_1024` (Task 4) and `image_fd_clip_1024` (Task 5). It is the Frechet distance on
  L2-normalised CLIP B/32 image embeddings (`common.eval_judge`, the judge CLIP the prompt scores already used).
- CPU check of the real path (transformers 5.27.1, openai/clip-vit-base-patch32, 24 images at 1024 px):
  - features are 512-d with unit norm, and text encoding works;
  - FD between two halves of one uniform-noise set: 0.0051;
  - FD between noise and flat colours: 0.3087.
- Tests:
  - `test_task4_smoke_run_scores_its_images_in_a_second_feature_space`: the first end-to-end Task 4 test.
    Mutation check: comparing the real set with itself gives -1.7e-8, which the test catches.
  - The Task 5 smoke test asserts `image_fd_clip_1024 > 0`.
- The Task 4 generator and SRNet code has not changed since the Colab run (only additions to shared layers), so
  the existing checkpoints can be re-evaluated for a baseline.

## Cost of the resize up-sampler (2026-12-31)
- Forward FLOPs per image (FlopCounterMode, no grad; scratch script, same configs): Task 5 VAE at 256 px:
  encoder 31.4 GFLOP; decoder 46.2 (subpixel) -> 67.7 (resize), +47%; decoder params 5.53M -> 6.06M. Bench VAE at
  64 px (t3/V0 args): encoder 0.270, decoder 0.400 -> 0.669 GFLOP (+67%).
- Task 5 VAE training step per 256 px image (`bench/vae_cost.py --up resize --batch 2 --repeats 1`, corrected
  conv-backward counting): before the critic 458.6 GFLOP (subpixel 386.1, +19%), VAE fwd+bwd 298.2 (233.8), EQ
  80.2 (64.1); with the critic 497.4 GFLOP (425.0, +17%; these totals leave out the adaptive weight's second
  backward pass, so they hold for train_vae with vae_backward). CPU time 10.03 s vs 9.62 s (+4%): the added dense 3x3
  convolutions do much more arithmetic per byte than the depthwise ones. GPU time: not measured.
- Elsewhere in Task 5 (estimates from these counts): the world-GAN step decodes 256 px frames for 24% of its
  FLOPs, so +47% decoder is ~+11% of the step; inference per 1024 px frame +21.5 GFLOP on 460.7 (+5%).
- Bench scale (64 px), estimated from component counts: VAE fwd+bwd 2.0 -> 2.8 GFLOP per image against
  LPIPS-VGG ~7.5 (the 256 px count / 16), EQ ~0.3 and the critic ~2.4: resize adds ~8% per step there, so V0
  at step ~2160 matches V_resize at step 2000 in compute.
- Task 3's VAE stage (64 px, f8; `vae_cost.py --task 3 --res 64 --batch 4 --repeats 2 --up resize`): before the
  critic 28.2 GFLOP per image (subpixel 23.7, +19%); critic on, with vae_backward, 38.0 (33.5, +13%). CPU time
  0.74 s vs 0.75 s (within noise).

## Task 2 strong-copy proxy (bench/wm_pan_bench.py, run pan/A65; 2026-12-31)
- Args: n_train 256 shots x 20 frames, n_val 64, n_test 256, test_frames 84, speed 0.1-0.5 px/frame, dim 192,
  depth 4, 2.45M params, dropout 0, clip_len 16, max_frames 65, xflip, ctx_noise 0.1, 3000 steps, batch 16,
  seed 0. One trained model scored with the window (win = trained positions) and at absolute positions (abs).
- Curve, t+1 test error after 42 frames (copy 0.0223), win / abs: step 250 0.0198 / 0.0208; 750 0.0178 / 0.0204;
  1250 0.0162 / 0.0207; 1750 0.0155 / 0.0212; 2250 0.0153 / 0.0223; 2750 0.0150 / 0.0224; 3000 0.0152 / 0.0231.
  Validation t+1 (win): 0.0180 (250) -> 0.0132 (2500, minimum) -> 0.0133 (3000); copy 0.0203.
- result.json, final model: t+1 win c8 0.01367 (copy 0.02142), c15 0.01373 (0.02146), c24 0.01490 (0.02200),
  c42 0.01516 (0.02231); abs c24 0.01821, c42 0.02308. 41-step rollouts from 42 frames (128 test shots):
  win ro_t1 0.01499, mean 0.5572; abs ro_t1 0.02276, mean 7.584; copy ro_t1 0.02187, mean 0.7336.
- Validation-chosen checkpoint (step 2500): win c42 0.01499, abs c42 0.02178; rollout (win) ro_t1 0.01478, mean
  0.5228.

## Task 5 compute per component (bench/task5_cost.py; real Task 5 configs, FlopCounterMode, fp32, per sample)
- VAE encoder 4.25M / 31.4 GFLOPs; decoder 5.53M / 46.2; G_img 21.6M / 26.0; world model 62.3M: 18.4 GFLOPs per
  frame in the window (1-frame 18.4 ... 7-frame 128.7, linear); D_lat 16.8M / 3.0; D_img 16.1M / 6.0; D_T 16.8M / 3.0;
  SR x4 1.09M / 285.9 (measured at 64 -> 256 px and scaled by 16; at 1024 px output its 128-channel activations are
  ~0.5 GB each in fp32: the first, unscaled attempt was killed by the container's memory limit).
- Generator forward per training clip: 476.5 GFLOPs, 85% of it the 4 rollout calls (windows of 4, 5, 6, 7 frames:
  22 frame-passes for 4 new frames; a KV cache makes it 7: the 4 context frames once, then one pass per new
  input frame).
- Inference per 1024 px video frame (7-frame window): 460.7 GFLOPs: SR 62%, world model 28%, decode 10%.
- KV-cached rollout (WorldModel.rollout_cached, bench/wm_cache_bench.py): real Task 5 world model, ctx 4 + roll 4,
  batch 1, CPU fp32, one thread: 404.3 -> 128.8 GFLOPs (3.14x fewer), 5.60 -> 1.92 s (2.9x faster), max |difference|
  1.7e-6 (weights perturbed off the zero-initialised head). Unit test: outputs (atol 1e-5) and parameter gradients
  (relative error < 1e-5, with and without block checkpointing) match the full recompute for learned positions,
  conditioning + per-frame noise, and rotary positions with a sliding window past max_frames.

## Task 5: outputs that start a generated video (bench/wm_t5ctx_bench.py)
- Training rollouts start from ctx = 4 real frames, so the loss reaches outputs 3..6 only; generate() starts from
  one frame, so a video's first 3 predictions come from outputs 0..2 (tested: the rollout loss gives them zero
  gradient; the context term, task5_world_gan.context_mse, reaches them).
- Slow-pan proxy (wm_pan_bench data), world model dim 128 / depth 3 (0.9M), MSE only (no critics), 1500 steps,
  256 unseen test shots, two seeds each (seed 0 / seed 1):

  | arm | first 3 generated frames (from 1 frame) | 7-frame generation | Task 5 eval protocol (4 real + 4) |
  |---|---|---|---|
  | rollout loss only (as before) | 0.0668 / 0.0670 | 0.1487 / 0.1503 | 0.0611 / 0.0609 |
  | + context term (the fix) | 0.0654 / 0.0656 | 0.1472 / 0.1484 | 0.0607 / 0.0605 |
  | copy last frame | 0.0755 | 0.1869 | 0.1041 |

  First generated frame: 0.0217 / 0.0214 without the term (copy: 0.0216), 0.0211 / 0.0210 with it. The fix is
  worth -2.1% on the first 3 frames on both seeds (seed-to-seed spread 0.3%), at no extra compute (the context
  pass computes those outputs anyway).

## Task 5 evaluation memory (2026-12-31): CORRECTED, not a failure
- Peak RSS rise (bench/vae_peak.py) of one pass of Task 5's VAE (channels 64-128-256-256, blocks 1-2-2-2) under
  no_grad + bf16 autocast on CPU: encoder 113 MiB per 256 px frame (n = 8 and 16 agree), decoder 120 MiB per
  frame (n = 16).
- train_worldgan.evaluate() encodes all held-out clips in one call (256 clips x 12 frames = 3072 frames). The
  first version of this note (and commit db21100) multiplied that by the per-frame peak (~340 GiB) and called it
  an out-of-memory. Wrong: without gradients, VAE.encode_normalized / decode_normalized split each call into
  passes of BULK_PIXELS / (H x W) = 32 frames at 256 px (939f629, November; test_bulk_vae_passes_are_sized_by_pixels),
  so the peak is one pass: 32 x 113 MiB = ~3.6 GiB. The db21100 test recorded call sizes, not pass sizes, so it
  "failed on the old code" without showing any memory problem.
- Now: vae_chunk removed; the smoke test records the passes (VAE.encode / VAE.decode without gradients) with
  BULK_PIXELS shrunk to 2 frames per pass: passes; with the evaluation's encode mutated to one pass: fails
  (12 frames).
- Same place: the image-FID loop ran Inception on generated images inside autocast (bf16 on GPU) while the real
  frames' features were computed in fp32. Now both fp32 (Tasks 1, 3, 4 already did this: ImageEvaluator calls
  the feature function outside the sampler's autocast).

## Task 5 context bench, variable-context arm (bench/wm_t5ctx_bench.py --ctx_choices 1 2 3 4, 2026-12-31)
- Each step draws c from {1,2,3,4} and rolls out 8 - c frames (always 7 frame-passes); context MSE on. Same
  data, model and steps as arms A/B (1500 steps, seeds 0/1). Without --ctx_choices the new code reproduces the
  old bench exactly (checked on a 20-step run).
- step 1500, seed 0/1: first3 0.0665/0.0676 (B 0.0654/0.0656), gen mean 0.1489/0.1549 (B 0.1472/0.1484),
  eval 0.0684/0.0694 (B 0.0607/0.0605), gen t1 0.0215/0.0219 (B 0.0211/0.0210). C vs B: +2.4% first3, +2.7% gen,
  +13.6% eval; worse at every generated step (gen per step C 0.0217..0.2750 vs B 0.0211..0.2663). Not adopted.

## Task 5: training step cost after the KV cache, and the pre-encoded latent bank
- Every make_batch call encoded the sampled real clips (B x 8 frames at 256 px) with the frozen VAE encoder, twice
  per step (critic step and generator step): 2 x 8 x 31.4 = 502 GFLOPs per clip and step. LatentClipBank encodes
  every training frame and its mirror image once (posterior means, so the latents are the same; tested against
  ClipBank.sample_clips + encode with the same random draws, to float16 storage).
- Estimated FLOPs per training clip and step from the measured component costs (forward 1x, backward 2x, block
  checkpointing +1x recompute; critics with lazy R1/R2 every 8 steps):

  | part | before | + KV cache | + latent bank |
  |---|---|---|---|
  | world-model rollout (critic step forward; generator step forward + recompute + backward) | 2,024 | 644 | 644 |
  | VAE encoder on the real clips | 502 | 502 | 0 |
  | 256 px decodes (generated first frame with gradients, one real frame without) | 323 | 323 | 323 |
  | three critics | ~270 | ~270 | ~270 |
  | first-frame generator G_img | 104 | 104 | 104 |
  | total | ~3,220 | ~1,840 | ~1,340 |

  2.4x fewer FLOPs per step in all (an estimate; GPU time also depends on kernel sizes and memory traffic).
- Saved activations per clip with the KV-cached rollout (same meter, bf16, real config, max_frames 7;
  bench/t5_mem.py reproduces the old loop's 2.250 GiB first): rollout 0.806 GiB without checkpointing, 0.037 with
  (old loop: 2.250 / 0.116). Per clip with G_img 0.185, decode 0.569 / 0.089 and D_img 0.123: 1.68 GiB without
  checkpointing (54 GiB at batch 32), 0.43 GiB with (14 GiB at batch 32). Recompute saved by turning it off:
  world-model rollout forward 129 + one 256 px decode 46 = 175 GFLOPs of ~1,340 (13%).
- Device memory: the uint8 frame bank was 68,400 training frames x 3 x 256 x 256 = 13.4 GB; the latent bank is
  68,400 x 2 x 16 x 32 x 32 x 2 bytes = 4.5 GB (fp16). The frames are read from the memory-mapped array in chunks.
- Task 5 smoke run (fake clips, CPU) end to end: data -> VAE -> world GAN -> SR -> final evaluation, 33 s
  (tests/test_world.py::test_task5_smoke_run_goes_end_to_end).

## Task 4/5 SR cost per stage (FlopCounterMode, 64 -> 256 px measured, x16 = 256 -> 1024 px; 285.9 GFLOPs)
- LR body (12 blocks at 256 px) 72.8 (25.5%) + body_out 10.9 (3.8%); up1 conv 29.0 (10.1%); 2 refine blocks at
  512 px 18.4 (6.4%); up2 conv (3x3, 64 -> 4x64 channels at 512 px) 77.3 (27.0%); 2 refine blocks at 1024 px 73.6
  (25.7%); output conv 3.6 (1.3%). The last x2 stage is 54% of the SR; the 12 low-resolution blocks are 29%.

## VAE training-step cost at 256 px (bench/vae_cost.py, Task 5's VAE stage config, batch 2, 1 CPU thread)
Matmul/conv FLOPs per image (forward + backward), weighted by how often each part runs. Convolution backward is
counted as one forward per requested gradient: torch 2.16's formula (flop_counter.conv_backward_flop) leaves
`groups` out of the weight gradient, so it counts a depthwise convolution's weight gradient C times over. Checked
on a 7x7 conv, 64 channels: depthwise and dense both give backward = 2.0x forward with the fix. A first run with
torch's formula gave 814.5 / 894.9 GFLOP and VAE shares of 77.6% / 70.6% (wrong).
- before the critic starts: 386.1 GFLOP. VAE fwd+bwd 233.8 (60.5%), LPIPS-VGG(x_rec, x) 120.3 (31.2%), EQ term
  64.1 x 0.5 (8.3%). CPU time 8.44 s per image: 76.6% / 16.3% / 7.0%.
- critic on: 425.0 GFLOP. VAE 55.0%, LPIPS 28.3%, EQ 7.5%, G adversarial pass 11.1 GFLOP (2.6%), critic step
  22.1 GFLOP x 0.75 (3.9%), critic step with R1/R2 44.6 GFLOP x 0.25 (2.6%). CPU time 9.62 s: VAE 67.3%, the
  critic parts 12.2%.
- CORRECTION (same day): the "critic on" count above left out `adaptive_weight`. Its two `autograd.grad` calls
  (gradients of the reconstruction loss and of the adversarial loss at the decoder's last layer) ran the backward
  passes through LPIPS-VGG and through the critic a second time, before `loss.backward()` ran them again. With
  that part (`vae_cost.py`, row "adaptive weight (2 grads)", batch 1):
  - Colab's code, critic on: 469.3 GFLOP per image, of which the adaptive weight is 44.3 (9.4%), the largest
    critic-phase part. The critic phase adds 83.2 GFLOP (+21.6%).
  - With `vae_backward` (`train_vae` now): 425.4 GFLOP. Its only extra work is the two last-layer gradients
    (0.5 GFLOP). The critic phase adds 39.3 GFLOP (+10.2%).
  - CPU time in the same run: 12.98 -> 12.07 s per image (-7.0%; the CPU was shared, so absolute times vary
    between runs: 9.90 s for the old code in an earlier run).
  - Test: `test_vae_adversarial_backward_matches_the_reference_with_one_pass_through_lpips_and_the_critic`.
    The weight matches to rtol 1e-5 and the parameter gradients to rtol 1e-5 / atol 1e-8. There are 2 backward
    passes through LPIPS and the critic with the reference and 1 each with vae_backward. Dropping the
    adversarial gradient from the combined one fails it.
  - `bench/vae_bench.py` still uses `adaptive_weight`: the running V0 / V_resize / V_crop32 arms must share
    their training code.
  - Task 3's VAE stage at 64 px (`vae_cost.py --task 3 --res 64 --batch 4 --repeats 2`; its own critic):
    - before the critic: 23.7 GFLOP per image;
    - critic on as Colab ran it: 36.9 GFLOP (+56%). Parts: G adversarial pass 2.8, adaptive weight 3.5, critic
      step 5.6 (x0.75) and with R1/R2 11.2 (x0.25);
    - with vae_backward: 33.5 GFLOP (+41%, -9.2%);
    - CPU 0.49 -> 0.82 -> 0.75 s per image.
    - Colab ran 8.1 -> 4.1 it/s (+98% time) when the critic started: as at 256 px, the critic phase ran at about
      half the efficiency of the rest of the step there.
- Colab rates (Task 5 log): 1.83 it/s before the critic, 1.27 it/s after, at batch 32: 12.4 TFLOP per step x
  1.83 = ~23 TFLOP/s of matmul/conv work before; 15.0 TFLOP x 1.27 = ~19 TFLOP/s after. The critic phase added
  ~22% of the FLOPs (first counted as ~10%: see the correction) and ~44% of the time.

## Task 1: transitional conditioning A/B (bench/gan_bench.py, 2026-12-31)
32 px, 2,000 train / 2,000 test images, 100 classes (k-means on ResNet-18 features; 1-50 images per class, median
18), batch 32, 4,000 steps, gamma 2,
seed 0, one run each. C_ctrl: conditional from the start. C_trans: `--transition 0.1 0.3` (paper mode: separate
unconditional and class losses, L_uc + lambda L_c; class input of G scaled by lambda). FD / precision / recall
(ResNet-18 features at 64 px, 2,000 samples, not Inception FID); div = within-class ResNet-feature diversity, fakes / reals, 10 largest classes (EMA generator).

| step | C_ctrl FD | P | R | div | C_trans FD | P | R | div |
|---|---|---|---|---|---|---|---|---|
| 500 | 1323.4 | 0.46 | 0.00 | 0.99 | 1456.8 | 0.09 | 0.01 | 1.37 |
| 1000 | 935.6 | 0.27 | 0.02 | 1.17 | 996.3 | 0.13 | 0.05 | 1.28 |
| 1500 | 707.4 | 0.38 | 0.09 | 1.24 | 827.7 | 0.19 | 0.11 | 1.21 |
| 2000 | 649.6 | 0.42 | 0.14 | 1.26 | 628.7 | 0.33 | 0.13 | 1.24 |
| 2500 | 547.5 | 0.46 | 0.20 | 1.21 | 586.2 | 0.38 | 0.20 | 1.26 |
| 3000 | 568.3 | 0.51 | 0.22 | 1.27 | 546.8 | 0.47 | 0.25 | 1.28 |
| 3500 | 624.6 | 0.50 | 0.25 | 1.28 | 529.9 | 0.48 | 0.27 | 1.24 |
| 4000 | 609.2 | 0.52 | 0.30 | 1.32 | 465.9 | 0.52 | 0.27 | 1.23 |

Neither arm collapsed within classes (div > 1 throughout). Ported to Task 1 as `cond_transition`; compiled
generators (aot_eager and inductor, CPU, torch 2.16) follow the in-place class scale with one compiled frame.

## VAE crop training at equal compute (bench/vae_bench.py --crop 32; 2026-12-31)
- t3/V_crop32: V0's args.json except `crop=32` and `steps=12000` (4x the steps, so the schedules match by fraction:
  lr cosine, KL warm-up 15%, critic from 35%); evaluation on whole 64 px test images, as for V0. Same seed, one run.
- Compute (FLOPs per image and step, vae_cost.py's counter; script `flops/bench_step_flops.py`, scratchpad): V0
  10.64 (critic off) / 12.42 (on); 32 px crops 2.61 / 3.82 (4.07x / 3.25x less: LPIPS-VGG is 70% of the bench's
  step, and the critic built at the crop size is the full critic minus its top stage, so it shrinks less).
  Cumulative: crop step 4000 = V0 step 1000 (0.98x, both at 33% of their schedules, critic off); crop step 7000 =
  V0 step 2000 (0.94x).

| arm (step) | compute, GFLOP per image | PSNR | LPIPS | FD (floor 123.1) |
|---|---|---|---|---|
| V0 (1000) | 10.6k | 20.43 | 0.187 | 463.0 |
| V0 (2000) | 23.0k | 22.03 | 0.126 | 209.1 |
| V_crop32 (1000) | 2.6k | 19.91 | 0.210 | 578.5 |
| V_crop32 (2000) | 5.2k | 21.99 | 0.136 | 263.7 |
| V_crop32 (3000) | 7.8k | 23.25 | 0.110 | 179.1 |
| V_crop32 (4000) | 10.5k | 25.01 | 0.072 | 92.0 |
| V_crop32 (5000) | 14.0k | 26.00 | 0.053 | 43.1 |
| V_crop32 (6000) | 17.8k | 26.75 | 0.041 | 26.1 |
| V_crop32 (7000) | 21.7k | 27.50 | 0.035 | 20.4 |
| V_crop32 (8000) | 25.5k | 27.90 | 0.031 | 15.4 |

- At equal compute and schedule fraction (crop 4000 vs V0 1000): +4.6 dB, LPIPS 0.072 vs 0.187, FD 92 vs 463. Crop
  step 4000 also beats V0 at step 2000 (2.2x its compute) and V_resize at step 2000 (23.04 dB, 0.104, FD 133.9).
  At equal step counts the arms are close (step 2000: 21.99 vs 22.03 dB, at different points of their schedules),
  so the gain is the optimiser steps: 4x as many per FLOP.
- FD below the floor is not an error: the floor compares two disjoint real sets; FD here compares each test image's
  reconstruction with the test images themselves.
- Seams (sub-pixel decoder, as V0), cell 4 seam_v/h: 1.070/1.075 at step 4000, 1.008/1.042 at 8000; cell 2
  0.996/1.063, then 0.998/1.020 (real: 1.001/0.998 and 1.003/1.004). V0 at 2000: 1.141/1.308. With more steps the
  sub-pixel decoder's seams fade, as Task 3's did by 39.5k steps; the resize decoder has none from the start.
- Critic phase (from step 4200): crop step 5000 (0.61x the compute of V0's step 2000) gives 26.00 dB, LPIPS
  0.053, FD 43.1 against V0's 22.03, 0.126, 209: the lead holds with the critic on. Decision:
  Task 5's VAE trains on 128 px crops (`_vae_stage().vae_crop = 128`). At crop step 7000 (0.94x the compute of
  V0's step 2000): 27.50 dB, LPIPS 0.035, FD 20.4 (V0 2000: 22.03, 0.126, 209). f8 (Task 3's latent
  shape): t3/V8_crop, V8_res's args + `--crop 32`, against V8_res at steps 1000/2000 (queued).

## Task 3 R1/R2 schedule A/B on a latent-GAN bench (bench/lgan_bench.py; 2026-12-31)
- Latent GAN on the bench's f4 VAE (V0 at step 2000; 64 px images, 16x16x16 latents), both critics (image and
  latent) as in Task 3, batch 32, 4000 steps, the same seed and start. Only the R1/R2 schedules differ:
  L_hold (image 2.0, latent 1.0, held: the fix) and L_def (2.0 -> 0.2 and 1.0 -> 0.1, Task 3's old schedule).
  FD on 2000 samples against held-out reals and against their VAE reconstructions ("decoded"; the decoder's own
  FD floor here is 209). One seed.

| step | FD hold / decay | FD vs decoded hold / decay | img gap hold / decay | img d+g hold / decay | img pair std hold / decay | lat gap hold / decay |
|---|---|---|---|---|---|---|
| 500 | 3520 / 3457 | 2940 / 2874 | +2.34 / +2.29 | 2.96 / 2.94 | 1.29 / 1.32 | +4.49 / +4.31 |
| 1000 | 2660 / 2679 | 2114 / 2136 | +1.72 / +1.84 | 2.45 / 2.56 | 1.05 / 1.11 | +2.96 / +3.14 |
| 1500 | 2177 / 2123 | 1662 / 1604 | +1.48 / +1.76 | 2.15 / 2.38 | 0.89 / 1.05 | +2.62 / +3.06 |
| 2000 | 1829 / 1781 | 1334 / 1273 | +1.47 / +2.08 | 2.07 / 2.53 | 0.85 / 1.09 | +2.46 / +3.31 |
| 2500 | 1636 / 1614 | 1168 / 1128 | +1.38 / +2.39 | 1.98 / 2.73 | 0.84 / 1.20 | +2.31 / +3.57 |
| 3000 | 1477 / 1457 | 1026 / 1007 | +1.28 / +2.53 | 1.91 / 2.87 | 0.82 / 1.31 | +2.17 / +3.76 |
| 3500 | 1383 / 1431 | 959 / 1010 | +1.20 / +2.61 | 1.85 / 2.88 | 0.79 / 1.38 | +2.07 / +3.87 |
| 4000 | 1251 / 1319 | 863 / 921 | +1.11 / +2.61 | 1.80 / 2.93 | 0.74 / 1.41 | +2.01 / +3.88 |

- FD vs decoded reals: the decayed arm was 2-5% ahead from step 1500 to 3000 (1% behind at 1000). It stalled
  from 3000 to 3500 (1007 -> 1010), 75-88% of the way through its schedule (image weight 0.28 -> 0.22), while the
  held arm kept improving (1026 -> 959). It ended 6% behind (921 vs 863; FD vs reals 1319 vs 1251). Colab's run
  made no gain after 11.8k of its 15.9k steps (74% of its schedule, image weight ~0.29; its evaluations were
  ~4k steps apart).
- Its image critic drifted from step 1500 on: gap, loss sum and pair spread rose to the end while the held
  arm's fell (at 4000: +2.61 vs +1.11, 2.93 vs 1.80, 1.41 vs 0.74). That is the Colab image critic's course
  before it blew up (loss sum 1.6-1.7 until 6k steps, 1.9-2.7 over 6k-10k, then 5.5 to 101). The latent
  critic's gap rose too (+3.88 vs +2.01).
- Both critics' weights decay in L_def, so this A/B does not say which one stalls it; the Colab logs point to the
  image critic (the latent critic did not blow up). t3/L_lat (image held, latent decayed) separates the two.
- t3/L_lat (image critic held at 2.0, latent critic decayed 1.0 -> 0.1; otherwise L_hold's arguments), step 4000
  (L_hold / L_def in brackets): FD vs decoded reals 860.2 (862.9 / 920.9); vs real images 1282 (1251 / 1319);
  precision / recall vs decoded reals 0.360 / 0.123 (0.300 / 0.154; 0.295 / 0.127). From step 3000: fd_dec
  1075 -> 926 -> 860, fd 1518 -> 1356 -> 1282. Image critic: gap +1.30, loss sum 1.90, pair spread 0.82
  (+1.11, 1.80, 0.74 / +2.61, 2.93, 1.41). Latent critic: gap +3.80, loss sum 4.03, pair spread 1.01 (+2.01,
  2.38, 0.57 / +3.88, 4.09, 1.01). Rule fixed ~19:05 UTC, before the result: hold D_lat/D_T at 1.0 if fd_dec
  > 889 (L_hold + 3%) or if it improved < 1% per evaluation from step 3000 while L_hold improved >= 1%.
  Neither, so Task 5 keeps the decaying latent schedules. The image critic's decay is what stalled L_def. Single
  seed; the recall gap (0.123 vs 0.154) is outside the rule and unexplained.

## Task 3 GAN step cost (bench/task3_cost.py; real Task 3 configs, per sample, 2026-12-31)
- Forward FLOPs per sample: generator 2.80 G, decoder 4.17 G (64 px, resize up-sampler), image critic 4.51 G,
  latent critic 1.02 G.
- One training step (critic step + generator step; backward 2x forward, input-gradient passes 1x, R1/R2 ~2x per
  input every 8 steps; an estimate): ~90 GFLOPs per sample, image critic 52.5%, decoder 23.1%, generator 12.4%,
  latent critic 11.9%. The two no-gradient decodes of real latents are 9.2%.
- At Colab's 1.47 it/s and batch 256 that is ~34 TFLOP/s achieved (an estimate from the FLOP count, not a
  profile).
- Reading: caching decoded reals (they come from stored posteriors) would save at most ~9%, and the posterior
  samples would become means: not worth it. The image critic is the largest part of the step.

## f8 VAE: up-sampler and crop A/B (bench/vae_bench.py; Task 3/5's latent shape; 2026-12-31)
- Why: the resize up-sampler and crop training were measured on an f4 bench VAE (V0, V_resize, V_crop32). Tasks 3
  and 5 use f8 (64 px -> 8x8 latents; 256 px -> 32x32). These arms repeat both tests at f8.
- t3/V8_sub, t3/V8_res: V0's args except `--channels 32,64,128,128 --blocks 1,1,1,1` (f8, 16 latent channels) and
  `--steps 3000 --eval_every 1000`, with `--up subpixel` or `--up resize`; same seed; both stopped at step 2000.
  The critic starts at step 1050. t3/V8_crop: V8_res's args + `--crop 32 --steps 12000` (4x4 latent crops; the
  critic starts at step 4200).
- Compute per image and step (`flops/bench_step_flops.py <channels> <up>`, scratchpad): sub-pixel 10.19 / 11.97
  GFLOP (critic off / on), resize 11.32 / 13.11 (+11% / +9.5%), resize on 32 px crops 2.83 / 4.03.
  Cumulative: V8_crop step 4000 = V8_res step 1000 (1.00x); V8_crop step 7000 = V8_res step 2000 (0.95x).

| arm (step) | compute, GFLOP per image | PSNR | LPIPS | FD (floor 123.1) | seams v/h: cell 8; 4; 2 |
|---|---|---|---|---|---|
| V8_sub (1000) | 10.2k | 16.91 | 0.314 | 1797.5 | 1.75/1.80; 1.81/1.33; 1.11/1.12 |
| V8_sub (2000) | 22.1k | 17.43 | 0.284 | 1485.8 | 1.57/1.74; 1.62/1.28; 1.11/1.19 |
| V8_res (1000) | 11.3k | 18.44 | 0.270 | 571.5 | 1.04/0.88; 0.96/0.84; 0.77/0.74 |
| V8_res (2000) | 24.3k | 19.11 | 0.229 | 395.8 | 0.96/0.86; 0.90/0.83; 0.79/0.79 |
| V8_crop (1000) | 2.8k | 17.43 | 0.314 | 699.6 | |
| V8_crop (2000) | 5.7k | 18.40 | 0.265 | 489.3 | |
| V8_crop (3000) | 8.5k | 18.99 | 0.236 | 378.0 | |
| V8_crop (4000) | 11.3k | 19.28 | 0.220 | 334.6 | 1.11/1.14; 1.05/1.09; 1.10/1.12 |
| V8_crop (5000) | 15.1k | 19.40 | 0.208 | 284.6 | |
| V8_crop (6000) | 19.1k | 19.45 | 0.200 | 259.5 | |
| V8_crop (7000) | 23.2k | 19.48 | 0.197 | 227.8 | 1.12/1.08; 1.06/1.05; 1.05/1.07 |

- Real test images: cell 8 1.03/1.00, cell 4 1.00/1.00, cell 2 1.00/1.00.
- Up-sampler: the f4 result holds at f8, by a wider margin. At step 2000 resize leads by 1.7 dB, LPIPS 0.229 vs
  0.284, FD 396 vs 1486 (excess over the floor 273 vs 1363), for 10% more compute; step 1000 agrees (f4 at step
  2000: +1.0 dB, LPIPS 0.104 vs 0.126). The sub-pixel decoder's seams at the 8 px latent cell stay large (1.57/1.74
  at step 2000; f4 at its 4 px cell: 1.14/1.31). Six test reconstructions per checkpoint (4x zoom; not committed,
  they are dataset images) show the same: vertical stripes every 8 px and doubled eye features from the sub-pixel
  decoder at both steps, blurred but stripe-free output from the resize decoder.
- Open: the resize decoder's cell edges are smoother than elsewhere, most at 2 px (0.79/0.79 at step 2000, 0.77/0.74
  at 1000; f4: 0.99/0.92). That is about the size of the sub-pixel decoder's 2 px seams (1.11/1.19), in the other
  direction, and not apparent in the six reconstructions. Cause not tested.
- Crops: at equal compute crop training leads at both points. Step 4000 against V8_res at step 1000: 19.28 vs
  18.44 dB, LPIPS 0.220 vs 0.270, FD 335 vs 572. Step 7000 (0.95x the compute of V8_res at step 2000): 19.48 vs
  19.11 dB, LPIPS 0.197 vs 0.229, FD 228 vs 396 (excess over the floor 105 vs 273). It led V8_res at step 2000
  already at 0.62x (step 5000) and 0.79x (step 6000) of that compute. The margin is far smaller than at f4 (+0.4 vs
  +5.5 dB at the second point). One untested reading: on 4x4 latent crops 12 of 16 latent cells touch the
  zero-padded border (f4's crops: 28 of 64), so training sees mostly border context. Task 5's crops have 16x16
  latents.
- Crop seams at step 7000: 1.12/1.08 at 8 px, 1.06/1.05 at 4 px, 1.05/1.07 at 2 px (V8_res at step 2000:
  0.96/0.86, 0.90/0.83, 0.79/0.79): mild seams at the latent cell, smaller deviations from 1 at 4 and 2 px. In six
  test reconstructions the crop arm is visibly sharper (hair strands, eyes) and shows no stripes.
- Decision: Task 3's VAE trains on 32 px crops of its 64 px images (`_vae_stage_defaults().vae_crop = 32`; smoke
  run too; `test_task3_smoke_run_goes_end_to_end` records every VAE batch's crop; a mutation to 0 is caught).

## Decoder experiments E1-E3 (criteria fixed in CHECKPOINT.md ~19:58 UTC, before any result; 2026-12-31)
- KL check (bench/kl_check.py, V8_crop step 7000, f8 bench VAE, kl 1e-3): posterior std = 2.4% of the latent
  spread (1.6-3.1% per channel); decoding the posterior mean vs a posterior sample: PSNR 19.661 vs 19.654 dB
  (45.5 dB between the two decodes), LPIPS 0.1924 vs 0.1930; KL 4.45 nats per element; |grad beta*KL| /
  |grad (L1 + LPIPS)| = 0.024 on the encoder (cosine -0.02), 0.012 on all parameters. No lower-KL arm was run.
- Step cost (bench/vae_step_cost.py, 1 thread, interleaved; forward + L1 + LPIPS + KL + backward of the f8
  bench VAE, 16 x 32 px crops): plain 722 ms, GRN 785 ms (+8.8%), decoder-only 616 ms (-14.8%).
- E1, branches from V8_crop's step-7000 checkpoint (V8_crop at 7000: PSNR 19.478, LPIPS 0.1973, FD 227.8):
  | arm | step 8000 PSNR / LPIPS / FD | step 9000 PSNR / LPIPS / FD | wall time 7000-9000 |
  | C0 control | 19.554 / 0.1922 / 240.2 | 19.726 / 0.1897 / 237.9 | 3620 s |
  | C1 decoder only (encoder frozen, no KL) | 19.712 / 0.1909 / 237.9 | 19.783 / 0.1899 / 237.4 | 3310 s |
  | C2 adversarial weight 0.5 (ours 0.1) | 18.537 / 0.2067 / 230.7 | 18.587 / 0.2040 / 229.2 | 3600 s |
  C1 vs C0 at 9000: FD 0.998x, LPIPS 1.001x -> "keeps up". Its step is 14.8% cheaper (VAE part; ~8.6% in wall
  time here, shared machine), under the 20% the rule asked for -> no decoder-only phase recommended for cost.
  Not a rule outcome: freezing the encoder at 58% of the 12000-step schedule cost nothing measurable over 2000
  steps, which is the premise of fine-tuning the decoder after a generator has been trained on the latents.
  FD moved +5.5% from step 7000 to 8000 in C0 while LPIPS and PSNR improved: FD on this bench is noisy at ~5%.
  C2 vs C0 at 9000: FD 0.963x, LPIPS 1.076x, PSNR -1.14 dB -> "hurts" (LPIPS >= 1.03x); the same at 8000 (FD
  0.961x, LPIPS 1.075x, -1.02 dB). Its effective adversarial weight at 9000 was 0.134 against C0's 0.019 (adaptive
  weight x 0.5 vs x 0.1) and its critic's gap 0.61 against 1.63: the decoder fooled the critic more and lost
  reconstruction quality, with an FD change inside the bench's noise. This agrees with the earlier step-2000
  comparison (Task 3 root cause 2(c)) later in training: the adversarial weight stays 0.1.
- E2, GRN from scratch with V8_crop's exact arguments and batches, against V8_crop (PSNR / LPIPS / FD):
  | step | GRN | V8_crop | FD ratio | LPIPS ratio |
  | 5000 | 19.338 / 0.2076 / 271.7 | 19.395 / 0.2077 / 284.6 | 0.955 | 0.999 |
  | 6000 | 19.460 / 0.2000 / 260.8 | 19.452 / 0.1999 / 259.5 | 1.005 | 1.000 |
  | 7000 | 19.521 / 0.1967 / 241.7 | 19.478 / 0.1973 / 227.8 | 1.061 | 0.997 |
  Neither "helps" (FD <= 0.95x and LPIPS <= 0.98x at all three) nor "hurts" (FD >= 1.05x or LPIPS >= 1.02x at all
  three) -> "no measurable difference" (the prediction), for +8.8% step cost. Step 0 identical (FD 3614.6: GRN
  starts as the identity); 1000: FD 729.6 vs 699.6; 2000: 491.2 vs 489.3. One seed. Context, not tested here:
  GRN was introduced for masked-autoencoder pre-training (ConvNeXt V2, Woo et al., CVPR 2023, arXiv 2301.00808),
  and that paper's supplementary table shows small gains for the V2 architecture under plain supervised training
  and larger ones with the pre-training (read from a search excerpt, not the full table); this VAE trains from
  scratch, with no masking.
- E3, F2: the image critic sees training images as reals (`--img_real pixels`) with the decoder frozen, which
  isolates the real-pixel critic. lgan_bench with L_hold's exact arguments (f4 V0_s2000 VAE, 4000 steps, 1 thread,
  one seed), against L_hold. FD of decoded EMA fakes vs held-out reals; fd_dec vs decoded held-out reals; gap and
  pair spread of the image critic:
  | step | FD F2 / L_hold (ratio) | fd_dec F2 / L_hold | critic gap F2 / L_hold | pair spread F2 / L_hold |
  | 1000 | 2700 / 2660 (1.015) | 2166 / 2114 | 2.08 / 1.72 | 0.965 / 1.054 |
  | 2000 | 1917 / 1829 (1.048) | 1424 / 1334 | 2.39 / 1.47 | 0.802 / 0.849 |
  | 3000 | 1524 / 1477 (1.032) | 1078 / 1026 | 2.55 / 1.28 | 0.714 / 0.816 |
  | 3500 | 1386 / 1383 (1.002) | 947 / 959 | 2.68 / 1.20 | 0.646 / 0.795 |
  | 4000 | 1337 / 1251 (1.069) | 897 / 863 | 2.82 / 1.11 | 0.620 / 0.743 |
  Rule (fixed before the run): helps if FD <= 0.90x L_hold's at step 4000; hurts if FD >= 1.10x or the image
  critic shows the failure signature (gap and pair spread climbing while FD stalls); else inconclusive. FD is
  1.069x, inside both bounds, and the signature is absent (the pair spread falls, and FD keeps falling: 1524, 1386,
  1337) -> "inconclusive". The prediction ("F2 worse than L_hold: the critic can win on the decoder's signature")
  points the same way but is not confirmed: the FD ratio at the eight evaluations after step 0 is 0.991, 1.015,
  0.977, 1.048, 1.048, 1.032, 1.002, 1.069 (FD on the VAE bench moved ~5% between evaluations, E1). What differs
  clearly is the critic: its gap climbs from 2.08 to 2.82 while L_hold's falls from 1.72 to 1.11. Shown real
  pixels, it separates them from decoded fakes more and more easily, and the generator cannot close that gap
  through a frozen decoder.
  Precision 0.131 vs 0.137; recall 0.0035 vs 0.0220 (small counts: 0.0050 vs 0.0060 at step 3500). So a
  real-pixel critic alone is not a fix; F1 (the same critic with the decoder fine-tuned) tests whether it becomes
  one when the decoder can respond.
- E3, F1: the same real-pixel critic with the decoder fine-tuned in the stage (`--img_real pixels --dec_ft 1`,
  encoder frozen; the decoder's adversarial gradient scaled at its last layer to 0.1x a reconstruction anchor's,
  L1 + LPIPS on posterior samples of training images). L_hold's exact arguments otherwise, one seed, against
  L_hold; logged step 4000 at 11:38 UTC on 2027-01-01. FD from ResNet-18 features at 64 px (the bench's), fd_rec /
  psnr_rec = the tuned decoder's reconstructions of held-out images (fd_vae, the frozen decoder's, 209.1):
  | step | FD F1 / L_hold (ratio) | fd_dec F1 / L_hold | critic gap F1 / L_hold | pair spread F1 / L_hold | fd_rec | psnr_rec |
  | 500 | 3586 / 3520 (1.019) | 3006 / 2940 | 2.37 / 2.34 | 1.308 / 1.287 | 203.8 | 22.55 |
  | 1000 | 2723 / 2660 (1.023) | 2206 / 2114 | 2.10 / 1.72 | 0.994 / 1.054 | 192.9 | 22.74 |
  | 1500 | 2288 / 2177 (1.051) | 1787 / 1662 | 2.15 / 1.48 | 0.818 / 0.890 | 183.9 | 22.90 |
  | 2000 | 2007 / 1829 (1.097) | 1534 / 1334 | 2.30 / 1.47 | 0.805 / 0.849 | 175.0 | 23.05 |
  | 2500 | 1938 / 1636 (1.185) | 1481 / 1168 | 2.38 / 1.38 | 0.830 / 0.835 | 170.8 | 23.19 |
  | 3000 | 1798 / 1477 (1.217) | 1351 / 1026 | 2.47 / 1.28 | 0.760 / 0.816 | 165.7 | 23.30 |
  | 3500 | 1653 / 1383 (1.195) | 1225 / 959 | 2.58 / 1.20 | 0.642 / 0.795 | 158.9 | 23.42 |
  | 4000 | 1551 / 1251 (1.240) | 1128 / 863 | 2.49 / 1.11 | 0.553 / 0.743 | 155.4 | 23.52 |
  Rule (fixed before the run): helps if FD <= 0.90x L_hold's at step 4000 and fd_rec <= 1.10x fd_vae; hurts if FD
  >= 1.10x L_hold's or the image critic shows the failure signature; else inconclusive. FD is 1.240x -> "hurts"
  (prediction: unknown). The reconstruction condition holds with room to spare: the tuned decoder reconstructs
  held-out images better than the frozen one (fd_rec 209.1 -> 155.4, PSNR 22.28 -> 23.52 dB). The failure
  signature is absent (pair spread falls, FD keeps falling). Against the frozen-decoder arm F2 (same critic, same
  arguments): FD 1.16x F2's at step 4000 (1551 / 1337). Precision 0.085 vs L_hold's 0.137 (F2 0.131); recall
  0.003 vs 0.022 (F2 0.0035; small counts). So the decoder was not degraded as a reconstructor, yet samples
  decoded by it got worse as the run went on (FD ratio 1.02x at step 500, 1.10x at 2000, 1.18x-1.24x from 2500).
  - Post hoc, the user's question (is F1's higher FD a "false positive" from samples more diverse than the
    reals?), reading fixed before computing it (CHECKPOINT.md "E3 POST HOC, FD SPLIT"): 2000 EMA samples of each
    run from its final weights, the same latent draws for all three, each decoded by its own decoder, against the
    2000 held-out reals (ResNet-18 features at 64 px, as the bench). FD = mean term + covariance term:
    L_hold 1268.9 = 659.9 + 609.0; F1 1570.3 = 837.0 + 733.3; F2 1348.3 = 684.9 + 663.4 (logged 1250.7 / 1551.0
    / 1336.6: another draw). Spread of the fakes' features, total variance over the reals': L_hold 1.098, F1
    1.082, F2 1.005. Precision / recall (k = 3): 0.129 / 0.0160, 0.087 / 0.0035, 0.148 / 0.0040. The
    over-dispersion explanation is contradicted: F1's samples are a little less spread than L_hold's and cover
    fewer real images (recall 0.22x). 59% of F1's excess FD (+177.1 of +301.4) is the mean term: its samples'
    average features moved away from the reals'.
  - Post hoc, decoder swap (the user's question ~18:50 UTC: is the decoder degraded, and how much of that is
    acceptable?), readings fixed before computing (CHECKPOINT.md "E3 POST HOC, DECODER SWAP"): the same 2000 EMA
    samples per run (the FD split's latent draws) decoded by the original decoder D0 and by F1's tuned decoder
    D_F1, FD against the 2000 held-out reals; the checks reproduce the bench's and the FD split's numbers exactly.

    | generator | FD with D0 | FD with D_F1 | ratio | precision D0 / D_F1 |
    |---|---|---|---|---|
    | L_hold | 1268.9 | 1525.9 | 1.203 | 0.129 / 0.098 |
    | F2 | 1348.3 | 1555.2 | 1.153 | 0.148 / 0.090 |
    | F1 | 1312.7 | 1570.3 | 1.196 | 0.131 / 0.087 |

    Reconstructions of the held-out images by D_F1: fd_rec 0.743x D0's (209.1 -> 155.4), PSNR 22.28 -> 23.52
    dB. Readings: S1 degraded (>= 1.05x for both generators trained with D0; prediction: no clear change); S2
    improved (<= 0.90x; as predicted). Beside (S3): F1's FD gap to F2, +222.0 = decoder +257.6 + generator -35.6.
    F1's generator decoded by D0 scores 0.974x F2's, so the gap is the decoder's; this contradicts both readings
    in the next paragraph, which had the generator slowed. D_F1 is not tuned to its own generator: it degrades
    F1's latents (1.196x) as much as the others'. The mean term grows by 124-156 with D_F1, the covariance term
    by 83-103. So the decoder got better on the encoder's latents and worse on generated ones, the only kind it
    decodes at inference. F3's decoder tells whether the reconstruction anchor alone does this (it trains the
    decoder only on the encoder's posterior samples) or the adversarial gradient does.
  F1 resumed twice from its checkpoints (container restart: at step 1001; OOM kill at 07:47, my error: at step
  2501). The checkpoint restores the generator, EMA, critics, decoder, all optimisers and torch's random state (the
  bench's only random source). Checked bit for bit later (2027-01-01 ~21:00 UTC, after the fourth container
  restart): the resume was not exact. The checkpoint is written after step N's evaluation and before its training
  step, and the bench restarted at N + 1, so F1 ran 3998 of its 4000 updates and from each resume on drew the
  previous step's random numbers (F3's sequence, one step behind after 1001 and two after 2501). Fixed in ae3704b
  (a test resumes a run and compares it with the uninterrupted one bit for bit). The same holds for every run of
  this bench and of the VAE and pixel-GAN benches resumed before the fix: F2 (at 2501), L_def and L_hold (at 1),
  L_lat (1501), V_resize (1); C0-C2 branched at 7001 from one copied checkpoint, all alike. I keep the verdicts:
  one or two updates in thousands are far below what the readings measure. The FD ratio shows no jump at either resume
  (1.023x at 1000, 1.051x at 1500; 1.185x at 2500, 1.217x at 3000). My reading, not tested (contradicted by the
  decoder swap above): either the decoder's adversarial gradient absorbs part of the critic's pressure that should
  reach the generator, or the decoder moving during the stage (the generator chases a changing map) slows the
  generator. F3 (the anchor alone, `--dec_adv 0`, the same random draws up to step 1000, then offset as above) was
  to separate the two; its readings were fixed at ~05:15 UTC, before it started (CHECKPOINT.md).
- F3 (F1's arguments with `--dec_adv 0`: the decoder trains on its reconstruction anchor alone, L1 + LPIPS on
  posterior samples of training images, beside the same real-pixel critic; resumed once, exactly, at its
  step-3000 training step after the container restart of ~20:46 UTC; ended 2027-01-01 23:48 UTC, 4000 steps, 1
  thread):

  | step | FD F3 | FD F2 | F3 / F2 | FD F1 | F1 / F3 | fd_rec F3 | PSNR F3 |
  |---|---|---|---|---|---|---|---|
  | 500 | 3546 | 3489 | 1.016 | 3586 | 1.011 | 205.2 | 22.55 |
  | 1000 | 2641 | 2700 | 0.978 | 2723 | 1.031 | 196.4 | 22.73 |
  | 1500 | 2246 | 2128 | 1.055 | 2288 | 1.019 | 187.9 | 22.89 |
  | 2000 | 1929 | 1917 | 1.006 | 2007 | 1.040 | 183.0 | 23.03 |
  | 2500 | 1869 | 1714 | 1.091 | 1938 | 1.037 | 175.0 | 23.16 |
  | 3000 | 1714 | 1524 | 1.124 | 1798 | 1.049 | 171.4 | 23.28 |
  | 3500 | 1562 | 1386 | 1.127 | 1653 | 1.058 | 168.7 | 23.40 |
  | 4000 | 1502 | 1337 | 1.124 | 1551 | 1.032 | 164.4 | 23.51 |

  Readings at step 4000 (f3_read.py; recomputed from the logs, the same): (i) F1 against F3: FD 1.032x, fd_rec
  0.945x -> no measurable difference, so by the rule the anchor-only version is preferred (predicted: no
  measurable difference). (ii) F3 against F2 (same critic, frozen decoder): FD 1.124x -> fine-tuning the decoder
  on reconstruction alone hurts (predicted: unknown). (iii) fd_rec 164.4 <= 230.0 (1.10x fd_vae) -> pass (PSNR
  22.28 -> 23.51 dB). Beside: FD 1.201x L_hold's (F1 1.240x, F2 1.069x); precision 0.097 (F1 0.085, F2 0.131,
  L_hold 0.137); recall 0.002 (F1 0.003, F2 0.004, L_hold 0.022); the image critic's gap 3.10 (F1 2.49, F2 2.82,
  L_hold 1.11). F3's FD ratio to F2 rose over the run as F1's did (about 1.0x up to step 2000, 1.09x at 2500,
  1.12x-1.13x from 3000), while its reconstructions improved at every evaluation. So the anchor alone makes the
  decoded samples worse than the frozen decoder does, about as much as anchor plus adversarial gradient (F1):
  the damage is not the adversarial part's.
  - Post hoc, the full decoder swap (readings S1-S3 fixed ~18:57 UTC, CHECKPOINT.md "E3 POST HOC, DECODER SWAP";
    ended 2027-01-02 00:01 UTC): the same 2000 latent draws per generator as above, decoded by D0, D_F1 and
    D_F3 (ratios to D0 in brackets).

    | generator | FD with D0 | with D_F1 | with D_F3 | precision D0 / D_F1 / D_F3 |
    |---|---|---|---|---|
    | L_hold | 1268.9 | 1525.9 (1.203) | 1504.7 (1.186) | 0.129 / 0.098 / 0.096 |
    | F2 | 1348.3 | 1555.2 (1.153) | 1538.8 (1.141) | 0.148 / 0.090 / 0.087 |
    | F1 | 1312.7 | 1570.3 (1.196) | 1545.5 (1.177) | 0.131 / 0.087 / 0.087 |
    | F3 | 1295.8 | 1516.5 (1.170) | 1494.9 (1.154) | 0.142 / 0.095 / 0.098 |

    Reconstructions: fd_rec D_F3 0.786x D0's (209.1 -> 164.4), PSNR 23.51 dB (D_F1 0.743x, 23.52 dB). S1 for
    D_F3: degraded (1.186 / 1.141, >= 1.05 for both; prediction: no clear change, wrong, as for D_F1). S2:
    improved (as predicted). S3: F3's gap to F2, +146.6 = decoder +199.1 + generator -52.5: F3's generator
    decoded by D0 scores 0.961x F2's and 1.021x L_hold's, so, as for F1, the whole gap is the decoder's.
  - The user's theory (readings U1 / A1 fixed ~19:38 UTC, before computing, CHECKPOINT.md): early samples are
    worse because the generator's latents start away from the encoder's, to which the decoder is tuned, and the
    penalty should shrink as the generator fits them; hence a decoder trained on reconstruction alone at first,
    with the adversarial part raised later. U1: F1's decoder held fixed, F3's generator at steps 2500 / 3000 /
    3500 / 4000 (the same draws): extra FD over D0 +213.6 / +222.0 / +226.4 / +220.8, while that generator's FD
    with D0 fell from 1688.0 to 1295.8; dFD(4000) / dFD(2500) 1.034, a change of +7.2 against a noise bar of
    3e = 26.5 (two draws at step 2500) -> no clear change (the theory predicted a shrink; my prediction: no clear
    change). A1: the adversarial part does not make the decoder better on generated latents: S1 of D_F1 minus S1
    of D_F3 +0.017 / +0.012 -> no clear difference (predicted). Beside: F3's own decoder held fixed on F3's
    generator, which trained with it: +191.9 / +197.8 / +202.5 / +199.1, flat as well. F1's decoder adds +207 to
    +258 to every generator, whether its FD with D0 is 1269 or 1688: about constant in absolute terms, so a
    growing fraction as generators improve. Consequence as fixed: the ramp's premises fail on this bench's
    budget; they may still hold closer to convergence, which the bench does not reach (FD ~1300 against the
    decoder's 209). F4, the ramp itself, runs on.
- F4, the user's schedule (readings fixed ~19:53 UTC 1 January, before it started; CHECKPOINT.md): F3's
  arguments with `--dec_adv 0 0.2`, a cosine from the anchor alone at step 0 to an adversarial weight of 0.2 at
  step 4000 (average 0.1, F1's constant, so only the timing differs); restarted from its step-0 evaluation
  after the container restart of ~20:46 UTC (exact resume); ended 2027-01-02 07:00 UTC, 4000 steps, 1 thread.
  dec_adv is the logged window mean:

  | step | FD F4 | FD F1 | F4 / F1 | FD F2 | F4 / F2 | fd_rec F4 | PSNR F4 | dec_adv |
  |---|---|---|---|---|---|---|---|---|
  | 500 | 3559 | 3586 | 0.992 | 3489 | 1.020 | 205.0 | 22.55 | 0.003 |
  | 1000 | 2742 | 2723 | 1.007 | 2700 | 1.015 | 197.5 | 22.74 | 0.017 |
  | 1500 | 2187 | 2288 | 0.956 | 2128 | 1.028 | 184.0 | 22.90 | 0.045 |
  | 2000 | 1925 | 2007 | 0.960 | 1917 | 1.004 | 176.4 | 23.04 | 0.081 |
  | 2500 | 1762 | 1938 | 0.909 | 1714 | 1.028 | 170.7 | 23.18 | 0.119 |
  | 3000 | 1659 | 1798 | 0.922 | 1524 | 1.088 | 163.3 | 23.29 | 0.155 |
  | 3500 | 1525 | 1653 | 0.923 | 1386 | 1.100 | 157.0 | 23.38 | 0.183 |
  | 4000 | 1480 | 1551 | 0.954 | 1337 | 1.107 | 153.7 | 23.48 | 0.197 |

  Readings at step 4000 (f4_read.py): (a) F4 against F1: FD 0.954x, fd_rec 0.990x -> no measurable difference
  (helps needed FD <= 0.90x; my prediction; the user's theory predicted helps). (b) F4 against F2 (same critic,
  frozen decoder): FD 1.107x -> scheduled fine-tuning hurts (predicted; the theory: at least not hurts). (c)
  fd_rec 153.7 <= 230.0 (1.10x fd_vae) -> pass (PSNR 22.28 -> 23.48 dB). (d) D_F4 on L_hold's and F2's step-4000
  latents (seed 0, the same 2000 draws as the full swap): FD 1533.4 / 1563.5 against D0's 1268.9 / 1348.3, 1.208x
  / 1.160x -> degraded (predicted); precision 0.100 / 0.087 against 0.129 / 0.148; reconstructions 0.735x D0's ->
  improved. Beside: FD 1.183x L_hold's (F1 1.240x, F3 1.201x, F2 1.069x); precision 0.103, recall 0.0075 (F1
  0.085 / 0.0030, F2 0.131 / 0.0035). S1 of D_F1 / D_F3 / D_F4: L_hold 1.203 / 1.186 / 1.208, F2 1.153 / 1.141 /
  1.160: the three tuned decoders degrade generated latents alike. F4's own generator: FD 1247.8 with D0, 1485.9
  with D_F4 (1.191x; F1's 1.196x, F3's 1.154x); decoded by D0 it scores 0.983x L_hold's and 0.925x F2's, so, as
  for F1 and F3, the gap is the decoder's. By step, F4 / F1 stayed at 0.91x-1.01x; F4 / F2 was 1.00x-1.03x up
  to step 2500 and 1.09x-1.11x from 3000, as F1's and F3's ratios to F2 rose (F3, the anchor alone, 1.09x at
  2500 and 1.12x from 3000): the pattern does not follow the weight. Consequence as fixed (SCHEDULE RULE ~01:20
  UTC 2 January, from (a) only): no measurable difference -> the constant, dec_adv (0.1,), stays the default in
  Task 3 and Task 5 (no code change).

## Task 5 dress rehearsal and the wm_adv_cap A/B (bench/t5_rehearsal.py; 2026-12-31)
- Setup: Task 5's own run() with prepare_data and the feature network monkeypatched: coloured Moving MNIST (2
  digits moving 2-4 px per frame and bouncing, 64 px, 360 training clips x 24 frames, 40 held-out clips of test
  digits), embedding = ResNet-18 features of each clip's middle frame projected to 768-d; VAE (32,64,128,128) f8,
  16x8x8 latents, resize up-sampler, 32 px crops, 0.5 h; world GAN batch 16; G_img 0.8M, G_wm 4.6M, D_lat 0.8M,
  D_img 1.0M, D_T 0.8M parameters. FD/KID from ResNet-18 features (not Inception). One seed. Pass criteria fixed
  before any world-GAN result (CHECKPOINT.md): (1) finite losses, budget completes; (2) latent MSE below copy at
  every horizon 1..8; (3) image FID lower at the final evaluation than at the first; (4) no critic failure
  signature (rising d_loss and pair spread with gap near 0, or a gap that keeps growing while d_loss -> 0); (5)
  rollout grids continue the digits' motion and image grids show digit-like shapes.
- VAE: test PSNR 17.53, SSIM 0.836, LPIPS 0.181, rFID (ResNet) 405, seams 1.17/1.22 (real 1.12/1.13). Its
  reconstructions are much dimmer than the real frames (some strokes vanish), so the stage's rollout grids, which
  put real context frames beside decoded predictions, show even a perfect prediction as faded.
- First run (3 threads, 2.5 h; clean up to step 889, see the perturbation note):
  | step | h | FD img | KID x1e3 | PSNR t8 | wm t1/t4/t8 | copy t1/t4/t8 | frame KID t8 |
  | 373 | 0.25 | 686.8 | 12002 | 21.31 | 0.361/1.241/1.631 | 0.379/1.278/1.636 | 8494 |
  | 698 | 0.47 | 505.4 | 9914 | 21.66 | 0.392/1.234/1.574 | 0.379/1.278/1.636 | 9516 |
  | 889 | 0.69 | 559.3 | 10888 | 20.31 | 0.389/1.407/1.706 | 0.379/1.278/1.636 | 8525 |
  Critics (means between evaluations): D_lat d_loss 0.19 -> 0.11, gap 2.4-2.6; D_T d_loss 0.19 -> 0.10, gap
  2.1-2.8; D_img d_loss 0.64-0.67, gap 0.06-0.12 (near chance). Train wm_mse_ctx flat 0.38-0.39 (copy ~0.38).
- Gradient terms (t5_grad_terms.py, 3 batches each). Step 373: |grad| on G_wm: MSE 1.16-1.48, context MSE
  0.26-0.30, D_lat 2.64-4.24, D_T 3.79-4.56; cosine with the MSE gradient: D_lat +0.06..+0.22, D_T -0.36..-0.39.
  On G_img: D_lat 11-11.8, OT (unweighted) 8.7-9.8, D_img 0.05-0.21. Step 899: G_wm: MSE 1.95-2.18, context
  0.34-0.41, D_lat 2.82-6.25, D_T 4.45-4.87; cosine D_lat +0.32..+0.46, D_T -0.64..-0.72. G_img: D_lat 20-23,
  OT 11.6-12.8, D_img 1.7-2.3.
- MSE-only control (t5_mse_only.py, 700 steps, first 8 frames of the 40 held-out clips): below copy, but see
  the A/B's post-hoc reading below: shrinking toward the mean also is.
  | step | t1 | t2 | t3 | t4 | context | (copy: 0.365 / 0.740 / 1.022 / 1.253; context 0.374) |
  | 100 | 0.317 | 0.574 | 0.727 | 0.824 | 0.324 |
  | 200 | 0.288 | 0.522 | 0.667 | 0.760 | 0.294 |
  | 300 | 0.274 | 0.495 | 0.630 | 0.721 | 0.281 |
  | 400 | 0.265 | 0.477 | 0.611 | 0.713 | 0.276 |
  | 500 | 0.259 | 0.468 | 0.601 | 0.700 | 0.271 |
  | 600 | 0.254 | 0.456 | 0.582 | 0.678 | 0.265 |
  | 700 | 0.249 | 0.450 | 0.582 | 0.683 | 0.263 |
- Perturbation: 18:28-18:56 UTC, extra single-thread jobs on the 4 cores slowed the 3-thread run ~20x (25 steps
  in 24 min with two evaluations); its wall-clock schedules advanced ~0.3 h almost without steps. It was stopped
  at 19:30 and replaced by the A/B's control arm.
- A/B (control vs `wm_adv_cap` 1.0 against the weighted MSE anchor; the first run's VAE; 1 thread each, side by
  side, 3.5 h, same seed; criteria fixed before the runs: the rehearsal's (1), (3), (4), (5); (b) final latent
  MSE below copy at every horizon and below the control's at 1 and 8; (c) frame KID t8 at most 10% above the
  control's; (d) image FID at most 10% above the control's):
  | arm, step | FD img | frame KID t8 | PSNR t8 | wm t1 / t4 / t8 |
  | ctrl 378 | 688.5 | 8374 | 20.84 | 0.363 / 1.251 / 1.629 |
  | ctrl 1044 | 566.6 | 8807 | 20.08 | 0.419 / 1.613 / 1.731 |
  | ctrl 1653 | 583.0 | 9904 | 19.61 | 0.350 / 1.659 / 1.660 |
  | ctrl 2350 | 569.1 | 10544 | 20.74 | 0.359 / 1.595 / 1.616 |
  | ctrl final 2566 | 559.7 | 10555 | 20.82 | 0.361 / 1.597 / 1.606 |
  | cap 379 | 468.4 | 12494 | 23.97 | 0.280 / 0.781 / 0.896 |
  | cap 1034 | 552.6 | 12353 | 23.96 | 0.266 / 0.795 / 0.996 |
  | cap 1626 | 529.1 | 12311 | 23.96 | 0.258 / 0.794 / 1.044 |
  | cap 2316 | 498.5 | 12361 | 23.96 | 0.253 / 0.774 / 1.051 |
  | cap final 2530 | 496.0 | 12346 | 23.97 | 0.251 / 0.771 / 1.046 |
  Copy t1..t8: 0.379 0.751 1.051 1.278 1.439 1.541 1.604 1.636. Final full curves: ctrl 0.361 1.081 1.519 1.597
  1.634 1.699 1.717 1.606; cap 0.251 0.473 0.639 0.771 0.870 0.949 1.002 1.046. No non-finite value in either
  log. Critics (d_loss / gap, steps 250 -> 1250 -> 2500): ctrl D_lat 0.144 / 2.52 -> 0.132 / 2.35 -> 0.156 /
  2.47, D_T 0.150 / 2.14 -> 0.182 / 1.99 -> 0.036 / 3.76; cap D_lat 0.108 / 2.78 -> 0.149 / 2.28 -> 0.059 / 3.65,
  D_T 0.144 / 2.25 -> 0.089 / 2.84 -> 0.019 / 4.92.
  Outcome: (1) both pass; (3) ctrl passes, cap fails (468.4 -> 496.0); (4) cap fails (D_T's gap grows while its
  d_loss -> 0), ctrl's D_T does the same over steps 1250-2500; (5) both fail (cap's predicted digits vanish
  within 3-4 frames; ctrl's become colour blobs that stay in place); (b) passes; (c) fails (+17%); (d) passes
  (-11%). Rule: a failed rehearsal criterion -> no claim; wm_adv_cap stays off.
- Post hoc (after the verdict; t5_mse_only.py --init_ckpt <arm>/worldgan/world_gan.pt --steps 0 on its 40
  held-out clips, and $S/e4/baselines.py, not in the repo). Fading = mean brightness of the decoded predictions /
  of the decoded real frames (so the VAE's dimming cancels), t1 / t4 / t8: ctrl 0.72 / 0.79 / 0.84; cap 0.79 /
  0.10 / 0.05. Latents normalised (held-out mean 0.001, variance 0.989). Baselines on the same clips: zeros
  0.99 at every horizon (fade 0.016); copy 0.365 0.740 1.022 1.253 1.416 1.516 1.582 1.594 (fade 0.99 / 0.94 /
  0.97); shrunken copy alpha_k x last, alpha_k least squares on the 360 training clips (0.798 0.611 0.481 0.384
  0.314 0.266 0.233 0.215): 0.332 0.602 0.758 0.857 0.911 0.936 0.953 0.961 (fade 0.075 / 0.022 / 0.018). Same
  clips: cap 0.246 0.465 0.609 0.727 0.810 0.876 0.950 1.026; ctrl 0.346 1.026 1.436 1.521 1.588 1.626 1.680
  1.570. The cap's model is below the shrunken copy at t1-t6 and fades; the control is above zeros from t2 on.
  E4's MSE-only arm M0 (beta1 0) fades from step 100: fade 0.17 / 0.03 / 0.02 at steps 100 and 200 (t1 / t4 / t8
  MSE 0.317 / 0.819 / 0.908, then 0.289 / 0.767 / 0.916).
- E4 result (bench/t5_mse_only.py, 6000 steps, 1 thread each; criteria in CHECKPOINT.md before the results).
  Held-out latent MSE t1 / t4 / t8 and fade t1 / t4 / t8:

  | step | M0 (Adam beta1 0) | M9 (beta1 0.9) | M9 / M0 at t4 |
  |---|---|---|---|
  | 2000 | 0.224 / 0.614 / 0.813; 0.28 / 0.03 / 0.02 | 0.224 / 0.610 / 0.789; 0.33 / 0.05 / 0.03 | 0.993 |
  | 4000 | 0.202 / 0.570 / 0.731; 0.39 / 0.05 / 0.03 | 0.201 / 0.569 / 0.766; 0.42 / 0.06 / 0.03 | 0.997 |
  | 6000 | 0.195 / 0.557 / 0.716; 0.41 / 0.06 / 0.03 | 0.192 / 0.560 / 0.768; 0.41 / 0.07 / 0.05 | 1.005 |

  Readings: momentum hypothesis refuted (ratio within 0.95-1.05 at all three steps); M0's t4 falls 2.4% from
  4000 to 6000 (slow learning, between the "still learning" and "plateau" limits); both fade. Against the
  shrunken copy, t1..t8: M0 0.59 0.56 0.61 0.65 0.68 0.70 0.72 0.74; M9 0.58 0.56 0.61 0.65 0.69 0.73 0.77 0.80.
- The A/B's models post hoc with 4 samples per clip (t5_mse_only.py --steps 0 --init_ckpt ... --ens 4
  --train_eval 40; held-out t1..t8). ctrl: training / held-out t1 MSE 1.09; latent energy ratio 0.93-1.09;
  ensemble spread 0.000 0.022 0.039 0.059 0.051 0.044 0.043 0.057; ensemble-mean MSE 0.346 ... 1.521 (its single
  sample 0.346 ... 1.570). cap: 1.08; energy 0.90 0.82 0.70 0.61 0.57 0.54 0.53 0.54; spread 0.010 ... 0.072;
  ensemble-mean MSE 0.240 ... 0.966. Neither memorises; both nearly ignore their noise input.
- How shrunken latents decode (bench/shrink_decode.py; 2027-01-01 ~00:21 UTC). Decoding alpha x (normalised latent)
  of real images, relative to the unshrunk decode (brightness / contrast = per-image std):

  | alpha | E1 control VAE, anime, 9000 steps (256 images) | rehearsal VAE, Moving MNIST, 30 min (192 frames) |
  |---|---|---|
  | 0.9 | x1.013 / x0.940 | x0.320 / x0.399 |
  | 0.8 | x1.026 / x0.874 | x0.081 / x0.078 |
  | 0.6 | x1.047 / x0.727 | x0.029 / x0.015 |
  | 0.4 | x1.059 / x0.560 | x0.021 / x0.014 |
  | 0.0 | x1.069 / x0.270 | x0.014 / x0.013 |

  The anime VAE washes frames out toward an average image in proportion to alpha; the rehearsal VAE has a cliff
  (a 10% shrinkage removes ~2/3 of the frame). The rehearsal's "fade to black" is mostly its weak VAE on a black
  background; on natural frames the same regression to the mean would show as a gradual loss of contrast. The
  latent energy ratio transfers between the two; the brightness ratio does not.


## Energy score: what it sees as the event grows (toys; 2027-01-01 ~00:55-01:10 UTC)
Why: the energy score is E5's candidate loss for the world model's fading (Task 5 root cause 10), and its weak
points had to be checked before reading E5. All runs: CPU, 1 thread, seconds to minutes.
- Cost. The score needs m samples per input (E5: m = 2), so a step costs m generator passes plus m(m-1)/2
  distances, each linear in the event size; no distribution is enumerated. 100 steps of the E5 bench: MSE 116 s,
  energy score 232 s (same settings and held-out clips, busy machine: about 2x).
- Sensitivity (bench/score_sensitivity_toy.py). Target: one blob at a random position in a length-D signal.
  Gap of each candidate's score to the true distribution's (m = 2, 4000 targets):

  | D | average (MSE's optimum) | average + iid noise, true variance | average + Gaussian, true covariance |
  |---|---|---|---|
  | 16 | +54.6% | +7.8% | +3.9% |
  | 64 | +43.9% | +1.1% | +0.4% |
  | 256 | +41.5% | +0.0% | -0.0% |
  | 1024 | +41.5% | +0.0% | -0.0% |

  The whole-signal energy score always penalises regression to the mean (so it removes the incentive to fade at
  any size), but from 256 values up it cannot tell structured samples from noise with the right per-dimension
  variance: whole-vector distances concentrate. E5 scores 1024-value latent frames jointly. Per-element CRPS
  (each value scored alone, the weather models' loss) separates the iid candidate by +9.1% / +17.7% / +4.8% at
  D = 16 / 256 / 1024, but through the marginals' shape (a blob's values are mostly ~0, Gaussian noise's are
  not), not through dependence: on an 8x8x4 blob frame, a candidate whose values are drawn independently from
  their exact marginals is -0.2% from the truth under per-element CRPS, +1.3% under the whole-frame energy score,
  and +9.2% under per-element CRPS of the frame average-pooled at scales 1, 2, 4 and 8 (last part of the script;
  cocogoat.losses.
  multiscale_crps; test_multiscale_crps_sees_dependence_that_per_element_crps_cannot asserts it on its own draw).
- Training (bench/score_training_toy.py; 3-layer MLP generator, D = 64, 3000 steps, seeds 0 / 1 / 2). Structure =
  cosine of each sample with its best-matching single blob (true samples 0.978); noise per output value (like
  the world model's per-token noise) or one 8-dim vector per sample (like FGN's global noise):

  | loss | noise | blob cosine | energy score | per-element CRPS |
  |---|---|---|---|---|
  | energy score, whole vector | per value | 0.648 / 0.669 / 0.663 | 0.158-0.159 | 0.105-0.106 |
  | energy score, whole vector | global | 0.716 / 0.727 / 0.717 | 0.158 | 0.101 |
  | per-element CRPS | per value | 0.269 / 0.270 / 0.269 | 0.189-0.192 | 0.089-0.091 |
  | per-element CRPS | global | 0.247 / 0.290 / 0.285 | 0.183-0.189 | 0.088-0.089 |
  | multi-scale CRPS (pool 1-64) | per value | 0.669 / 0.652 / 0.743 | 0.162-0.168 | 0.090-0.091 |
  | multi-scale CRPS (pool 1-64) | global | 0.787 / 0.757 / 0.790 | 0.161-0.163 | 0.089-0.090 |
  | MSE (seed 0) | global | 0.368, peaks at 34 of 64 positions | 0.223 | 0.128 |
  | Haar CRPS (averages + half-cell differences; added ~02:03) | per value | 0.745 / 0.754 / 0.739 | 0.160-0.162 | 0.091 |
  | Haar CRPS | global | 0.796 / 0.774 / 0.767 | 0.160 | 0.090-0.091 |

  With 8 samples per input instead of 2 (global noise, seed 0 only; scratch variant of the script): energy score
  0.814, multi-scale CRPS 0.829, Haar CRPS 0.813. More samples help every loss, the energy score most (0.716 ->
  0.814), and shrink the differences between them; none reaches real samples.

  The energy-score generator gets within 0.4-1.1% of the true distribution's score (0.157) with partly formed
  blobs: the score has little left to say about structure. Per-element CRPS alone gives the least structure,
  global noise or not (here 8 noise dims for 64 outputs: not FGN's 32 for 87 million). Multi-scale CRPS with
  global noise gives the most, but no arm comes close to real samples. Limits: a toy, an MLP, a blob-specific
  structure metric, 3 seeds.
- Sources checked (web, 2027-01-01 ~00:40-01:00 UTC). Strictly proper: Gneiting & Raftery, JASA 102(477), 2007.
  Neural generative regression with it: Shen & Meinshausen, engression, arXiv 2307.00835. ECMWF's AIFS-CRPS
  (Lang et al., arXiv 2412.15832) trains on an "almost fair" CRPS, alpha = 0.95, because the fair form lets one
  member drift when the others match the target; 2-4 members per sample; noise per grid point through
  conditional layer norms; reports realistic variability in long rollouts where the MSE model smooths, and
  excess small-scale energy without a fix; a multi-scale loss follows (Lang, Leutbecher & Maciel, arXiv
  2506.10868, abstract only). Google DeepMind's FGN (Alet et al., arXiv 2506.10772) trains on per-location fair
  CRPS with 2 members and one 32-dim noise vector shared by all locations through conditional layer norms; its
  authors' explanation for the good joint structure (the low-dimensional shared noise) is, in their words,
  "likely", without an ablation. Scoring rules as a GAN replacement: Pacchiardi, Adewoyin, Dueben & Dutta, JMLR
  25 (2024), arXiv 2112.08217. Generalised energy score in few-step diffusion: De Bortoli, Galashov et al., ICML
  2025, arXiv 2502.02483 (lambda < 1 is improper and under-disperses). Weak sensitivity to dependence in high
  dimension: Pinson & Tastu (2013) and Alexander et al. (arXiv 2101.12693), seen in search results only; a
  dissent, arXiv 1910.07325, likewise. Variogram score for dependence: Scheuerer & Hamill, MWR 143(4), 2015.
  Random 1-D projections as a linear-cost distribution match: LeJEPA (Balestriero & LeCun, arXiv 2511.08544).
  No world model trained on the energy score was found. CORRECTED ~02:10 UTC after a targeted search: the energy
  score has been used with JEPA before. ProSMIN (Vahidi et al., LMU Munich, arXiv 2309.02048, 2023) predicts a
  Gaussian over latent representations and trains it with the energy score (and a kernel score). Energy T-JEPA
  (an unpublished text JEPA, GitHub TracDucAnh/Energy-T-JEPA) gives its predictor a noise input and trains K = 16
  samples with the energy score (beta 1.5): it ties MSE on GLUE at 10M sentences, at 2.8x the pretraining
  compute, single runs. Branch-JEPA (City University of Hong Kong and Tencent, alphaxiv 2607.05238, 2026) trains
  K = 6 predictor branches with a router on a probability-weighted energy score (Argoverse 2 trajectories: energy
  score 5.8-6.5% better than matched assignment and transport objectives). No LeCun-authored use was found: his
  group's JEPA world models train deterministic predictors on squared L2 error ("energy" = prediction error) with
  VICReg or SIGReg, random 1-D projections tested for Gaussianity (EB-JEPA, arXiv 2602.03604; LeWorldModel, arXiv
  2603.19312); neither discusses multimodal futures or scoring rules. VJEPA (Huang, arXiv 2601.14354) makes JEPA
  probabilistic with a variational objective instead.
- Why the whole-vector score misses structure (bench/score_projection_check.py; D = 256). The energy score equals
  C_d x the mean CRPS of 1-D projections onto uniformly random directions (the energy distance as an average of
  projected 1-D distances, Baringhaus & Franz 2004, as cited by arXiv 1911.02753; checked: 1.4186 vs 1.4201 for
  the truth, 1.4262 vs 1.4282 for its Gaussian twin with the same mean and covariance). Most projections of
  high-dimensional data are nearly Gaussian (Diaconis & Freedman, Ann. Statist. 12(3), 1984): the projected
  truth's median excess kurtosis is -0.13 along random directions and 24.0 along averages of 8 neighbouring
  values. So along random directions the twin scores 0.6% worse than the truth, along the local averages 43%
  worse. The energy score weighs all directions alike and so sees mostly means and covariances; scoring chosen
  directions where the data are not Gaussian (local averages, local differences) keeps the structure. Weather
  models already use pooled and multi-scale CRPS, chosen empirically; no source read derives it this way or
  uses it for a latent video world model or a JEPA.
- Does a larger dataset make those directions Gaussian? No (bench/score_gaussianity_check.py, MNIST training
  digits). Excess kurtosis (0 for a Gaussian, -2 its minimum) at 600 / 6k / 60k images: centre pixel -1.80 /
  -1.82 / -1.83 (ink or no ink: nearly two-valued); 2x2 average -1.59 / -1.63 / -1.62; 2x2 left-right difference
  2.31 / 2.93 / 2.85 (peaked at zero, heavy tails); 4x4 top-bottom difference 0.16 / 0.25 / 0.27; 14x14 average
  0.42 / 0.19 / 0.29; whole-image average 0.05 / 0.29 / 0.22; random unit direction (median of 200) 0.03 / 0.05 /
  0.04. More data estimates each shape better; it does not move it toward 0. The central limit theorem is about
  sums of many values: the mean of the centre pixel over m random images has excess kurtosis -1.82 (m = 1),
  -0.18 (10), -0.05 (100), -0.05 (1000; 20k batches, estimation noise about 0.03). Inside one image the same
  happens to directions that add up many pixels (random directions, the whole-image average), and the coarser
  local differences are already close (0.27); the finest scales carry most of the non-Gaussian signal. Kurtosis
  near 0 does not prove a distribution Gaussian; values far from 0 prove it is not. Natural images: responses of
  oriented bandpass filters "had sharp peaks at zero, and much longer tails than a Gaussian density" (Field 1987
  and Daugman 1989, as reviewed by Simoncelli & Olshausen, Annu. Rev. Neurosci. 24, 2001, which adds that "the
  density along any axis of a multi-dimensional Gaussian must also be Gaussian", so this rules out a Gaussian
  image density); the review also reports positive kurtosis for filtered natural movies (van Hateren & Ruderman
  1998).


## E5: energy-score loss on the MSE-only bench (readings fixed in CHECKPOINT.md 2027-01-01 00:16 UTC; result 07:05 UTC)
- Setup: bench/t5_mse_only.py as E4's M0 (6000 steps, pace 1.667e-4, Adam beta1 0, horizon 8, 1 thread, one
  seed) with --ens 4 --train_eval 40 --save --ckpt_every 500. TW: the MSE terms (M0 again). ES: the energy score
  over two rollouts per context (cocogoat.losses.energy_score). Both restarted from scratch after the container
  restart of ~02:51 UTC. The restarted runs reproduce the killed runs' rows exactly (TW to step 2300, ES to
  1700), and TW reproduces M0 bit for bit at all 61 evaluations (steps 0-6000).
- Readings at step 6000 (40 held-out clips; TW the reference). R5 comes from the post-hoc evaluation of each
  --save file, which makes its own noise draws (ES's brightness there: 0.76 / 0.49 / 0.38):

  | reading | rule | ES | TW | ES passes |
  |---|---|---|---|---|
  | R1 decoded brightness / real, t1 / t4 / t8 | >= 0.7 at all three | 0.71 / 0.48 / 0.35 | 0.41 / 0.06 / 0.03 | no |
  | R1b latent energy ratio, t1 / t4 / t8 | 0.8-1.25 | 0.98 / 1.02 / 1.01 | 0.77 / 0.51 / 0.37 | yes |
  | R2 ensemble-mean MSE, t1 / t4 | <= 1.15x TW's | 0.248 / 0.719 (1.28x / 1.29x) | 0.194 / 0.558 | no |
  | R3 energy score (4 samples), t1 ... t8 | below TW's at every horizon | 0.31 ... 0.61 (0.76-0.78x) | 0.41 ... 0.79 | yes |
  | R4 digit strokes at t4 (grid) | >= 3 of 4 clips | 1 of 4 | - | no |
  | R5 pooled energy at t4, scales 1 / 2 / 4 / 8 | 0.67-1.5 at all four | 1.00 / 0.86 / 0.88 / 1.26 (D5 0.23) | 0.51 / 0.63 / 0.74 / 0.79 (D5 0.67) | yes (TW no) |

  Verdict under the rule fixed before the run: fails (R1 fails at t4 and t8). The sharpened prediction was: R1
  and R3 pass, R4 likely fails. R3 and R4 came out as predicted; R1 did not. E5b's prediction that ES fails R5
  was wrong.
- R4 by eye (rows 2 and 3 of the 6000 grid, not in the repo). At t4, clip 1 shows one short stroke (its white
  digit is missing), clip 2 two dots and a short bar, and clips 3 and 4 two to four isolated dots. No clip shows
  a recognisable digit: count 1 (2 if clip 2's bar counts). Pixels above 40/255 at t4, real vs ES: 82 / 30,
  57 / 44, 158 / 25, 70 / 22.
- What it says. ES puts the right amount of energy into the latents at every scale (R1b, R5) and forecasts the
  distribution better than MSE (R3). But the VAE decodes its latents into a few bright dots. Here the missing
  brightness is not shrinkage, since the latent energy is right: it is energy that the decoder does not turn into
  strokes. ES's 4-sample average scores 1.28-1.29x MSE's error (but see the correction below: a perfect 4-member
  ensemble scores 1.25x), and stays below the shrunken copy (t1 / t4: 0.248 / 0.719 vs 0.332 / 0.857).

  Post hoc (not a reading): its ensemble is nearly calibrated. Ensemble-mean MSE over the members' variance is
  1.25 / 1.29 / 1.35 at t1 / t4 / t8, against 1.25 expected when the truth and the 4 members are exchangeable.
  So the score did what a proper scoring rule does, without the structure. This matches the toys: at 1024
  values, the whole-frame score cannot tell structure from noise of the right size. R5's band did not detect
  the missing structure, so R4 stays the structure reading.

  Trend: ES's decoded brightness at t4 rose 0.31 / 0.41 / 0.48 at steps 2000 / 4000 / 6000 (TW 0.03 / 0.05 /
  0.06). Memorisation: none (training / held-out t1 MSE 0.98 for both).
- Consequence (rule fixed before the run): no energy-score anchor is ported to Task 5; it is reported as tried.
  E5b (multi-scale CRPS, shared noise) and E5c (Haar CRPS, 4 samples per context) run on the same bench.
- CORRECTED ~07:40 UTC (after the user asked whether the MSE model beat ES). R2's threshold (1.15x TW's) was set
  below what a perfect 4-member ensemble scores: if the truth and the 4 members are exchangeable, the ensemble
  mean's MSE is (1 + 1/4) = 1.25x the conditional mean's, so R2 could not pass for a calibrated forecaster.
  Corrected for ensemble size (ensemble-mean MSE minus spread / 4, an unbiased estimate of an infinite ensemble's
  mean error), ES is 1.02 / 1.06 / 1.06 / 1.04 / 1.02 / 1.04 / 1.05 / 1.05x TW's error at t1 ... t8 (0.99-1.05x
  at step 2000, 1.02-1.06x at 4000): its mean is 2-6% behind MSE's. ES's spread is 0.96-1.03x TW's MSE at every
  horizon, and its single sample scores 1.54-1.59x its 4-sample average (1.6x expected for a calibrated
  forecaster). So, against MSE: single sample worse (expected for any sampler), mean nearly tied, distribution
  better (energy score 0.76-0.78x). The verdict does not change (R1 fails).
- TW at t4 (same grid): pixels above 40/255 0 / 0 / 0 / 6 (ES 30 / 44 / 25 / 22, real 82 / 57 / 158 / 70); mean
  brightness 0.03-0.30 of 255 (ES 0.68-1.34, real 1.43-4.63). TW's predictions are nearly black at t4 in all four clips
  (clip 4 keeps a faint smudge; 0 of 4 on R4); ES's dots lie near the digits' places, without their shapes.
- How far both are from what the data allow (bench/shift_ref.py, ~07:35 UTC). The bench's motion is
  deterministic (cocogoat.data.video.colored_moving_mnist: constant speed, elastic bounces, positions rounded to
  whole pixels), so a perfect predictor is unsure only of sub-pixel position (and of strokes hidden where the
  digits overlap). On the same 40 held-out clips
  (copy-last-frame reproduced exactly: 0.365 ... 1.594), the true future frames shifted by 1 px score a latent MSE
  of 0.062-0.069 and by 2 px 0.20-0.22, at every horizon. TW at 6000: 0.195 / 0.557 / 0.716 at t1 / t4 / t8, the
  size of a 2-px miss at t1 and far beyond it later. With no memorisation (training / held-out 0.98) and both
  arms still improving when the learning rate reached its floor (cosine 2e-4 -> 5e-5 over the 6000 steps; TW t4
  0.614 / 0.570 / 0.557 at 2000 / 4000 / 6000), the world model looks under-trained on this bench, whichever
  loss. ES and TW learned nearly the same mean; the loss decides only how the rest is shown (MSE: the average,
  which this VAE decodes as fading; energy score: calibrated noise, decoded as dots). Not yet tested by training
  longer or harder.
- GPU A/B prepared (~07:55 UTC, the user's request): notebooks/06_world_model_loss_ab.ipynb runs TW and ES with
  `--device cuda` at 6000 and 30000 steps; readings C1-C5 fixed in CHECKPOINT.md before any GPU run. Checks made
  here: with the default `--device cpu`, TW's exact options reproduce TW.json's rows at steps 0, 100 and 200 (every
  key but the wall time); a short CPU run under a torch function mode listed every tensor made without a device:
  33 call sites, all module construction (moved to the device after), the CPU-only ResNet-18 features or the PNG
  writer, none in the training or evaluation loop. FLOPs per training step (torch.utils.flop_counter, forward +
  backward, batch 16): TW 49.9 G, ES 99.9 G (2 rollouts). Not run on a GPU here.
- Stroke F1 added to the bench's evaluation (cocogoat.metrics.video.stroke_f1: decoded ink, brightest channel
  > 0.25, within 1 px of the decoded real frame's; unit-tested). References on the 40 held-out clips
  (bench/shift_ref.py): copy last frame 0.62 / 0.30 / 0.21 / 0.19 at t1-t4, 0.10 at t8; true frames shifted 1 px
  0.966-0.975, 2 px 0.79-0.83 at every horizon.
- Stroke F1 of E5's final CPU models (~08:07 UTC; post-hoc evaluation of TW.pt and ES.pt with the new bench, a
  fresh noise draw; information, not a reading): t1 / t4 / t8 TW 0.49 / 0.04 / 0.01 (ink ratio 0.34 / 0.02 /
  0.003), ES 0.50 / 0.21 / 0.09 (ink ratio 0.71 / 0.43 / 0.30); copying the last context frame 0.62 / 0.19 / 0.10.
  ES keeps five times TW's strokes in place at t4, but neither model places strokes better than repeating the
  last frame (ES ties it at t4 and t8, both are below it at t1): more evidence that the model is under-trained
  here, whichever loss.

## E5b: multi-scale CRPS and shared noise (readings fixed in CHECKPOINT.md 2027-01-01 ~01:55 UTC; R2 amended ~07:40 UTC, before any E5b result)

- MS (`--loss mscrps`: the CRPS of every latent value at four scales, the 8x8 latent grid average-pooled by 1, 2,
  4 and 8; 2 samples per context, per-token noise; same data, seed, schedule and evaluations as ES and TW; ended
  ~08:50 UTC, post-hoc evaluation 08:50). Readings at step 6000, TW the reference:
  - R1 passes: decoded brightness 1.18 / 0.96 / 0.72 of the real frames at t1 / t4 / t8 (rule >= 0.7 at all
    three; TW 0.41 / 0.06 / 0.03, ES 0.71 / 0.48 / 0.35). R1b passes: latent energy 1.01 / 1.05 / 1.00.
  - R2 (as amended) passes: the 4-sample mean corrected for ensemble size is 1.13x / 1.06x TW's at t1 / t4
    (uncorrected, the rule as first fixed: 1.40x / 1.33x).
  - R3 passes: energy score 0.77-0.81x TW's at every horizon (0.99-1.05x ES's).
  - R4 3 of 4 clips: my visual count on e5b/MS_rollout_06000.png (row 3 against row 2): clip 1 one curved
    stroke, clip 3 a stroke and a blob, clip 4 a bar where the real 4's stem is; clip 2 dots only. Only clip 1's
    stroke looks like a whole digit, and it is not where the real digit is.
  - Verdict by the fixed rule: fixes fading (MSE-only setting). R5 post hoc passes (scale energy at t4 1.05 /
    0.86 / 0.90 / 0.83 at pooling 1 / 2 / 4 / 8), D5 0.191 (ES 0.227, TW 0.673). No memorisation (training /
    held-out t1 1.07). Its spread is 0.97 / 1.01 / 0.96x its corrected mean's error at t1 / t4 / t8: nearly
    calibrated, as ES was.
- The loss factor's D5 reading is already decided: MS / ES = 0.84x, neither below 0.75x nor above 1.33x, and the
  rule needs both pairs (MS/ES and MSG/ESG) on the same side, so "no clear effect" whatever MSG and ESG show.
- Stroke F1 (post hoc; information, not one of E5b's readings, which were fixed before the metric existed):
  t1 / t4 / t8 0.52 / 0.21 / 0.12, ink ratio 1.10 / 1.00 / 0.73 (ES 0.50 / 0.21 / 0.09 with ink ratio 0.71 /
  0.43 / 0.30; copying the last context frame 0.62 / 0.19 / 0.10). At t4 MS draws 2.3 times ES's ink with the
  same stroke F1, and its samples land on the real strokes, on this measure, no better than the copied last
  frame. It shows what the model has not learned as plausible strokes (TW averages it into fading, ES into
  dots), but it has not learned the motion any better: the bench's motion is deterministic (whole-pixel
  positions), where frames 1 px or 2 px off score 0.97 or 0.80 (bench/shift_ref.py).
- MSG (`--loss mscrps --noise_share frame`: MS with one noise vector per frame, shared by all tokens; ended 09:23
  UTC, post hoc 09:23). Verdict by the fixed rule: restores energy with unstructured noise. R1 passes (1.02 /
  1.12 / 1.19: brighter than the real frames by t8); R1b passes (0.93 / 0.88 / 0.90); R2 (amended) fails at t1
  (corrected mean 1.21x TW's; t4 1.15x, at the limit); R3 passes (energy score 0.80-0.89x TW's, but 1.03-1.10x
  MS's at every horizon); R4 1 of 4 (my count: clip 1 a short stroke of two blobs; clip 2 one faint dot; clip 3
  nothing; clip 4 one large smear over both digits' area, 2 if it counts: same verdict); R5 fails (scale energy at
  t4 0.89 / 0.95 / 1.04 / 1.67 at pooling 1 / 2 / 4 / 8: too much energy in the frame-wide averages), D5 0.511.
  Its spread is 0.68 / 0.73 / 0.80x its corrected mean's error (under-dispersed; MS 0.96-1.01x). No
  memorisation (0.96). Stroke F1 (information) 0.43 / 0.16 / 0.10, ink ratio 0.87 / 0.79 / 0.76: below MS at
  every horizon. Noise factor on D5 so far: MSG / MS = 2.68x (the "worsens" side); ESG against ES decides it.
- ESG (`--loss energy --noise_share frame`: ES with one noise vector per frame, shared by all tokens; ended 11:09
  UTC, post hoc 11:12). Verdict by the fixed rule: restores energy with unstructured noise. R1 passes in the run's
  own evaluation at step 6000 (1.18 / 0.94 / 0.74) but not in the post-hoc evaluation of the same weights on the
  same clips with another noise draw (1.06 / 0.57 / 0.63; not a reading: with that draw's values the verdict would
  be "fails"). R1b passes (1.01 / 1.03 / 1.06; post hoc 1.00 / 1.06 / 1.07). R2 (amended) passes (corrected mean
  1.09x / 1.04x TW's at t1 / t4). R3 passes (energy score 0.78-0.80x TW's, 1.00-1.04x ES's). R4 1 of 4 (my count
  on e5b/ESG_rollout_06000.png, row 3 against row 2: clip 4 one short diagonal stroke near the real 4; clip 1 four
  or five scattered faint dots, 2 if they count: same verdict; clips 2 and 3 show nothing from t3 on; clip 4 ends
  at t8 in stacked horizontal bars). R5 fails by the widest margin of any arm: scale energy at t4 1.06 / 1.56 /
  2.91 / 17.3 at pooling 1 / 2 / 4 / 8, D5 2.853. Spread 1.06 / 0.96 / 0.97x its corrected mean's error; no
  memorisation (training / held-out t1 0.99). Stroke F1 (information, post hoc) 0.46 / 0.19 / 0.13, ink ratio
  0.97 / 0.50 / 0.56.
- E5b factor effects by the fixed rule (D5, post hoc; `$S/e5/readings.py e5b ES=1 MS=3 MSG=1 ESG=1`, the same
  with ESG=2): the loss (multi-scale CRPS against the energy score): MS / ES 0.84x, MSG / ESG 0.18x -> no clear
  effect (the rule needs both pairs below 0.75x). The noise (one vector per frame against per token): ESG / ES
  12.5x, MSG / MS 2.68x -> worsens structure (predicted: uncertain). My reading, not tested: a shared noise
  vector gives the model a cheap way to make its samples differ, a shift of the whole frame's latents; the energy
  score sees only distances between whole latents and cannot tell at which scale the spread sits, so nothing
  stops it (17x the real frame-wide energy); the multi-scale CRPS also scores the pooled averages and holds it to
  1.67x. Task 5's world model draws its noise per token (`cocogoat/models/world.py`, `forward`: one normal draw
  per batch item, frame, token and noise channel), the setting that worked here: nothing to change.
- How stable the brightness reading is (information): the run's own evaluation at step 6000 and the post-hoc
  evaluation (same weights and clips, another noise draw) agree within 0.002 for TW and 0.06 for ES, within 0.17
  for MS (post hoc higher: 1.21 / 1.13 / 0.84), and differ by up to 0.33 for MSG (1.02 / 1.12 / 1.19 against
  0.98 / 0.88 / 0.87) and 0.36 for ESG (t4 0.94 against 0.57): with shared noise the brightness rides on
  frame-wide offsets that change from draw to draw. The latent energy ratio (R1b) agrees within 0.035 for every
  arm.

## E5c: Haar CRPS and 4 samples per context (2027-01-01; readings fixed ~03:18 UTC, before any E5c run)
Readings in CHECKPOINT.md ("E5c"): R1-R4 and R1b as E5 (TW at 6000 the reference), R5 and D5 post hoc as E5b;
Haar (HA against MS): improves structure if D5(HA) < 0.75x D5(MS) and HA's R4 count is not lower, worsens if >
1.33x, otherwise no clear effect; samples (MS4 against MS, equal compute): the same rule.
- HA (`--loss haar`: the CRPS of every latent value after 1/2/4/8 average pooling plus, at each scale above 1, of
  the three differences between a cell's half-size sub-cells: left minus right, top minus bottom, diagonal minus
  anti-diagonal; 2 samples per context, per-token noise, 6000 steps; ended 12:58 UTC with its post-hoc
  evaluation). R1 passes (1.10 / 0.99 / 0.88; post hoc 1.19 / 1.11 / 1.06); R1b passes (0.98 / 0.98 / 0.94); R2
  (amended) passes (1.09x / 1.07x TW's); R3 passes (energy score 0.77-0.80x TW's, 0.98-1.00x MS's); R5 passes with
  the flattest scale profile of any arm (scale energy at t4 1.03 / 0.88 / 0.93 / 0.98 at pooling 1 / 2 / 4 / 8),
  D5 0.122 (MS 0.191, ES 0.227).
  R4, my count on e5c/HA_rollout_06000.png (row 3 against row 2; enlarged in the t4 comparison figure): clip 1 a
  curved stroke, a whole hook like MS's (beside the real digit, not on it); clip 3 two short strokes and a blob
  where the real lower digit is; clip 4 a short horizontal bar near the foot of the real 4 with two dots; clip 2
  a dot and a short bar. I count clips 1, 3 and 4 -> 3 of 4, counting clip 4's bar as I counted MS's bar and
  leaving out clip 2's dot and bar as I left out ES's. The call on clip 4 decides the outcome: with 3, the verdict
  is "fixes fading (MSE-only setting)" and Haar against MS "improves structure" (D5 0.64x, R4 not lower); with 2,
  "restores energy with unstructured noise" and "no clear effect (D5 better, but an R4 count is lower)". 4 if
  clip 2 counts too: same as 3.
  Information (not readings): stroke F1 t1 / t4 / t8 0.52 / 0.28 / 0.11 in the run's evaluation, 0.52 / 0.23 /
  0.14 post hoc (MS 0.52 / 0.21 / 0.12 post hoc; copying the last frame 0.62 / 0.19 / 0.10): as for MS, the
  samples land on the real strokes at t4 about as often as the copied last frame; the in-run and post-hoc values
  at t4 differ by 0.05, so HA's 0.02 over MS is within draw noise. Ink ratio 1.01 / 0.88 / 0.77 (post hoc 1.08 /
  0.99 / 0.94). Spread 0.97 / 0.94 / 0.88x its corrected mean's error; no memorisation (training / held-out t1
  1.05).
  Task 5: wm_score = "haar" was untested in the stage; test_task5_score_anchor_each_kind_calls_its_scoring_rule
  (added now) checks score_anchor for "energy", "mscrps" and "haar", including Task 5's 32 x 32 grid (pooling 1 to
  32); three deliberate mistakes in score_anchor each made it fail.
- MS4 (`--loss mscrps --samples 4`: 4 rollouts per context, 3000 steps at twice the pace, the whole schedule
  with about MS's compute: 3.8 h against MS's 4.0 h; ended 13:19 UTC with its post-hoc evaluation). R1 passes
  (1.19 / 1.18 / 0.90; post hoc 1.26 / 1.26 / 0.95); R1b passes (0.985 / 1.065 / 1.035); R3 passes against TW
  (0.79-0.86x) but its energy score is 1.03-1.07x MS's at every horizon; R2 (amended) fails (corrected mean 1.22x /
  1.15x TW's at t1 / t4: with half the steps it learned the mean less well); R5 passes (scale energy at t4 1.10 /
  0.83 / 0.89 / 1.04), D5 0.181. R4, my count on e5c/MS4_rollout_03000.png: clip 3 only (a horizontal bar over a
  short vertical line, where the real lower digit is); clips 1, 2 and 4 show dots and round blobs -> 1 of 4.
  Verdict "restores energy with unstructured noise". Samples (MS4 vs MS): D5 0.95x -> no clear effect by the
  fixed rule; every other measure is worse (R4 1 against 3, energy score, R2). Stroke F1 t1 / t4 / t8 0.51 / 0.23
  / 0.09 in the run's evaluation, 0.47 / 0.17 / 0.09 post hoc. `wm_samples` stays 2.
- E5c conclusion, Haar CRPS against multi-scale CRPS. By the fixed rule, on my R4 count, HA improves structure
  (D5 0.64x MS's). That ratio rests on one evaluation draw: D5 moves by up to 0.09 between two draws of the same
  model (HA 0.211 in the run's last evaluation, 0.122 post hoc; MS 0.176 and 0.191). Information (not a reading):
  over the last 26 evaluations of each run (steps 3500-6000, every 100 steps, the same 40 held-out clips), HA's D5
  averages 0.171 (sd 0.040) and MS's 0.185 (sd 0.039), 0.92x, HA lower in 20 of the 26 pairs; HA's brightness at
  t8 averages 1.04 of the real frames' against MS's 0.84, HA brighter in 23 of 26. Successive evaluations of one
  run are not independent, so these counts overstate the evidence. Reading: HA is at least as good as MS on
  every measure and slightly better on two, by a margin well inside the fixed rule's 0.75x for structure, and its
  R4 count rests on one borderline clip. Consequence, as fixed (MS stays recommended unless HA or MS4 beats it by
  its fixed rule; HA does, on my count): the suggested value for Task 5 becomes `wm_score = "haar"`, with
  "mscrps" an equally supported alternative. My prediction (HA vs MS: no clear effect) was wrong by the fixed
  rule; the 26-evaluation average (0.92x) is in line with it. The stage test now also runs one step with "haar".

## E6: can the world model learn the bench's motion at all? (2027-01-01; readings fixed ~09:38 UTC, commit 6b1f156)
Readings in CHECKPOINT.md ("E6 READINGS"), fixed before any E6 run; MSE loss and TW's bench options unless
stated. The new --lr_mult option left the default path unchanged: with it at 1, TW's options stopped at step 200
reproduced TW.json's rows at steps 0 / 100 / 200 exactly (every key but the time), and a 1-step smoke with 5
printed the multiplied schedule (checked 11:20 UTC).
- O16 (`--train_clips 16 --train_eval 16 --steps 3000 --pace 3.333e-4`: 16 training clips, the lr and beta2
  schedules over 3000 steps; ended 12:25 UTC). Reading: single-sample latent MSE on its 16 training clips at step
  3000: t1 0.176, t4 0.318 -> partial (fits if <= 0.10 at both; does not fit if t4 >= 0.36). Consequence as fixed:
  both (data, steps or generalisation, and an optimisation or architecture limit).
  - What "partial" means here: after 3000 steps of batch 16 (each training window seen ~90 times: 16 clips of 24
    frames give 17 eight-frame windows each, mirrored or not, 544 in all), the model fits its own 16 clips no better than true frames shifted by
    1-2 px would score (held-out references: 1 px 0.062-0.069, 2 px 0.20-0.22), and at t4 worse than a 2 px
    shift. Its predictions fade even on those clips: decoded brightness 0.53 / 0.28 / 0.23 of the real frames at
    t1 / t4 / t8 on the training clips (0.08 / 0.06 / 0.07 on the held-out clips).
  - Still improving at the end: training-clip MSE at t4 0.388 at step 2000, 0.318 at 3000, with the lr already
    near its floor (cosine 2e-4 -> 5e-5).
  - Held-out MSE rose throughout (t1 0.325 at step 100 -> 0.372; t4 0.884 -> 1.202; t8 1.008 -> 2.210, worse than
    copying the last frame from step ~1500 on at t8: copy 1.594): with 16 clips it memorises instead of
    generalising, as expected; not a reading.
  - Training-clip copy baseline (16 clips): 0.446 / 1.298 at t1 / t4; the model reaches 0.39x / 0.24x of it.
- O16L5 (O16's options with `--lr_mult 5`: lr 1e-3 -> 2.5e-4 over the 3000 steps, the same clips, seed and random
  draws; readings fixed ~12:29 UTC before it started, CHECKPOINT.md "E6 FOLLOW-UP O16L5"; ended 14:06 UTC, 66
  min). Readings: training-clip single-sample MSE at step 3000 t1 0.025, t4 0.030 (t8 0.059): (a) fits (<= 0.10
  at both); (b) 0.14x / 0.094x O16's -> lr-limited on 16 clips (<= 0.8x at both; no logged value non-finite,
  none >= 1.1x O16's). Consequence as fixed: this model can learn the motion of 16 clips, and the default lr is
  too low for it here (LR5 says whether that carries to the full data). My prediction (lr-limited, still
  partial) was wrong on "partial".
  - Closer than a 1 px shift: 0.025 / 0.030 against true frames shifted by 1 px, 0.062-0.069 (held-out clips).
    On its training clips it keeps the real frames' brightness (0.96 / 0.99 / 1.01 at t1 / t4 / t8; O16 0.53 /
    0.28 / 0.23): where the model has learned the motion, the MSE loss does not fade it.
  - Trajectory, training clips t1 / t4: 0.187 / 0.382 at step 500 (O16 0.275 / 0.597), 0.109 / 0.193 at 1000,
    0.069 / 0.098 at 1500, 0.043 / 0.057 at 2000, 0.031 / 0.038 at 2500: at step 1000 it already beats O16's
    final values.
  - Held-out (not a reading): 0.555 / 1.922 / 2.823 at t1 / t4 / t8 at step 3000, worse than copying the last
    frame (0.365 / 1.253 / 1.594) at every horizon from step 1000 on (at step 500 only at t8); brightness 0.20 /
    0.07 / 0.07. It memorises 16 clips faster than O16 did, as expected.
- LR5 (TW's options with `--lr_mult 5`: lr 1e-3 -> 2.5e-4 over 6000 steps at TW's pace, all 360 training clips;
  readings fixed ~09:38 UTC before any E6 run; ended 14:47 UTC, 2.3 h). Reading: held-out single-sample latent
  MSE at step 6000 against TW's at 6000 (0.195 / 0.557): t1 0.142 (0.73x), t4 0.458 (0.822x) -> no clear effect
  (lr-limited needed <= 0.8x at both: t4 misses by 0.012; too high needed a non-finite value or >= 1.1x at t1 or
  t4: neither). At t8 0.798, 1.11x TW's 0.716.
  - Reported beside, as fixed: training / held-out MSE at t4 0.39 (TW 0.80): it fits its training clips (t1 / t4
    0.093 / 0.178) far better than it predicts new ones. Brightness 0.67 / 0.46 / 0.38 of the real frames at t1
    / t4 / t8 (TW 0.41 / 0.06 / 0.03). Stroke F1 0.76 / 0.38 / 0.19 (copying the last frame 0.62 / 0.19 / 0.10;
    HA 0.52 / 0.28 / 0.11 in its run's evaluation), drawing 0.65 / 0.42 / 0.34 of the real frames' ink.
  - Held-out t4 was lowest at step 3100 (0.429, 0.77x TW's final) and rose while the training fit improved
    (0.445 at 4500, 0.458 at 6000); t1 stayed flat from ~3000 (lowest 0.1395 at 5400). Averaged over steps
    3500-6000: 0.144 / 0.452 against TW's 0.200 / 0.570 over the same steps (0.72x / 0.79x).
  - Energy score 0.88-0.92x TW's at t1-t4, 0.96-1.06x at t5-t8; latent energy 0.88 / 0.78 / 0.72 (TW 0.77 /
    0.51 / 0.37).
  - The t4 frames (e6/LR5_rollout_06000.png against e5/TW_rollout_06000.png, rows 2-3 of each clip, column 8),
    looked at, not a reading: TW's are nearly black (a faint mark in clip 4); LR5's show faded parts of the real
    digits near their true places in each of the 4 clips (clip 3's lower digit in place; clip 1's green stroke a
    little to the right of the real one).
  - What it means (not a reading): at 5x the lr the model learns more of the motion (t1 error, strokes in place
    at t4, less fading), but on 360 clips it soon fits them better than it generalises, and at t8 it is worse
    than TW. At this lr the bench's full-data limit is generalisation from 360 clips. Consequence as fixed (E6
    HA5's readings): LR5 not lr-limited -> no world-model lr option for Task 5; HA5 reported as information.
- HA5 (HA's options with `--lr_mult 5`; readings fixed ~14:09 UTC before it started; ended 18:39 UTC, post hoc
  18:40; information only, as fixed, since LR5 was not lr-limited). Readings at step 6000 against HA's:
  - H1 (learning): 4-sample mean's latent MSE corrected for ensemble size, t1 0.165 / t4 0.479 against HA's 0.211
    / 0.595 (0.78x / 0.81x) -> no clear effect (helps needed <= 0.8x at both: t4 misses by 0.003; all finite).
  - H2 (strokes in place): stroke F1 at t4 0.342 in the run's evaluation (HA 0.276, +0.066) and 0.369 post hoc
    (HA 0.226, +0.143) -> better placed (both >= +0.05).
  - Beside, as fixed: brightness 0.86 / 0.86 / 1.02 of the real frames at t1 / t4 / t8 in the run (post hoc 0.93
    / 1.09 / 1.01; HA 1.10 / 0.99 / 0.88); latent energy 0.95 / 0.97 / 0.93; energy score 0.88-0.98x HA's and
    0.70-0.75x TW's at t1-t8; D5 0.027 post hoc (HA 0.122), mean over the last 26 evaluations 0.061 (sd 0.034;
    HA 0.171, sd 0.040); single-sample MSE 0.293 / 0.833 / 1.133 (LR5 0.142 / 0.458 / 0.798, HA 0.407 / 1.109 /
    1.382: a sample of a calibrated model carries its spread); training / held-out MSE at t4 0.84 (LR5 0.39, HA
    0.98); stroke F1 0.58 / 0.34 / 0.18 (LR5 0.76 / 0.38 / 0.19, HA 0.52 / 0.28 / 0.11, copying the last frame
    0.62 / 0.19 / 0.10).
  - R4, the t4 frames looked at (e6/HA5_rollout_06000.png against e5c/HA_rollout_06000.png, rows 2-3 of each clip,
    column 8), not a reading: HA5 draws fragments of the real digits in or near their true places in 3 of the 4
    clips (clip 3's yellow digit, its left half in place; a short stroke at the top of clip 1's real stroke; a blob
    at the foot of clip 4's digit) and only dots in clip 2 (whose real frame is faint); no whole digit. HA draws
    fuller strokes, clip 1's displaced below and right of the real one, blobs near the digits in clips 3 and 4.
  - What it means (not a reading): the higher lr helps the Haar model place strokes (H2) and match the real
    frames' energy at every scale (D5 a quarter to a third of HA's) without fading, and its mean error falls about 20% (just
    short of H1's bar at t4). Unlike the MSE model at the same lr (LR5), it does not memorise its training clips
    (training / held-out 0.84 against 0.39). It still places strokes only about as well as LR5 and far from the
    1-2 px references (stroke F1 0.97 / 0.80 for true frames shifted 1 / 2 px).
- D4 (LR5's options with 4x the training clips, `--train_clips 1440 --emb_ref_train 360`, so the first 360 training
  clips, the 40 held-out clips and the conditioning vectors are LR5's bit for bit; readings fixed ~16:52 UTC before
  it started, CHECKPOINT.md "E6 D4"; ended 19:51 UTC, 2.6 h, post hoc 19:53). Reading: held-out single-sample latent
  MSE at step 6000 against LR5's (0.142 / 0.458): t1 0.114 (0.81x), t4 0.313 (0.68x), all logged values finite ->
  more clips help (<= 0.90x at both). At t8 0.529 (0.66x LR5's, 0.74x TW's 0.716).
  - Reported beside, as fixed: training / held-out MSE at t4 0.94 (LR5 0.39, TW 0.80): it no longer fits its
    training clips better than new ones. Held-out t4 was lowest at step 5600 (0.304; LR5 0.429 at 3100) and still
    falling; averaged over steps 3500-6000 0.120 / 0.327 (LR5 0.144 / 0.452). Brightness 0.63 / 0.27 / 0.16 of the
    real frames at t1 / t4 / t8 (LR5 0.67 / 0.46 / 0.38, TW 0.41 / 0.06 / 0.03); stroke F1 0.79 / 0.32 / 0.16 (LR5
    0.76 / 0.38 / 0.19, copying the last frame 0.62 / 0.19 / 0.10), drawing 0.61 / 0.22 / 0.10 of the real frames'
    ink (LR5 0.65 / 0.42 / 0.34); latent energy 0.87 / 0.72 / 0.63 (LR5 0.88 / 0.78 / 0.72); energy score 0.89 /
    0.82 / 0.82x LR5's at t1 / t4 / t8 (0.78 / 0.76 / 0.87x TW's). Post hoc (a second draw): t1 / t4 / t8 0.1145 /
    0.3107 / 0.526 (LR5 0.1419 / 0.4587 / 0.796).
  - The t4 frames (e6/D4_rollout_06000.png against e6/LR5_rollout_06000.png), looked at, not a reading: both faint;
    LR5 keeps a green stroke in clip 1 to t8, D4 does not; D4 keeps clip 3's yellow digit longer, as a blob in its
    place.
  - What it means (not a reading): at 5x the lr the bench's limit was its 360 clips: with 4x as many the model stops
    memorising and its held-out error falls by a third at t4 and t8. Its decoded frames are dimmer than LR5's beyond
    t1: a better mean prediction of futures it still cannot tell apart, which MSE averages (E5's loss question is
    separate). D4 does not separate the rate from the data: the default rate was not run on 1440 clips (D1,
    below). Consequence as fixed: an opt-in world-model lr multiplier in Task 5 (`wm_lr_mult`, default 1.0 = the
    current schedule; tested), suggested for a Colab A/B, untested with the critics.
- D1 (D4's options without `--lr_mult 5`: the default rate, cosine 2e-4 -> 5e-5, on the same 1440 training clips,
  held-out clips and conditioning vectors; readings fixed ~20:25 UTC before it started, CHECKPOINT.md "E6 D1";
  resumed once from its step-1000 checkpoint after the container restart at ~20:46 UTC, exactly, as this bench
  resumes; ended 23:02 UTC, post hoc 23:04). Reading L1, D4 against D1 at step 6000: held-out single-sample latent
  MSE t1 0.114 against 0.181 (0.63x), t4 0.313 against 0.499 (0.63x), all logged values finite -> the 5x rate
  helps (<= 0.90x at both). Predicted: helps at both (right). At t8 0.529 against 0.688 (0.77x).
  - Reported beside, as fixed: D1 against TW (the default rate on 360 clips): t1 / t4 / t8 0.181 / 0.499 / 0.688
    against 0.195 / 0.557 / 0.716 (0.93 / 0.90 / 0.96x). At the default rate 4x the clips lowered the held-out
    error by 4-10%; at 5x the rate by 19-34% (D4 against LR5). Training / held-out MSE at t4 0.92 (TW 0.80, D4
    0.94), with a training MSE at t4 of 0.457 against D4's 0.293: at the default rate the model fits even its
    training clips worse. Brightness 0.45 / 0.06 / 0.03 of the real frames at t1 / t4 / t8 (D4 0.63 / 0.27 / 0.16,
    TW 0.41 / 0.06 / 0.03); stroke F1 0.54 / 0.02 / 0.00 (D4 0.79 / 0.32 / 0.16; copying the last frame 0.62 /
    0.19 / 0.10); drawing 0.38 / 0.01 / 0.00 of the real frames' ink (D4 0.61 / 0.22 / 0.10); latent energy 0.78 /
    0.51 / 0.35 (D4 0.87 / 0.72 / 0.63); D4's energy score 0.81 / 0.80 / 0.88x D1's. Held-out t4 was lowest at the
    last step (0.499; 0.547 at step 3500, 0.519 at 5000: still falling slowly); averaged over steps 3500-6000
    0.188 / 0.525 (D4 0.120 / 0.327). Post hoc (a second draw): t1 / t4 / t8 0.1791 / 0.4967 / 0.6865 (D4 0.1145 /
    0.3107 / 0.526: 0.64 / 0.63 / 0.77x).
  - The rollouts (e6/D1_rollout_06000.png against e6/D4_rollout_06000.png), looked at, not a reading: D1's
    predicted frames are blank from about the fifth frame in clips 1, 2 and 4, where D4's keep faint strokes
    longer; clip 3's yellow blob is gone by about frame 8 in D1 and stays to the last frame in D4.
  - What it means (not a reading): with 1440 clips the default rate stays close to its 360-clip result and far
    from the 5x rate, so at the default rate the bench is limited by optimisation (it under-fits), not by its data;
    the memorisation that the extra clips cured appeared only at 5x (LR5). Consequence as fixed: the Colab A/B of
    `wm_lr_mult` 5.0 against 1.0 stays suggested. Untested: the rate with Task 5's critics, at Task 5's frame
    count (about twice D4's), and at longer schedules (notebook 06 runs 5x longer), where the default rate might
    catch up.
