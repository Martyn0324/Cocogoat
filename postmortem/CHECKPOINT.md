# Checkpoint: post-mortem and fixes (paused 2026-12-25, ~22:00 UTC)

Cold-start notes for resuming. Branch `claude/cocogoat-revival-glfnmz`. Read `postmortem_draft.md` (findings so far)
and `evidence.md` (raw numbers) next. `bench/` holds the CPU test benches (not part of the package).

## Request being worked on
Post-mortem of the 5 Colab tasks: find the root causes of weak results with small CPU tests, fix them with unit
tests, then hand back improved configs for Colab. Go easiest task first; Task 3 (latent GAN) is the priority.
Rules: no pre-trained generative models, no human evaluation, no distillation, no training on the user's machine.

## Done this session (pushed)
- `ca72dff`: critic head (fc / out / projection) runs in fp32 under autocast. RpGAN leaves the logit level
  free; bf16 rounding swamped the differences once it drifted (test: error 1.83 -> 0.035). `d_step` also logs
  `<critic>/pair_std` and `<critic>/logit_mean`, so the next Colab logs show critic noise and drift.
- `0d0b7af`: Task 3 holds `gamma_img = 2.0` and `gamma_lat = 1.0` (they used to decay to 10%). Evidence: the Colab
  image critic diverged once gamma_img fell below ~0.4. CORRECTION to that commit message: bench FD does not
  separate the arms (low gamma was worse at 4000-4500 steps, better at 5000). The bench signals that hold are
  pair_std x2, overfit gap x2 and a larger logit level with low gamma.
- Test suite: 49 passed (`pytest -q tests/`, ~275 s on 4 CPU cores).

## Bench results (32 px GAN stress arms, branched from c100 step 3500; see evidence.md)
| arm | setting | FD 4500 | FD 5000 | pair_std 5000 | overfit gap 5000 |
|---|---|---|---|---|---|
| S0 | control: gamma 2, aug p 0.2 -> 0.6 | 358.8 | 354.4 | 0.28 | 0.14 |
| S1 | gamma 0.2 | 382.9 | 344.7 | 0.71 | 0.31 |
| S2 | aug p 0.8 | 379.2 | 361.7 (327.1 at 6000) | 0.20 | 0.10 |
| S3 | gamma 0.2 + p 0.8 | 389.3 | 343.5 | 0.55 | 0.25 |
High augmentation alone is healthy at this scale. No arm collapsed. The bench cannot reproduce the Task 1 Colab
collapse, which came at ~9k steps, batch 256, 46k images.

VAE adversarial-weight A/B (64 px, f4 VAE, forked at step 1000):
- adv 0.1 at 2500: PSNR 19.83, LPIPS 0.192, FD 521. adv_w settles ~0.013 and the VAE critic wins easily
  (d_loss 0.04), so the adversarial term does little.
- adv 0.5 at 2000: PSNR 19.00, LPIPS 0.214, FD 534, against 19.66 / 0.199 / 564 for adv 0.1 at the same step.
- Not finished; read `bench/runs_vae_f4*.txt` if the container survived.

## Findings per task (detail in postmortem_draft.md)
- Task 1: collapse at ~9k steps with gamma held at 2. Rejected causes: gamma decay, lazy R1, bf16 penalty,
  the shift-conv path. Still open: conditioning with few images per class (Shahbazi et al., ICLR 2022,
  arXiv 2201.06578: phase the condition in) and same-class mbstd groups. The new pair_std / logit_mean logs
  will tell whether the fp32 head changes anything.
- Task 2: the world model never beat copy-last-frame on held-out clips. Held-out t+1 error was best at the
  first eval (0.0281 at 2.1k steps; copy is 0.0197) and rose to 0.0388. Train error fell 0.019 -> 0.0018.
  The split is temporal (last 10% of the video = unseen shots), with 19M parameters on 5,130 frames.
  `wm_best.pt` is chosen on the test clips; reported metrics use the final model, so nothing leaked.
- Task 3: the image critic diverged after gamma decay (fixed above). The VAE is also a floor: rFID 33 (n = 2000),
  generator FID 64.8 vs reals and 27.2 vs decoded reals. A sharper decoder is the next lever.
- Task 4: the SR stage is weak (+0.7 dB over bicubic; 1.09M params). `bench/sr_bench.py` is written but not run.
- Task 5: OOM fixed earlier (gradient checkpointing). Its VAE has row seams (seam_h 1.34). Its gammas still decay
  (lat 1 -> 0.1, img 30 -> 3); Task 4 decays too. Check their critic logs before changing them.

## Next steps, in order
1. Task 2: CPU proxy on Moving MNIST (MNIST downloads fine via torchvision). Use few training sequences and
   pixel-unshuffled 32 px frames as 16x8x8 "latents". Arms: baseline / smaller model / dropout / latent flip
   augmentation; measure held-out t+1 MSE against copy. Then: add a `dropout` option to `WorldModelConfig` (STBlock
   attention + MLP) with a test; pick the checkpoint on a validation block cut from the END of the training frames
   (not the test clips); apply what the proxy supports.
2. Task 3: resume the latent-GAN A/B (`bench/runs/L_def`, `L_hold`, both at step 0 with resume.pt) on the
   f4 VAE. Then VAE arms for a sharper decoder: adv weight, longer budget, decoder width.
3. Task 1: branch from c100@3500: transitional conditioning (condition phased in) vs control.
4. Task 4: run `sr_bench.py` (capacity test). Task 5: track VAE seams over checkpoints; consider a symmetric
   shortcut in `ResidualUp`.
5. Fold `postmortem_draft.md` into a final report; update notebooks and README; commit and push.

## Bench operation notes
- Python venv: `/root/cocovenv/bin/python` (CPU torch). 4 cores. Run benches from `postmortem/bench/` or copy them
  to the scratchpad. Data: `anime64.npy` (21,551 images, 64 px) was built from the Task 1 dataset in an earlier
  session; it is not in the repo and must be rebuilt.
- Memory: bash processes share a 13.35 GiB cgroup limit; the OOM killer fired 3 times. Keep at most ~4 bench
  processes (GAN 1.4 GB, VAE 2.1 GB, latent GAN 2.7-3.6 GB each).
- Linux sometimes stacks processes on one core: check with `top`, spread them with `taskset -cp <core> <pid>`.
- Logs: `python show.py "runs/S*/log.jsonl"` (GAN), `python lshow.py "runs/L_*/log.jsonl"` (latent GAN).
