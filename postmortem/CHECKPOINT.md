# Checkpoint: post-mortem and fixes (updated 2026-12-31 ~04:50 UTC)

Cold-start notes. Branch `claude/cocogoat-revival-glfnmz` (commit and push only there; no PR unless asked).
Read `postmortem_draft.md` (findings) and `evidence.md` (raw numbers) next. `bench/` = CPU test benches.

## Request being worked on
Post-mortem of the 5 Colab tasks: find root causes of weak results with small CPU tests, fix them with unit
tests, hand back improved Colab configs. Easiest task first; Task 3 (latent GAN) is the priority.
Rules: pre-trained classifiers/embeddings OK (VGG, Inception, CLIP, ResNet features); no pre-trained generative
models, no distillation, no human evaluation, no checkpoint choice on test data. No training on the user's
machine; small CPU tests here. Check library versions before using an API. Never commit Drive IDs, personal paths
or dataset contents.

## Done (earlier sessions, pushed): ca72dff (fp32 critic head, pair_std/logit_mean logs), 0d0b7af (Task 3 gamma
held: img 2.0, lat 1.0), 7d24e3c (notes/benches).

## Done this session (see git log after the next commit)
- Task 2 root cause found: training on 16-frame clips supervises outputs 0..14 only (loss on pred[:, :-1]), so
  pos_t rows 15.. never get a gradient. Colab used max_frames = eval_context + 1 = 65 and gave 42 context frames,
  so EVERY evaluation prediction came from an untrained position (41..64).
  Fix: `world_model_loss` (task2_world.py) feeds clip[:, :-1]; `cfg.wm.max_frames = clip_len - 1`; rollouts slide
  that window (EMA memory keeps older frames). Task 5 same bug in long generation: max_frames = ctx + roll - 1.
  Tests: test_world_model_is_only_given_temporal_positions_that_training_supervises,
  test_task2_sizes_the_world_model_window_to_the_training_clips.
- Task 2 checkpoint selection on a validation block cut from the end of the training frames (shot-aligned), not
  on test clips: `validation_block`, `video_banks` (data/video.py), `validation_clips`, `validation_score`;
  wm_best.pt by val score; wm_best_val_metrics.json / report_best_val.md. Same in Task 2.1. Tests added.
- `WorldModelConfig.dropout` (residual dropout in STBlock), off by default; test added.
- `VAEConfig.decoder_channels / decoder_blocks` (asymmetric VAE: wider decoder, same latent); test added.
  vae_bench.py `--dec_channels/--dec_blocks`; vae_export.py passes them.
- gan_bench.py: transitional conditioning now matches Shahbazi et al. Eq. 3 (two critic branches,
  L = L_uc + lambda L_c; `--transition_mode paper` default; old summed-logit form = `sum`).
- Colab Task 3 VAE log analysed (evidence.md): adversarial phase halves throughput; adversarial gradient is
  0.1 x reconstruction gradient at the last layer by construction (LDM uses 0.5); VAE critic wins (d_loss 0.02).
- Task 1 data: 45,935 images, 100 CLIP k-means classes (~460/class). Task 3 used the same labels and did NOT
  collapse: evidence against "collapse by conditioning" as Task 1's cause (paper regime: ~100 images/class).

## Running / results so far (scratchpad, lost if the container dies)
Scratchpad root: /tmp/claude-0/s/896917236125/scratchpad (data/anime64_dedup.npy = 17,029 public CC0 anime
faces, huggan/anime-faces with 4,522 exact duplicates removed; NOT the user's Task 1 data; data/mnist).
- Task 2 proxy (bench/wm_bench.py, Moving MNIST 32 px -> 16x8x8, dim192 depth4 patch2 2.45M, 3000 steps):
  wm/P32, P256, P2048 (n_train sequences of 20 frames), P32drop (dropout 0.1). Table: `python bench/wmshow.py
  "<scratch>/wm/P*/log.jsonl"`. At step 750: test tf15 (trained position) 0.58-0.66, tf16 (first untrained
  position) +0.03-0.05, copy 1.02-1.07; P32 train 0.30 vs test 0.66 (memorisation), P2048 0.55 vs 0.58.
  When finished: `python bench/wm_posthoc.py <scratch>/wm/P32 ...` (window 15 vs absolute positions vs copy,
  41-step rollouts in both protocols; writes posthoc.json per run).
- Task 3: t3/V0 = f4 VAE (32,64,128; 0.68M) 3000 steps, adv from step 1050. Next: export
  (`python bench/vae_export.py <scratch>/t3/V0 --out <scratch>/t3/V0_vae.pt --data <anime64_dedup>`; or use
  V0/vae.pt written at the end), then latent-GAN A/B: lgan_bench.py --vae ... L_def (gamma_img 2->0.2,
  gamma_lat 1->0.1 = old) vs L_hold (2.0 2.0 / 1.0 1.0 = new), --data anime64_dedup, 4000 steps.

## Next steps
1. Task 2: post-hoc eval; write the finding + Colab config (fix is automatic; maybe dropout / smaller WM).
2. Task 3: L_def vs L_hold; VAE arms (adv 0.5 fork from V0 step-1000 resume.pt; wide decoder --dec_channels).
3. Task 1: gan_bench --classes 100 (2000 imgs) control vs --transition 0.1 0.3 (paper mode) vs unconditional.
4. Task 4: sr_bench.py (pass --data) default vs wider SR net. Task 5: seam_ratio on bench VAEs.
5. Final report (fold draft), notebooks (settings cells use --override JSON), README; pytest; commit, push.

## Bench operation notes
- venv: /root/cocovenv/bin/python (torch 2.16.0+cpu). 4 cores, 13.35 GiB cgroup limit; ~1.5 GB per wm/GAN
  bench, ~2 GB VAE, ~3 GB latent GAN. Pin with `taskset -c`. Bench default --data paths are stale: pass --data.
- Never sleep > ~110 s in a foreground Bash call (120 s tool timeout).
