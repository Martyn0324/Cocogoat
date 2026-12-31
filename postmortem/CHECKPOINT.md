# Checkpoint: post-mortem and fixes (updated 2026-12-31 ~06:40 UTC)

Cold-start notes. Branch `claude/cocogoat-revival-glfnmz` (commit and push only there; no PR unless asked).
Read `postmortem_draft.md` (findings, being folded into `postmortem.md`) and `evidence.md` (raw numbers) next.
`bench/` = CPU test benches.

## Request being worked on (user asleep; full autonomy granted 2026-12-31 ~06:35 UTC)
GOAL: make each of the five tasks work (Task 5 unifies all). Milestones, in order:
1. Final post-mortem report `postmortem/postmortem.md`: for every task the most likely root cause of each
   failure, the fix, and the expected result with the fix. Update notebooks (+ their .md guides) and README.
   Commit and push (checkpoint).
2. Then verify proposed changes with small CPU tests (no GPU here; fewest iterations), debug failures to root
   cause, commit/push what is proven.
3. Then review Task 5's world model: strengths/weaknesses, bottlenecks (compute/memory big-O), visual appeal,
   control over features (style, strokes, colours, objects, background, expressions); find the bottleneck and
   move it.
Rules: pre-trained classifiers/embeddings OK (VGG, Inception, CLIP, ResNet features); no pre-trained generative
models, no distillation, no human evaluation, no checkpoint choice on test data. No training on the user's
machine; small CPU tests here; real training is the user's on Colab (the user decides budgets). Check library
versions before using an API. Never commit Drive IDs, personal paths or dataset contents.

## Commits
Earlier sessions: ca72dff, 0d0b7af, 7d24e3c. This session: 1837e6e (Task 2/5 trained-position window,
validation-based checkpoints, WM dropout, asymmetric VAE decoder option, benches). See `git log`.

## Findings so far (details in postmortem_draft.md / evidence.md)
- Task 2: evaluation used untrained temporal positions (fixed, tested); memorisation (19M params / 5,130 frames)
  -> validation-based checkpoint selection (fixed), dropout option; proxy arms decide the Colab override.
- Task 5: OOM fixed earlier (gradient checkpointing). Its VAE got only 7,500 steps at 256 px (Task 3's: 39.5k at
  64 px), LPIPS still falling -> undertrained. Bench VAE shows row seams 1.33 at step 1000 (Task 5: 1.34);
  Task 3's VAE (39.5k steps) ~1.05: seams look like an early-training artifact (checking at 2000/3000 steps).
- Task 4: base stage budget-limited (FID still falling); critic logs give no reason to change gamma schedules.
- Task 1: within-class collapse after ~9k steps; NOT reproduced on 32 px benches (uncond and c100, 6000 steps).
  Task 3 (class-conditional G and critics, same labels) did not collapse: counterevidence for "collapse by
  conditioning". Bench A/B control vs transitional running.
- Task 3: image critic diverged as gamma_img decayed (gamma now held, 0d0b7af); A/B on the f4 VAE running.

## Running jobs (scratchpad /tmp/claude-0/s/896917236125/scratchpad = $S; lost if the container dies)
Orchestrator scripts in $S (each runs in the background and logs what it starts):
- wm_orchestrate.sh: wm_posthoc.py per Task 2 proxy run (wm/P32, P256, P2048, P32drop) when wm.pt appears ->
  $S/wm/<run>/posthoc.json; then starts wm/P32small (dim96 heads3) and wm/P32noflip (--no_flip).
- t3_orchestrate.sh: when t3/V0 (bench f4 VAE, 3000 steps) saves step 2000 -> snapshot t3/V0_s2000, export
  t3/V0_s2000_vae.pt, start t3/L_def (gamma img 2->0.2, lat 1->0.1) and t3/L_hold (2/1 constant), 4000 steps,
  then seam_check on the snapshot.
- t1_orchestrate.sh: after t4/S_def (SR bench) logs step 1000 it kills S_def and starts t1/C_ctrl (gan_bench
  --classes 100); when wm/P32small finishes it starts t1/C_trans (--transition 0.1 0.3, two-branch).
Viewers: `python bench/wmshow.py "$S/wm/P*/log.jsonl"`, `python bench/lshow.py "$S/t3/L_*/log.jsonl"`,
`python bench/show.py "$S/t1/C_*/log.jsonl"`; seams: `python bench/seam_check.py <run>/resume.pt --data <npy>`.
Data: $S/data/anime64_dedup.npy (17,029 public CC0 anime faces, huggan/anime-faces deduplicated; NOT the
user's data), $S/data/mnist.

## Next steps
1. Read posthoc.json files; finish Task 2 numbers (OPEN-NUMBERS in the draft); pick WM_OVERRIDE; apply
   `$S/edit_nb02.py '<override json>' '<why>'` (adds WM_OVERRIDE + re-run note + best-val results cell).
2. Seams at V0 step 2000/3000 (OPEN-SEAMS). L_def vs L_hold (lshow.py). C_ctrl vs C_trans.
3. Write postmortem.md (fold the draft; root cause / fix / expected result per task), notebooks, README;
   pytest; commit; push.
4. Then milestone 2 and 3 above.

## Bench operation notes
- venv: /root/cocovenv/bin/python (torch 2.16.0+cpu). 4 cores, 13.35 GiB cgroup limit; ~1.5 GB per wm/GAN
  bench, ~2 GB VAE, ~3 GB latent GAN. Pin with `taskset -c`. Bench default --data paths are stale: pass --data.
- Never sleep > ~110 s in a foreground Bash call (120 s tool timeout); use background waiters.
- py-spy is installed in the venv: `py-spy dump --pid <pid> --locals` shows a run's current step.
