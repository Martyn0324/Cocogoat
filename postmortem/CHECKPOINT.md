# Checkpoint: post-mortem and fixes (updated 2026-12-31 ~07:45 UTC)

Cold-start notes. Branch `claude/cocogoat-revival-glfnmz` (commit and push only there; no PR unless asked).
Read `postmortem.md` (the final report; sections marked "running" wait for bench results) and `evidence.md`
(raw numbers). `postmortem_draft.md` is the superseded draft (delete it once postmortem.md is final).
`bench/` = CPU test benches.

## Request being worked on (user asleep; full autonomy granted 2026-12-31 ~06:35 UTC)
GOAL: make each of the five tasks work (Task 5 unifies all). Milestones, in order:
1. Final post-mortem report `postmortem/postmortem.md`: for every task the most likely root cause of each
   failure, the fix, and the expected result with the fix. Update notebooks (+ their .md guides) and README.
   Commit and push (checkpoint). STATUS: report committed (712b8fb) with running experiments marked; notebooks
   and README not yet updated.
2. Then verify proposed changes with small CPU tests (no GPU here; fewest iterations), debug failures to root
   cause, commit/push what is proven.
3. Then review Task 5's world model: strengths/weaknesses, bottlenecks (compute/memory big-O), visual appeal,
   control over features (style, strokes, colours, objects, background, expressions); find the bottleneck and
   move it. STATUS: cost profile measured (evidence.md "Task 5 compute"); KV-cached rollout implemented and
   tested (3.1x fewer rollout FLOPs); review text not written yet.
Rules: pre-trained classifiers/embeddings OK (VGG, Inception, CLIP, ResNet features); no pre-trained generative
models, no distillation, no human evaluation, no checkpoint choice on test data. No training on the user's
machine; small CPU tests here; real training is the user's on Colab (the user decides budgets). Check library
versions before using an API. Never commit Drive IDs, personal paths or dataset contents.

## Commits this session
1837e6e (window fix, validation checkpoints, dropout, asymmetric decoder), d9bca15 (notes), 712b8fb (report,
ResizeUp option `VAEConfig.up="resize"`, `WorldModel.forward_cached/rollout_cached`, benches), then the Task 5
commit after it (see `git log`): context loss (`context_mse`: the outputs that start a generated video), KV-cached
training rollouts in Task 2 and Task 5, `LatentClipBank` (`Task5Config.precompute_latents`), end-to-end Task 5
smoke test, bench/wm_t5ctx_bench.py (2 seeds: -2.1% error on a video's first 3 frames), evidence.md cost tables.

## Running jobs ($S = /tmp/claude-0/s/896917236125/scratchpad; lost if the container dies)
A worker restart at ~08:00 UTC killed every background job; they were relaunched from their resume.pt files
(benches save one at each evaluation). $S/cpu_sched.sh (log $S/cpu_sched.log) keeps 4 benches running in the
priority order of $S/cpu_prio.txt (SIGSTOP/SIGCONT); one-off python processes take a slot first. Relaunch it with
`cd $S && setsid nohup ./cpu_sched.sh > /dev/null 2>&1 < /dev/null &`.
- t3/L_hold (lgan_bench, gamma held 2/1) and t3/L_def (gamma 2->0.2, 1->0.1), 4000 steps, on
  t3/V0_s2000_vae.pt. Compare: `python bench/lshow.py "$S/t3/L_*/log.jsonl"`. ~5 s/step on a shared core.
- t3/V_resize (vae_bench --up resize, same args/seed as t3/V0). $S/vres_orchestrate.sh (log $S/vres_orch.log)
  snapshots steps 1000/2000, runs seam_check, then kills the run. Baseline V0 (subpixel): step 1000 psnr 20.43
  lpips 0.187 fd 463, seams c4 [0.997, 1.327]; step 2000 psnr 22.03 lpips 0.126 fd 209, seams c4 [1.141, 1.308].
- pan/A65 (wm_pan_bench --max_frames 65): Task 2 proxy with a strong copy baseline (copy 0.023).
- t1/C_ctrl (gan_bench --classes 100, 4000 steps; resumes at 3000); $S/t1b_orchestrate.sh starts t1/C_trans
  (--transition 0.1 0.3) when C_ctrl ends. Compare: `python bench/show.py "$S/t1/C_*/log.jsonl"`.
Done: wm/P2048, P256, P32 post-hoc (posthoc.json), t4/S_def step 1000, t5ctx (4 runs, $S/t5ctx_show.py).
Note: on Moving MNIST the window fix's rollout gain holds for P2048 only (ro mean 1.027 -> 0.963); P256 1.200 ->
1.211 and P32 1.248 -> 1.331 (worse); t+1 at context 42 improves in all three (-7.2%, -6.2%, -3.0%). Report it.

## Next steps
1. When results land: fill "running" items in postmortem.md (Task 2 pan proxy -> expected result + WM_OVERRIDE;
   Task 3 L_def vs L_hold; seams A/B -> recommend up="resize" or not; Task 1 C_ctrl vs C_trans).
2. Apply `$S/edit_nb02.py '<override json>' '<why>'` (notebook 02: WM_OVERRIDE + re-run note + best-val cell);
   other notebooks' budget notes (Task 5 VAE budget; Task 3 VAE budget); README section linking the report.
3. Task 5 smoke run end to end on CPU (never ran past the OOM on Colab): fake clips are in $S/t5smoke/clips
   (cocogoat.data.inter4k.make_fake_clips); run `python -m cocogoat.tasks.task5_world_gan --smoke --local_clips
   $S/t5smoke/clips --run_dir $S/t5smoke/run --device cpu`.
4. Write the Task 5 review (milestone 3) into postmortem.md; full pytest before the final commit (~45 min).
5. Task 5 still decays gamma_lat and gamma_T 1.0 -> 0.1 (Task 3's failure pattern): decide after L_def/L_hold.

## Bench operation notes
- venv: /root/cocovenv/bin/python (torch 2.16.0+cpu). 4 cores, 13.35 GiB cgroup limit (the OOM killer takes the
  largest process: it killed L_def once at ~13.9 GB total RSS). ~1.5 GB per wm/GAN bench, ~2 GB VAE bench, ~3 GB
  latent-GAN bench. Bench default --data paths are stale: pass --data.
- Background tasks die at their timeout (max 2 h): launch long-lived orchestrators with
  `setsid nohup ./x.sh > log 2>&1 < /dev/null &`.
- Never sleep > ~110 s in a foreground Bash call; use background waiters.
- py-spy is installed in the venv: `py-spy dump --pid <pid>` shows where a run is.
