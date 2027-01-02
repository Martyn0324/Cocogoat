# Checkpoint: post-mortem and fixes (updated 2027-01-02 ~15:35 UTC)

Cold-start notes. Branch `claude/cocogoat-revival-glfnmz` (commit and push only there; no PR unless asked).
Read `postmortem.md` (the final report; items marked "running" wait for bench results) and `evidence.md`
(raw numbers). The superseded draft `postmortem_draft.md` was removed (every claim checked against the report
and evidence.md first; it is in the git history).
`bench/` = CPU test benches.

## Request being worked on (user asleep; full autonomy granted 2026-12-31 ~06:35 UTC)
GOAL: make each of the five tasks work (Task 5 unifies all). Milestones, in order:
1. Final post-mortem report `postmortem/postmortem.md`: for every task the most likely root cause of each
   failure, the fix, and the expected result with the fix. Update notebooks (+ their .md guides) and README.
   STATUS: done (dd3b977): report, notebook 02 WM_OVERRIDE (dropout 0.1), each guide's "After the post-mortem"
   section, README link. Items marked "running" in the report still wait for the benches below.
2. Verify proposed changes with small CPU tests (no GPU here; fewest iterations), debug failures to root cause,
   commit/push what is proven. STATUS: benches below running.
3. Review Task 5's world model (bottlenecks, big-O, visual appeal, control). STATUS: written ("Task 5 review"
   section of postmortem.md); its items are labelled measured / tested / proposal.
Rules: pre-trained classifiers/embeddings OK (VGG, Inception, CLIP, ResNet features); no pre-trained generative
image models (a pre-trained language model is allowed: "It'll be used to generate words, not images directly, so it
fits", user ~20:45 UTC), no distillation, no human evaluation, no checkpoint choice on test data. No training on the user's
machine; small CPU tests here; real training is the user's on Colab (the user decides budgets). Check library
versions before using an API. Never commit Drive IDs, personal paths or dataset contents.

## Commits this session (see `git log`)
1837e6e window fix, validation checkpoints, dropout; d9bca15 notes; 712b8fb report, `VAEConfig.up="resize"`,
`WorldModel.forward_cached/rollout_cached`; c9360f6 Task 5 context loss (`context_mse`), cached training rollouts
(Task 2, Task 5), `LatentClipBank` (`Task5Config.precompute_latents`), Task 5 smoke test; dd3b977 Task 5 review,
Task 2 position table, notebooks, README, wm_pan_bench resume; acc0421 activation memory with the KV cache
(bench/t5_mem.py: 0.43 GiB per clip with checkpointing, 1.68 without); 8a2ffa7 weak points, variable-context
bench (negative); db21100 `Task5Config.vae_chunk` (WRONG premise, corrected and removed later: the VAE already splits no-grad
calls into 32-frame passes since 939f629; only db21100's fp32-features fix stands); run-plan folder rules; SR stage reads its frames through a lazy `_Rows` view (no 25 GiB host copy);
notebooks 01/03/05 default to new run folders (task1_v3, task3_v2, task5_v2); 9c835fd `Task2Config.vae_crop`
(crop training, default off) + `bench/vae_cost.py` (256 px VAE step, corrected count: 425 GFLOP per image,
VAE 55%, LPIPS 28%, EQ 8%, critic 9%; torch's conv-backward FLOP formula ignores groups, see evidence.md).
8cc49bf corrections of db21100 (no eval OOM; vae_chunk removed; smoke test records the VAE's inner passes,
mutation-checked) and of 9c835fd's FLOP shares; 07ad8a2 `slide_rollout`: one noise draw per frame in sliding
rollouts (training-time eval past the window, `WorldGANSystem.generate`), matching the KV-cached training rollout
(a mismatch c9360f6 introduced; report Task 5 item 8); 49b0dac SR stage: resumed sessions keep the RNG stream
(manual_seed(123) used to reset it: each resume replayed the first batches) + `Task5Config.sr_mapped_prob`
(default 0, experimental: share of SR inputs that are the VAE round trip) with `*_mapped` SR validation metrics
always logged in Task 5; ec1028e `Task5Config.sr_tag` (second SR arm in sr_<tag>/ + eval_<tag>/), notebook 05
OVERRIDE + optional cell 8 (SR A/B, RUN_SR_AB = False), tools/make_notebooks.py re-synced with the notebooks
(earlier commits had edited 01/02/03/05 directly) + test_notebooks_are_what_their_generator_writes: EDIT
NOTEBOOKS ONLY THROUGH tools/make_notebooks.py, then run it.
2e2a6d2 / a121335 report: A65 result, V_resize step 1000; Task 5 windows recompute the EMA memory from the
window's first frame (7-frame memory), slide_rollout docstring. 905e35e `bench/vae_cost.py --up`:
resize up-sampler cost (Task 5 VAE decoder fwd 46.2 -> 67.7 GFLOP/image, +47%; training step 425 -> 497 GFLOP,
+17%; CPU time +4%; bench scale ~+8%/step, so V0 at step ~2160 = V_resize at 2000 in compute). 59f1056 report rules line
lists every pre-trained network use (LPIPS loss, DINOv2 critic in Task 4, ResNet-18 bench metrics). 30eac18
CLIP-space FD: `common.eval_judge`; Task 4 `fd_clip_1024`, Task 5 `image_fd_clip_1024` (Kynkaanniemi et al.,
ICLR 2023, arXiv 2203.06026: Inception FID moves with ImageNet class statistics, worst on FFHQ = Task 4's data);
first Task 4 end-to-end test (`test_task4_smoke_run_scores_its_images_in_a_second_feature_space`); run-plan step 5
gets a baseline eval of the existing Task 4 checkpoints (rename eval -> eval_run1 first).
transformers 5.27.1 is now installed in the venv (the real CLIP B/32 path was checked on CPU).
e173da5 `task2_world.vae_backward` (used by train_vae, i.e. the VAE stages of Tasks 2/3/5): the adaptive weight
no longer re-runs the backward passes through LPIPS-VGG and the critic; same weight and gradients (test), critic-phase
step 469.3 -> 425.4 GFLOP per 256 px image; vae_cost.py now counts the adaptive weight (the earlier "critic adds
~10% of FLOPs" was wrong: +21.6% as Colab ran it, +10.2% now). bench/vae_bench.py deliberately still uses
adaptive_weight (running arms share V0's code).
dd712f4 vae_cost.py --task 3: Task 3's VAE critic phase was +56% FLOPs (+41% with vae_backward); Colab's step time doubled.
2e1bc7f Task2Config.vae_profile_steps (default 0): torch.profiler tables profile_critic_off/on.txt in the VAE folder
(StepProfiler in tasks/common.py; skips 8 steps per phase). Task 5 notebook explains the override. The profiler
leaves one Kineto thread, hence a new fork warning in the suite (harmless).
c01429d resize decoder for Tasks 3/5 + load_compatible pre-check (see V_resize below) + Task 3 smoke test.
9341581 report cost line. 9357f6c `SRConfig.up` ("subpixel" default, "resize" option; same FLOPs, tested) and
sr_bench --up / seam ratios / reseed / final.pt. 55ae198 transitional conditioning in Task 1: `Task1Config.cond_transition` (default (), notebook OVERRIDE sets [0.1, 0.3]); Generator.cond_scale
(non-persistent buffer: no state_dict change, so Task 4 checkpoints still load through load_compatible);
Discriminator.two_branch (returns [psi, class score]); AdversarialTrainer: [B, 2] logits -> L_uc + w L_c with
CriticSlot.class_weight, GP and gap/pair_std/logit_mean on psi + w*class, logs d_loss_uc / d_loss_c; other shapes
assert. best/final checkpoints store cond_scale; finalize_best restores it. Tests: 3 unit + Task 1 e2e smoke
(first Task 1 end-to-end test); 5 mutations caught. torch.compile (aot_eager, inductor; CPU) follows the
in-place buffer with one frame.
a2767d8: Tasks 1 and 3 final evaluations use track_best=False (a 50k final FID beat 10k
periodic ones by sample-count bias alone and replaced best_G_ema.pt; reproduced in the smoke tests with
eval_n 32 / final_eval_n 128, mutation-checked); Task 3 finalize_best (G_ema_best.pt, samples/best*.png,
summary["best"]); notebook 03 shows best*.png; bench: vae_bench --reseed, seam_check cells f..2. Suite: 83 passed.
06fd28a draft removed; d00c581 READMEs. f52386a Task 1 candidate fix 2 as an option,
off: Task1Config.mbstd_same_class -> GPUImageBank.sample(tile_classes=D.mbstd_group) (tests: test_data.py
test_image_bank_can_tile_class_lists..., e2e test_task1_smoke_run_with_its_opt_in_options...; 5 mutations caught);
report, notebook 01 comment and write-up name the override for a collapse rerun. Suite: 84 passed.
65e7153 interim crop evidence; c412ee0 bench/task3_cost.py (Task 3 step: image critic 52%, decoder 23%).
6630188 Task 5 VAE trains on 128 px crops (`_vae_stage().vae_crop = 128`; smoke run
32 of 64 px; e2e test records every VAE batch's crop; mutation caught); report (results row 5, run plan step 3,
root cause 3, expected result, "Image quality" item 2, Task 3 lever (e)), evidence, notebook 05 + write-up.
Suite: 84 passed. 13a019a archiving test covers crop changes (85 tests). d2a97b8 gamma A/B result + crop
6000/7000; c6fcf74 run plan overrides; 7d83bec Task 3 write-up; 9690b0e crop 8000; 4e0b745 bench import
cleanup; a9a1bae checkpoint; 1b1fea4 evidence "f8 VAE: up-sampler and crop A/B" (interim, step 1000).
2e3858c notebook headers name RUN_DIR's new defaults; 64fe94b f8 up-sampler result (report + evidence);
16cd86b Task 5 world-GAN: FD reference frames from their own seed + resume test (report Task 5 item 9; 5
mutations caught); 7de1b18 Task 3 VAE trains on 32 px crops (`_vae_stage_defaults().vae_crop = 32`),
notebook 03 gets OVERRIDE, report/evidence/guide. 2ca395c SR up-sampler A/B result (SR keeps sub-pixel;
report Task 5 root cause 4, evidence), bench/t5_rehearsal.py (Task 5 dress rehearsal driver).
0788b9a `Task5Config.wm_adv_cap` (off by default): `GradScale` view of the world model's predictions feeds
D_lat and D_T; `cap_adversarial_scale` scales the critics' gradient on them to <= cap x the MSE anchor's
(tests `test_cap_scales_only_the_critics_gradient_into_the_world_model`,
`test_task5_world_gan_applies_the_adversarial_cap`); 47994ac the reference is mse_weight x rollout MSE (mutation
to the bare MSE caught; 6 mutations caught in all); t5_rehearsal.py --override. 4aec028 bench/t5_grad_terms.py
and bench/t5_mse_only.py (Task 5 root-cause diagnostics). 2fb9c71 big-O table SR entry.
Full suite at 64fe94b: 85 passed (331.6 s); +3 tests since (world-GAN resume, two cap tests). The A/B watcher
runs the full suite once the 3-thread rehearsal is done ($S/t5r_ab/pytest.txt).
pyflakes (scratch venv $S/ipy_env) on the session's files: the "undefined name" reports in task4_hires.py and
task5_world_gan.py are false positives (names deleted by `del` after the closures' last calls; no closure
escapes); the rest are unused imports in older code, left alone.
Full suite after 2e1bc7f: 74 passed (203 s, OMP_NUM_THREADS=1); after 9357f6c: 79 passed. Run tests with
OMP_NUM_THREADS=1 while benches run: with default threads one smoke test took 155 s instead of 12 s.

## Running jobs ($S = /tmp/claude-0/s/896917236125/scratchpad; the scratchpad survived four worker restarts)
FOURTH RESTART 2027-01-01 ~20:46 UTC (uptime 36 s at 20:47:54; scratchpad, repo and venv kept) killed F3, F4, D1,
the F3 snapshot script, the after-run chains and the watcher. Found while relaunching: lgan_bench.py resumed at
N + 1 from a resume.pt written after step N's evaluation and before its training step, so a resumed run was one
update short and each later step drew the previous step's random numbers (a resume changed the result). Fixed: it redoes step N from the
saved random state and skips the evaluation already logged. Checked on the real bench ($S/f4/rc/rc.sh: F4's
arguments, 6 steps, evaluations at 0/3/6, resumed from the step-3 resume.pt): the fixed code's final.pt equals the
uninterrupted run's in all 194 tensors and its step-6 row matches; the committed code's differs in all 194. Unit
test tests/test_lgan_bench.py::test_a_resumed_run_ends_exactly_as_the_uninterrupted_one fails on the committed
code (33 generator tensors differ) and passes on the fix (full suite 21:16 UTC: 109 passed in 378 s,
OMP_NUM_THREADS=1). Runs are unchanged when not resumed (the new condition
is the old one when `resumed` is False). Earlier runs that resumed under the old code, from their logs: F1 (at
1001 and 2501), F2 (2501), L_def (1, twice from the same resume.pt), L_hold (1), L_lat (1501): each ran 1 or 2
of its 4000 updates fewer and went on with another random stream, which is another valid run of the same
recipe (as a reseed). I keep their verdicts: one update in 4000 is far below the effects the readings measure,
and these single-seed runs already carry seed noise. vae_bench.py and gan_bench.py have the same N + 1 resume
(C0, C1, C2 branched at 7001 from the same copied resume.pt, so alike; V_resize resumed at 1); wm_pan_bench.py
and t5_mse_only.py resume at N. Both fixed the same way in the next commit (tests/test_bench_resume.py fails on their old
resume with the two fixes below applied, and passes now), with two bugs those tests found: gan_bench.py could not
build its generator since 55ae198 (Task 1's transitional-conditioning port gave Generator a cond_scale buffer; the
bench's class attribute of that name makes register_buffer refuse it: KeyError; every gan_bench run predates the
port, the last C_trans at 12-31 10:13, so no result is affected), and vae_bench.py stopped after step 0's
evaluation whenever --stop_at was left at 0 (since 3f7575c; the four runs since, C0-C2 and GRN, all passed
--stop_at). Evidence.md's F1 passage ("not checked bit for bit") corrected. Full suite 21:24 UTC: 112 passed in 429 s (the two
bench test files rerun after a comment-only rewording: 7 passed). Resumed now with the fix: F3 at its step-3000 training step (20:58), F4 at step
0 (20:58; its resume.pt was from the step-0 evaluation); D1 (t5_mse_only.py, already exact) from its step-1000
checkpoint (20:49; rows 1100-1200 are recomputed, the json is rewritten from the checkpoint's rows). D1 finished
23:02 UTC, its post hoc 23:04 (result under "E6 D1"); e6e.sh is done (rerunning it changes nothing).
Relaunch after another restart (each script is idempotent and resumes): `for f in $S/dec/f3.sh $S/dec/f4.sh
$S/dec/decswap/snap_r.sh $S/dec/decswap/chain_r.sh $S/dec/decswap/chain2.sh $S/dec/f4chain.sh $S/e6/e6e.sh; do
setsid nohup $f >> ${f%.sh}_r.out 2>&1 < /dev/null & done`, then the watcher $S/e6/wait16.sh as a background task.
snap_r.sh = snap.sh without 2500/3000 (done); chain_r.sh = chain.sh without part 1 (done). Pace: F3 10.9 s/step
(1000 left: ~00:00 UTC 2 January, then f3_read, the full swap and U1/A1), D1 1.25 s/step (~22:50), F4 ~07:00-09:00
UTC 2 January. F3 ended 23:48 UTC; its chains (f3_read, the full swap, U1/A1) ended 00:05 UTC 2 January: snap_r.sh,
chain_r.sh and chain2.sh are done. F4 ended 07:00 UTC 2 January and $S/dec/f4chain.sh 07:06 UTC ("F4 RESULT"
below); the dec0_* checks ended 15:32 UTC ("DEC0 METRIC" below); no bench of mine is running now.
Third restart 2027-01-01 ~02:51 UTC killed every job (details in the E5/E5b block below). For the jobs running
now, after a restart run `cd $S && setsid nohup ./relaunch2.sh > relaunch2.log 2>&1 < /dev/null &`: it restarts
$S/dec/orch.sh (F1, F2) and $S/e5r/orch.sh (E5, E5b); every arm resumes from its checkpoint. relaunch.sh (below)
is for the older arms, all finished.
Second restart ~17:03 UTC killed every job. L_lat was restarted by hand at 17:05 (resumed at step 1501); S_res
was lost at step 1000 (decided from that point, not rerun: see evidence "SR up-sampler A/B"). relaunch.sh now
also restarts the Task 5 rehearsal (t5r) and is otherwise safe to rerun (every arm checks its done marker).
After a worker restart (all background jobs die), run `cd $S && setsid nohup ./relaunch.sh > relaunch.log 2>&1
< /dev/null &`: it restarts every unfinished bench from its resume.pt (saved at each evaluation), the watchers
($S/vres_watch.sh, $S/t1_chain.sh) and the CPU scheduler $S/cpu_sched.sh (log $S/cpu_sched.log; keeps 4 benches
running in the priority order of $S/cpu_prio.txt; one-off python processes take a slot first).
- t3/L_hold (lgan_bench, gamma held 2/1) and t3/L_def (gamma 2->0.2, 1->0.1), 4000 steps, on
  t3/V0_s2000_vae.pt. Compare: `python bench/lshow.py "$S/t3/L_*/log.jsonl"`; markdown table: `python
  $S/ltable.py`. DONE (4000): FD vs decoded 863 (hold) vs 921 (decay; stalled 1007 -> 1010 over 3000-3500),
  image critic gap +1.11 vs +2.61, latent gap +2.01 vs +3.88. In evidence.md ("Task 3 R1/R2 schedule A/B") and
  the report (Task 3 root cause 1 "confirmed", results row 3, Task 5's R1/R2 paragraph: L_lat "running").
- t3/L_lat (image gamma held 2.0, latent 1.0 -> 0.1): isolates the latent critic's schedule (Task 5's D_lat / D_T
  use 1.0 -> 0.1). Started by $S/llat_watch.sh once L_hold, L_def and V_crop32 have exited (memory); in
  relaunch.sh's arm loop and cpu_prio.txt (above V_crop32). ~6 h. Decision: if L_lat stalls like L_def or ends
  clearly worse than L_hold at 3500-4000, hold Task 5's gamma_lat and gamma_T at 1.0 (Task5Config fields, override
  `{"gamma_lat": [1.0, 1.0], "gamma_T": [1.0, 1.0]}`); if it tracks L_hold, keep Task 5's schedules and say so.
  DONE (~20:28 UTC): step 4000 FD vs decoded 860.2 (hold 862.9, def 920.9), still improving (1075 -> 926 -> 860):
  the numeric rule keeps Task 5's decaying D_lat / D_T schedules (no config change). Image critic healthy (gap
  +1.30), latent critic drifted like L_def's (+3.80, pair spread 1.01) without costing FD. Report (Task 5's R1/R2
  paragraph) and evidence.md (after "Task 3 R1/R2 schedule A/B") updated.
- t3/V_resize: DONE (stopped at step 2000): psnr 23.04 lpips 0.104 fd 134 (floor 123), seams c4 [0.98, 0.901]
  vs V0 at 2000: 22.03, 0.126, 209, [1.141, 1.308]. Decision made and implemented (c01429d):
  up="resize" in Task 3 `_vae_stage_defaults()` and Task 5 `_vae_stage()` and their smoke configs; VAEConfig
  default stays "subpixel". Same commit: load_compatible checks keys/shapes before loading (no half-loaded fresh
  starts), train_vae resumes through it (a mismatched VAE checkpoint is archived instead of crashing), and a Task
  3 end-to-end smoke test (synthetic array).
- pan/A65: DONE (result in the report, Task 2, and evidence.md).
- t1/C_ctrl, t1/C_trans: DONE. Neither collapsed within classes (div 1.2-1.3); step 4000 FD 609 vs 466, P 0.52
  both, R 0.30 vs 0.27; C_trans behind until 2500. Table in evidence.md; report Task 1 updated; ported (above).
- t3/V_crop32 (vae_bench, V0's args + `--crop 32 --steps 12000 --eval_every 1000`): started by $S/vcrop_watch.sh
  once V_resize has stopped (memory), snapshots steps 4000/8000 into t3/V_crop32_s4000/_s8000 with seam_check
  (log $S/vcrop_orch.log), stops it at 8000. FLOP-matched (evidence.md "VAE crop training"): crop step 4000 =
  V0 step 1000 (0.98x), crop step 7000 = V0 step 2000 (0.94x). INTERIM: crop 4000 = 25.01 dB / LPIPS 0.072 /
  FD 92 vs V0 1000 = 20.43 / 0.187 / 463. Step 5000 (critic on, 0.61x V0-2000's compute): 26.00 / 0.053 / 43
  vs V0 2000 22.03 / 0.126 / 209 -> DECIDED: Task 5 trains its VAE on 128 px crops (this commit). Add crop 7000
  and 8000 to evidence.md when they land (the watcher stops the run at 8000). DONE: 8000 = 27.90 / 0.031 / 15.4,
  seams c4 1.008/1.042 (fading); stopped 14:21. L_lat started 14:21 (pid 4964).
Done: wm/P2048, P256, P32 post-hoc (posthoc.json; in the report), t4/S_def step 1000, t5ctx (4 runs).

- t3/V8_sub and t3/V8_res (vae_bench, f8 = Task 3's latent shape 8x8x16: --channels 32,64,128,128 --blocks
  1,1,1,1, else V0's args, --reseed 1, --up subpixel / resize). $S/v8_watch.sh (log $S/v8_watch.log; in
  relaunch.sh) starts them once L_hold and L_def have exited, snapshots steps 1000/2000 into t3/V8_*_s<step>/
  with seams.json (cells 8, 4, 2), stops each at 2000. Question: does the f4 result (resize sharper, no seams)
  transfer to f8, the latent shape Tasks 3 and 5 use? Compare psnr/lpips/fd at equal steps (compute differs
  by the decoder's up-sampling cost: see vae_cost.py --up) and the seam ratios.
  STEP 1000 (in evidence.md): sub 16.91 dB / 0.314 / FD 1797, seams c8 1.75/1.80; res 18.44 / 0.270 / 572,
  c8 1.04/0.88 but c2 0.77/0.74 (2 px rows/columns 25% smoother: check at 2000). Table: `python $S/v8table.py`.
  DONE (both stopped at 2000): res 19.11 / 0.229 / 396 vs sub 17.43 / 0.284 / 1486; sub seams c8 1.57/1.74.
  In the report (64fe94b). V8_crop DONE (stopped at 7000): 19.48 / 0.197 / 228 at 0.95x V8_res-2000's compute
  -> Task 3 crops (this commit). Reconstruction grids (dataset images, never commit): $S/viz/*.png.
- DONE (this commit; the stash was applied): Task 3 `_vae_stage_defaults()` gets `c.vae_crop = 32` (comment: ~3x fewer FLOPs over the schedule,
  vae_cost.py --task 3: 7.0 / 13.8 vs 28.2 / 38.0 GFLOPs per image before / after the critic), smoke_config
  `cfg.vae_stage.vae_crop = _vae_stage_defaults().vae_crop`, and test_task3_smoke_run_goes_end_to_end records
  t2.random_crops sizes and asserts {(64, 32)}. Apply (`git stash pop`) only if V8_crop beats V8_res at equal
  compute (4000 vs 1000, 7000 vs 2000); then report Task 3 root cause 2(e), results row 3, run plan step 2,
  notebook 03 + write-up, evidence. Otherwise `git stash drop` and record the result.
- t3/V8_crop (V8_res's args + --crop 32 --steps 12000): $S/v8crop_watch.sh (log $S/v8crop_watch.log; in
  relaunch.sh) starts it with the V8 arms, snapshots 4000/7000 (seams.json), stops at 7000. FLOP-matched to
  V8_res: crop 4000 = V8_res 1000 (1.00x), crop 7000 = V8_res 2000 (0.95x). Question: Task 3's VAE (f8, 64 px)
  on 32 px crops (attention sees 4x4 instead of 8x8 latents in training).
- t4/S_sub and t4/S_res (sr_bench, 2000 steps, eval every 500, --up subpixel / resize; same training stream:
  the bench reseeds after building the net). Lowest priority in cpu_prio.txt, started 11:15 UTC (paused until a
  slot frees). No resume support: after a worker restart, start them again from scratch (same command; see
  `$S/t4/S_*/args.json`). Compare psnr/lpips and sr_c2/sr_c4 (seam ratios; real ~1.0, bicubic ~1.06-1.09) at
  equal steps; the FLOPs per step are equal by construction (tested). DONE: tie at step 1000 (18.29/0.226 vs
  18.24/0.227) but resize has row seams 1.32/1.26 (sub 0.97/0.90) -> SR keeps sub-pixel (report + evidence).
- t5r/run (bench/t5_rehearsal.py, started 17:12 UTC, 3 threads; log $S/t5r/run.txt, metrics
  $S/t5r/run/{vae,worldgan}/metrics.jsonl, grids $S/t5r/run/worldgan/samples/): Task 5's real run() with stage
  vae (0.5 h) then worldgan (2.5 h + evaluation pauses; ~5 s/step on 1 thread at batch 16) on coloured Moving
  MNIST, 64 px, small models. Check: finite losses, critic gaps, wm_latent_mse vs copy_latent_mse per horizon
  step, image_fid_256 trend (ResNet-18 features), rollout grids. Then evidence + report (Task 5 expected result).
  Pass criteria, fixed at 17:20 UTC before any world-GAN result: (1) no non-finite losses and the 2.5 h budget
  completes; (2) final eval: wm_latent_mse below copy_latent_mse at every horizon step 1..8; (3) image_fid_256
  lower at the final eval than at the first; (4) no critic failure signature (rising d_loss and pair_std with gap
  near 0, or a gap that keeps growing while d_loss -> 0); (5) rollout grids continue the digits' motion and the
  image grids show digit-like shapes. A failure of any one gets a root-cause investigation before any claim.
  L_lat interim (step 1500): FD 2099 vs hold 2177 / def 2123; FD vs decoded 1580 vs 1662 / 1604 (tracks hold).
  L_lat decision rule, made numeric at ~19:05 UTC (step 2500 seen: FD vs decoded 1181 vs hold 1168 / def 1128;
  nothing from 3000 on): hold Task 5's gamma_lat and gamma_T at 1.0 if L_lat's FD vs decoded at step 4000 is
  more than 3% above L_hold's (863, i.e. > 889), or if from step 3000 on it improves less than 1% between
  evaluations while L_hold improves >= 1%; otherwise keep the decaying schedules. Report the latent critic's gap
  and pair spread either way (L_def's latent gap rose to +3.88 vs L_hold's +2.01).
  RESULT so far (criterion 2 failing): the world model stays at "copy the last frame" (eval t+1 0.361 / 0.392
  vs copy 0.379 at steps 373 / 698; train wm_mse_ctx flat ~0.38). Root-cause evidence: $S/../t5r_grad.py on the
  step-373 checkpoint: the critics' gradient on G_wm is ~3x the MSE's (D_lat 2.6-4.2, D_T 3.8-4.6 vs MSE
  1.2-1.5) and D_T's points against it (cosine -0.36..-0.39); Adam has beta1 = 0, so each step follows the
  current dominant gradient. Control $S/t5r_ctrl (t5r_mseonly.py: same WM, data, Adam, schedules, clip; MSE +
  context MSE only, 1 thread): held-out t+1 / t+4 0.317 / 0.824 at step 100 and 0.288 / 0.760 at step 200 vs
  copy 0.365 / 1.253. Fix candidate: wm_adv_cap (commit 0788b9a, off by default, tested).
- PERTURBED: from 18:28 to 18:56 UTC my extra single-thread jobs (the MSE-only control, a script check, the
  gradient script) put a 5th thread on the 4 cores; the 3-thread rehearsal ran ~20x slower (25 steps in 24 min
  incl. two evaluations; 0.017 it/s vs ~0.45), so its wall-clock schedules advanced ~0.3 h with almost no steps.
  Its numbers up to step 889 (eval at 18:34, step reached before 18:31) are clean; later ones are not a fair
  reference. Lesson: no extra CPU job while a multi-thread arm runs.
- t5r/run STOPPED at 19:30 UTC (step ~1500 of 2.5 h; marker $S/t5r/STOPPED, which relaunch.sh honours): its
  numbers after step 889 are perturbed and the A/B's ctrl arm replaces it. Its last evaluations (steps 1055 /
  1465): wm t1 0.410 / 0.349, t4 1.598 / 1.720, t8 1.718 / 1.725 vs copy 0.379 / 1.278 / 1.636; PSNR t8 20.0 /
  18.7 (21.7 at step 698); image FD 602 / 582 (505 at step 698).
- t5r_ab/{ctrl,cap}/run: the A/B. Design changed at 19:30 UTC, before any A/B result, to start it now and free
  cores for the user's new bench requests: the rehearsal's world-GAN stage on copies of its VAE, side by side at
  1 thread each (was 2+2 after L_lat), --gan_hours 3.5 (was 2.5; the clock pauses during evaluation), evaluation
  and samples every 30 min in both arms (--override eval_minutes/sample_minutes 30); cap adds "wm_adv_cap": 1.0
  (reference = mse_weight x rollout MSE, commit 47994ac). Same seed, same contention. Started 19:30, expected
  end ~00:00-00:30 UTC. Note: the cap arm's two extra autograd.grad calls make its steps slower, so at equal
  training time it sees fewer steps (a real cost on Colab too, size unmeasured on GPU). $S/t5r_ab_watch.sh only
  (re)starts the arms (idempotent; relaunch.sh runs it). Logs $S/t5r_ab/{ctrl,cap}.txt, metrics
  $S/t5r_ab/*/run/worldgan/metrics.jsonl. Full pytest started 19:31 on 1 thread ($S/t5r_ab/pytest.txt, .rc).
  Pass criteria for cap, fixed at ~18:36 UTC (reference
  now ctrl instead of the 3-thread run): (a) the rehearsal's criteria (1), (3), (4), (5); (b) final eval:
  wm_latent_mse below copy_latent_mse at every horizon step 1..8, and below ctrl's at steps 1 and 8; (c)
  wm_frame_kid_t8 no worse than ctrl's final value by more than 10%; (d) image_fid_256 no worse than ctrl's
  final value by more than 10%. Pass (b)-(d) -> recommend wm_adv_cap 1.0 for Colab (default on, with a test);
  fail (c) or (d) -> report the trade-off and keep it off; fail (b) -> back to root-cause investigation.
  Visual check (criterion 5) of the 3-thread run at steps 373 and 889: in the rollout grids the predicted
  digits fade to black within a few frames (2 of 4 clips) or smear into blobs; the image generator's samples
  are specks on black. A blank frame scores about as well as copying in latent MSE, which is why the MSE
  sat near copy level. Gradient check at step 899 (bench/t5_grad_terms.py): D_T's gradient 2.2-2.5x the
  MSE's, cosine -0.64..-0.72 (stronger than at step 373); D_lat's cosine +0.32..+0.46.

  A/B INTERIM (evals at steps ~378/725/1044; no decision before the final eval): ctrl reproduces the failure
  (latent MSE t1/t4/t8 0.419/1.613/1.731 vs copy 0.379/1.278/1.636 at 1044); cap 0.266/0.795/0.996 (t8 creeping
  up from 0.896); frame KID t8 x1000 ctrl ~8.8k vs cap ~12.4k (cap ~40% worse: criterion (c) failing so far);
  image FID 567 vs 553. Rollout grids at ~1040: BOTH arms' predictions fade to black within a few frames (cap
  faster and cleaner), so criterion (5) fails for both so far. The cap arm's numbers are close to the MSE-only
  control's (t1 0.249-0.265, t4 0.68-0.71 at steps 400-700; t5r_drafts.md): capped critics leave an MSE-dominated
  model, whose low MSE comes from regressing to the mean frame (near black), not from learned motion. Caveats
  noted, not acted on (criteria are fixed): the eval logs no copy-baseline KID, and latent MSE rewards near-blank
  frames. If the final eval confirms (5) failing for both: report it, no claim, and investigate why the world
  model fades at this scale (candidates: training length; Adam beta1 = 0 inherited from GAN settings for a
  regression target; sub-cell motion in 8x8 f8 latents). Design and criteria to be written here before launch.

  A/B FINAL (both 3.5 h budgets ended 23:26-23:27 UTC, ~1 h earlier than estimated; ctrl 2566 steps, cap 2530):
  | arm | wm_latent_mse t1..t8 | image_fid_256 first -> final | frame KID t8 x1000 | PSNR t8 |
  | ctrl | 0.361 1.081 1.519 1.597 1.634 1.699 1.717 1.606 | 688.5 -> 559.7 | 10555 | 20.82 |
  | cap  | 0.251 0.473 0.639 0.771 0.870 0.949 1.002 1.046 | 468.4 -> 496.0 | 12346 | 23.97 |
  copy: 0.379 0.751 1.051 1.278 1.439 1.541 1.604 1.636. Criteria as fixed ~18:36 UTC:
  (a) rehearsal criteria: (1) both pass (no non-finite value in either log; budgets complete). (3) ctrl passes;
  cap FAILS (468.4 first, 496.0 final). (4) cap FAILS ("a gap that keeps growing while d_loss -> 0": D_T gap
  2.25 -> 4.92, d_loss 0.144 -> 0.019; D_lat gap 2.78 -> 3.65, d_loss 0.108 -> 0.059); ctrl's D_T shows the same
  over its second half (gap 1.99 -> 3.76, d_loss 0.182 -> 0.036, steps 1250-2500), its D_lat steady (gap ~2.5,
  d_loss ~0.14). (5) both FAIL (final grids viewed): cap's predicted digits vanish within 3-4 frames; ctrl's keep
  colour blobs near their starting places, scrambled, not moving. (b) passes (below copy at all 8 steps; below
  ctrl at 1 and 8). (c) FAILS (frame KID +17%). (d) passes (FID -11%).
  VERDICT under the fixed rule (a rehearsal criterion fails): NO CLAIM; wm_adv_cap stays opt-in and off; the
  root-cause investigation is E4 (M0 running). Recorded at 23:38 UTC (commit 7c2e706).
  POST HOC (computed after the verdict's data; labelled so in every write-up): on bench/t5_mse_only.py's 40
  held-out clips ($S/e4/post_{ctrl,cap}.json, grids post_*_rollout_00000.png), fade t1/t4/t8 = decoded brightness
  of predictions / of decoded real frames (the VAE's dimming cancels): ctrl 0.72 / 0.79 / 0.84, cap 0.79 / 0.10 /
  0.05. Baselines on the same clips ($S/e4/baselines.py; latents normalised: mean 0.00, variance 0.99): zeros
  (the mean latent) 0.99 at every step, decoded fade 0.016; best shrunken copy alpha_k * z_last, alpha_k fitted on
  the 360 TRAINING clips (0.798, 0.611, 0.481, 0.384, 0.314, 0.266, 0.233, 0.215): 0.332 0.602 0.758 0.857 0.911
  0.936 0.953 0.961, decoded fade 0.075 / 0.022 / 0.018 (this decoder renders 0.8 x a latent at 7.5% of its
  brightness). Same clips: cap 0.246 0.465 0.609 0.727 0.810 0.876 0.950 1.026 (26% below the shrunken copy at t1,
  15% at t4, 0% at t7; above zeros at t8); ctrl 0.346 1.026 1.436 1.521 1.588 1.626 1.680 1.570 (above zeros
  from t2). Reading: "below copy" (criterion b) is a weak bar in a normalised latent space: shrinking toward the
  mean beats copy at every step and renders as fading. Without the cap the critics keep the frames' energy but
  not the motion (worse than predicting the mean); with it the model learns something at t1-t5 (below the
  shrunken copy) and fades past it. M0 (MSE only) fades from step 100 (t1 fade 0.17, t4 0.03).
  ACTION (from this reading, not from a pre-registered rule): add to Task 5's evaluation the zero and shrunken-copy
  baselines and a latent energy ratio E[pred^2] / E[gt^2] (1 = keeps the real frames' energy; alpha^2 for the
  shrunken copy; 0 for the mean), alpha fitted on fixed training clips, so a Colab run shows this failure.

  CONFOUND FOUND ~22:40 UTC (bench/t5_mse_only.py smoke test, step 0, where the prediction equals copying exactly):
  the rehearsal VAE's reconstructions are much dimmer than the real frames (some strokes vanish), and the
  stage's rollout grid shows real context frames next to DECODED predictions. So part of the "fade to black" read
  from the A/B grids is the VAE, present even for a perfect copy; only darkening across horizons can be the world
  model's. The frame KID also compares decoded predictions with real pixel frames, so the VAE's gap is in both
  arms' KID. The A/B criteria stay as fixed; their report will add, labelled post hoc, the fading ratio below
  for each arm's final EMA world model (t5_mse_only.py --init_ckpt <run>/worldgan/ckpt/latest.pt --steps 0).
  E4, fading/dynamics investigation, criteria fixed 22:41 UTC (commit 847ec46) before any E4 result. Launch after the A/B ends,
  if its final grids or post-hoc fading show the world model failing to continue motion. Bench:
  bench/t5_mse_only.py (the rehearsal's VAE, data, world model, Task 5's optimiser and schedules; MSE terms
  only), --run $S/t5r/run --mnist $S/data/mnist --steps 6000 --pace 1.667e-4 (schedules end at 6000)
  --horizon 8 --grid_every 1000; 1 thread. Logs every 100 steps: held-out latent MSE t1..t8 vs copy (40 clips),
  and "fade" = mean brightness of decoded predictions / of decoded real frames at t1, t4, t8 (copy ~0.94-0.99;
  1.0 = no fading). Grids: real / decoded real / decoded prediction rows. Arms: M0 --beta1 0 (Task 5's
  setting) and M9 --beta1 0.9 (one change). Readings:
  - H-opt (momentum-free Adam slows learning the dynamics): supported if M9's t4 MSE <= 0.85x M0's at each of
    steps 2000, 4000, 6000 AND M9's fade_t4 >= M0's - 0.05 at 6000 (not bought by more fading); refuted if
    M9/M0 t4 MSE is within 0.95-1.05 at all three; else inconclusive.
  - H-len (the A/B's ~2700 steps were too short): M0's t4 MSE falls >= 5% from step 4000 to 6000 -> still
    learning; < 2% -> plateau at this scale.
  - Fading: a model "fades" if fade_t8 < 0.7. Reported for M0, M9 and (post hoc) the A/B's two arms.
  Predictions: M9 lower MSE than M0 (H-opt supported); M0 still learning at 6000. Order: the two post-hoc A/B
  evaluations, then M0 and M9 (in parallel only if F1 + F2 + 2 x ~2 GiB stays under ~12 GiB; else one after
  the other).
  DEVIATION from the launch rule and order above (logistics only; E4's readings unchanged): M0 started 23:26 UTC,
  before the A/B verdict, on a core left idle by C2's end ($S/e4/M0.json, M0.txt, M0_rollout_*.png; pid 24450;
  VmHWM 1.93 GB). Reason: E4's question (does beta1 = 0 or the run length hold the world model back?) bears on
  Task 5's config whatever the A/B shows, and F1 + F2 (~9 GiB at their peaks) leave room for only one ~2 GiB job
  after the A/B ends. M0 and M9 draw identical random streams (torch.manual_seed(0); the optimiser draws none),
  so running them at different times does not change the comparison. Next: when M0 ends (~01:50), the two
  post-hoc A/B evaluations one after the other (~5 min each), then M9 (~2.4 h). The A/B verdict itself uses
  only its pre-registered criteria and does not wait for them.
  CHANGED again (logistics): the A/B ended at 23:27, so the post-hoc evaluations ran at once (23:32-23:35, with the
  bank skipped for --steps 0); M9 started 23:47:40 beside M0 (pid 26942; $S/e4/M9.json), since the memory allowed it
  (F1 3.9 + F2 3.4 + M0 1.5 + M9 ~1.5 GB steady; M9's start peaked at 2.0 GB, away from the F arms' evaluations,
  which come every 1000 steps, ~90 min). M0 and M9 should end ~01:50 and ~02:15 UTC. M0 interim (no reading
  before 2000): step 900 t1 / t4 / t8 0.244 / 0.656 / 0.800 (0.73 / 0.77 / 0.83 x the shrunken copy), fade
  0.23 / 0.03 / 0.02.
  Memory check (00:00, 1 s samples over 5 min): M0 and M9 stay <= 1.64 GiB between their startups (their 3.1 GiB
  peaks were the startup: data, bank and held-out encoding); the four jobs together peaked at 9.93 GiB.
  E5, energy-score loss, readings fixed 2027-01-01 00:16 UTC (commit bef51c7; code in b46778f), before
  any E5 run. Why: M0 fades from step 100 while its latent MSE beats the shrunken copy (it learns some motion and
  renders it as the conditional mean, which the decoder shows as black). The energy score (cocogoat/losses/
  scoring.py, tested) is minimised by the true distribution of futures, not by their mean, and uses the world
  model's existing per-token noise input (two rollouts per context). Known risk: on 1024-dim frames it can gain
  ~30% by adding unstructured noise of the residual's size, with no digit structure; hence the visual reading R4.
  Arms (same data, seed, schedule as M0: --steps 6000 --pace 1.667e-4 --horizon 8 --grid_every 1000 --beta1 0,
  plus --ens 4 --train_eval 40 --save): ES (--loss energy) and TW (--loss mse: M0 reproduced; the optional
  evaluations restore the random state, so TW's hold_wm must equal M0's bit for bit, a check of determinism).
  Order: when M0 ends, the post-hoc train/held-out check of the A/B's two world models (--steps 0 --train_eval 40,
  ~5 min each), then ES (1 thread); TW when M9 ends (1 thread). ES costs ~1.6x M0 per step (~4 h).
  Readings at 6000 (tracked at 2000 and 4000):
  - R1 fading removed: ES single-sample fade >= 0.7 at t1, t4 and t8.
  - R2 conditional mean kept: ES ens_mean_wm <= 1.15x TW's ens_mean_wm at t1 and at t4.
  - R3 better distributional forecast: ES ens_es < TW's ens_es at every horizon.
  - R4 structure (visual, the 6000 grid): ES samples show digit strokes, not speckle, at t4 in >= 3 of the 4
    clips, judged against the decoded real frames (row 2).
  - R1b (ADDED 00:27 UTC, before any E5 run; R1-R4 unchanged): ES single-sample latent energy ratio
    (hold_energy, commit 8b95781) within 0.8-1.25 at t1, t4 and t8. Reason: bench/shrink_decode.py showed
    the rehearsal VAE turns a 10% latent shrinkage into a frame 32% as bright, so the brightness ratio of R1
    exaggerates shrinkage on this VAE; the energy ratio transfers to other VAEs. Reported beside R1; the verdict
    rule is unchanged (R1b does not replace R1).
  Verdict: "fixes fading (MSE-only setting)" if R1-R4 pass; "restores energy with unstructured noise" if R1 and
  R3 pass and R4 fails; "fails" if R1 fails; otherwise "mixed", reported reading by reading. Memorisation (TW):
  train_wm <= 0.8x hold_wm at t1 at 6000 -> present. Predictions: R1 and R3 pass, R2 passes, R4 uncertain.
  Consequence for Task 5 if it fixes fading: an opt-in energy-score anchor for the world-GAN stage (tested code),
  untested with the critics, recommended for an A/B on Colab; otherwise report it as tried.
  ADDED 2027-01-01 ~01:20 UTC, before any E5 run (E5's arms and readings unchanged). The user asked (~00:35) for
  the energy score's pros and cons and whether it scales. Done: literature check and CPU toys (evidence.md,
  "Energy score: what it sees as the event grows"; bench/score_sensitivity_toy.py, bench/score_training_toy.py).
  Cost is m generator passes (E5: 2, ~2x MSE per step), linear in the frame size; the real limit is statistical:
  from 256 values up the whole-frame score cannot tell structure from noise of the right per-dimension variance
  (E5 scores 1024-value frames). Sharpened prediction: R1 and R3 pass, R4 likely fails (verdict "restores energy
  with unstructured noise"). Code: energy_score(..., alpha) (almost fair form of AIFS-CRPS; default 1 is
  bit-identical to b46778f's formula in value and gradient, checked) and multiscale_crps (per-element CRPS of
  average-pooled frames; tests with mutation checks). Planned E5b, readings to be fixed before any E5 or E5b
  result: MS (multi-scale CRPS, per-token noise), MSG (MS with one noise vector per frame shared by all tokens,
  FGN-like) and ESG (energy score with shared noise), same schedule as ES, as slots free (TW ~04:40, F1/F2
  ~05:30). Their bench options are added only after ES and TW have started (~02:16): orch.sh launches the
  bench file as it is on disk.
  E4 RESULT (both arms done; TW started 01:54:12, so M0 and M9 ended at 01:34 and 01:54): H-opt REFUTED (M9/M0 at
  t4 = 0.993 / 0.997 / 1.005 at 2000 / 4000 / 6000; fade_t4 rule met). H-len: M0 t4 falls 2.4% from 4000 to 6000
  (between "still learning" and "plateau": slow). Both fade (fade_t8 0.03 / 0.05) while both beat the shrunken
  copy at every horizon (0.56-0.80x). Post hoc, the A/B's models (--steps 0, 40 held-out and 40 training clips,
  4 samples each): ctrl train/held-out t1 1.09, latent energy 0.93-1.09, ensemble spread <= 0.06; cap 1.08,
  energy 0.90 (t1) -> 0.53 (t8), spread <= 0.072. Neither memorises; both nearly ignore their noise input.
  E5b, readings fixed 2027-01-01 ~01:55 UTC (the commit that adds this text), before any E5b run and before any
  E5 result was read: of ES's log only its step-0 line (the untrained model) had been seen. Why: the toys show the
  whole-frame energy score losing its sensitivity to structure at E5's frame size. Candidates: multi-scale CRPS
  (multiscale_crps, scales 1, 2, 4, 8 on the 8x8 latents) and one noise vector per frame shared by all tokens.
  Arms (same data, seed and schedule as ES: --steps 6000 --pace 1.667e-4 --horizon 8 --grid_every 1000 --beta1 0
  --ens 4 --train_eval 40 --save): MS (--loss mscrps), MSG (--loss mscrps --noise_share frame), ESG (--loss energy
  --noise_share frame). $S/e5b/orch.sh starts them as slots free: TW (~04:30), F2 (~05:05), ES (~05:40); ~4 h
  each. F1 is slower than planned: 500 steps per ~92 min, so it ends ~11:45 (F2 ~05:05).
  New metric hold_scale_energy (no random draw): per horizon, E[pool_k(pred)^2] / E[pool_k(real)^2] for
  k = 1, 2, 4, 8 (k = 1 is hold_energy). D5 = max over k of |ln(ratio)| at t4 (0 = right energy at every scale).
  At 6000 all four arms (ES, MS, ESG, MSG) are scored the same way: a post-hoc evaluation of their --save files
  (--steps 0 --init_ckpt, with the arm's --noise_share, same clips); in-run values track 2000 and 4000.
  Readings at 6000, per arm: R1-R4 and R1b exactly as E5 (TW the MSE reference); R5 structure: hold_scale_energy
  at t4 within 0.67-1.5 at all four scales. Verdict per arm as E5's; R5 reported beside it.
  Factor effects (D5): the loss (multi-scale CRPS) improves structure if D5(MS) < 0.75 D5(ES) and D5(MSG) <
  0.75 D5(ESG), with R4 counts (clips with strokes) not lower; worsens if both > 1.33x; otherwise no clear
  effect. The noise (shared) likewise with ESG vs ES and MSG vs MS.
  E5 addition (same time; E5's readings and verdict rule unchanged): R5 and D5 for ES and TW, post hoc at 6000,
  reported beside.
  Predictions: ES fails R5 (too little energy at coarse scales relative to scale 1: unstructured); D5(MS) <
  D5(ES); the noise effect uncertain (100-step smoke run of MSG, 40 clips, not evidence: frame-mean energy 2-3.5x
  real at scale 8, i.e. whole-frame shifts).
  Bench check: with default options the new bench reproduces det_c (40 clips, 100 steps, --ens 4 --train_eval 4)
  on every logged value; smoke runs of --loss mscrps --noise_share frame, --loss energy --noise_share frame and
  --init_ckpt of a --save file ran.
  User (~02:00) asked whether LeCun has used the energy score. Answered ~02:15 (evidence.md, corrected sources
  paragraph and "Why the whole-vector score misses structure"): no LeCun paper found; his group's JEPA world models
  (EB-JEPA, LeWorldModel) are deterministic, squared L2 + SIGReg; the energy score was used with JEPAs by
  ProSMIN (2023), Energy T-JEPA (unpublished) and Branch-JEPA (2026). Candidate new idea: the energy score is a
  mean CRPS over random 1-D projections, which are nearly Gaussian in high dimension (Diaconis & Freedman), so
  score chosen directions instead (local averages and differences: Haar CRPS). Toys: Haar 0.74-0.80 blob cosine
  vs multi-scale 0.65-0.79 and energy score 0.65-0.73 (2 samples); with 8 samples (seed 0) 0.81-0.83 for all.
  Planned E5c (not implemented yet; readings to be fixed before any E5c run): Haar CRPS on the latent frames
  (cocogoat.losses, tested; bench --loss haar) and 4 samples per context instead of 2 (bench --samples), as slots
  free after E5b (~09:00 on).
  RESTART 2027-01-01 ~02:51 UTC: every job died. F1 and F2 resumed from their resume.pt (dec/orch.sh, 02:53-02:54;
  F1 at step 1001, F2 at 2501). ES (reached step 1700) and TW (2300) had no checkpoint, so the bench gained
  --ckpt_every N / --stop_at S (resume checkpoint <out>.resume.pt: model, optimiser, random state, logged rows; a
  resume must match the training options). Check (40 clips, --loss mscrps --noise_share frame, --ens 2
  --train_eval 4 --horizon 8): stopped at 100 and resumed = uninterrupted on every logged value at steps 0, 100,
  200; a checkpoint with a changed --steps was refused. $S/e5r/orch.sh (replaces e5/orch.sh and e5b/orch.sh) restarted
  TW at 03:05:29 and ES at 03:07:29 from scratch with --ckpt_every 500 and starts MS, MSG, ESG as slots free (at
  most 4 heavy jobs, RSS under 10000 MiB before a launch; post-hoc evaluation of each --save file into
  $S/e5b/post_<arm>.json). The killed runs' outputs are in $S/e5/killed/: the restarted runs must reproduce their
  rows exactly (TW to step 2300, ES to 1700), which checks that saving checkpoints leaves the run unchanged.
  ETAs: F2 ~04:45, TW ~05:35, ES ~07:25, MS ~09:00, MSG ~09:50, ESG ~11:40, F1 ~12:30 (UTC).
  Seen by 04:31: the restarted TW and ES reproduce the killed runs' rows exactly (TW steps 0-2300, ES 0-1700;
  e5r/checks.log, last written 04:16), so saving checkpoints leaves a run unchanged. F2 ended at 04:31 (step
  4000; E3 reading below and in evidence.md: inconclusive); compat_check.sh started at 04:31 and passed at 04:44
  (e5r/compat.log): (a) A's configuration (--loss mscrps --noise_share frame, default --samples 2) reproduces its
  200-step run made before the E5c options exactly (steps 0, 100, 200; the energy branch shares the changed
  rollout code and its loss call is unchanged); (b) a checkpoint saved by the code before the change (step 100)
  resumes and reproduces the same rows; (c) a 20-step --loss haar --samples 3 run ends without error (it
  evaluates only at step 0, so its loss values were not read; HA's step-100 evaluation is the first). HOLD
  removed 04:44:04; MS started 04:44:11.
  E5c, readings fixed 2027-01-01 ~03:18 UTC (the commit that adds this text), before any E5c run. Seen so far:
  only in-run lines of the killed ES (to step 1700: latent energy 0.97-1.05, ensemble spread 0.25 at t1 and 0.80
  at t8, decoded brightness 0.22-0.62) and TW (to 2300: energy 0.22-0.72, brightness 0.02-0.32); no E5b output.
  Why: the toys suggest two more levers (evidence.md): score local differences too (Haar CRPS:
  cocogoat.losses.haar_crps, test test_haar_crps_sees_orientation_that_multiscale_crps_cannot, exact expected
  values; 3 mutations caught) and more samples per context. Bench options --loss haar and --samples M (default
  2; the default path must reproduce the bench before the change: e5r/compat_check.sh runs when F2 ends, and
  e5r/HOLD keeps new arms from starting until it passes).
  Arms (same data, seed and evaluations as E5b; --save, --ckpt_every 500): HA (--loss haar, 6000 steps, pace
  1.667e-4) and MS4 (--loss mscrps --samples 4, 3000 steps at pace 3.333e-4: the whole schedule with about MS's
  compute). e5r/orch.sh starts them after ESG (~09:00 on).
  Readings at each arm's last step: R1-R4 and R1b as E5 (TW at 6000 the reference); R5 and D5 post hoc (as
  E5b). Haar (HA vs MS): improves structure if D5(HA) < 0.75 D5(MS) and HA's R4 count is not lower; worsens if
  D5(HA) > 1.33 D5(MS); otherwise no clear effect. Samples (MS4 vs MS, equal compute): the same rule with MS4.
  $S/e5/readings.py e5c applies them (R4 counts as ARM=n arguments). Predictions: HA vs MS no clear effect (the
  toys' ranges overlap: blob cosine 0.74-0.80 vs 0.65-0.79); MS4 vs MS uncertain (the toys' gain from 8 samples
  was at equal steps, not equal compute).
  E5c HA RESULT (ended 12:58 with post hoc; readings.py e5c MS=3 HA=3, and HA=2): R1, R1b, R2 (amended), R3, R5
  pass; D5 0.122 (MS 0.191) -> D5 HA/MS 0.64. R4 = 3 by my count (clips 1, 3, 4; clip 4 a short horizontal bar near
  the real 4's foot, counted as MS's bar was; clip 2 a dot and a bar, left out as ES's was) -> "fixes fading
  (MSE-only setting)" and Haar vs MS "improves structure"; if clip 4 is not counted (R4 2): "restores energy with
  unstructured noise" and "no clear effect". Stroke F1 t4 0.28 in-run / 0.23 post hoc (MS 0.21, copy 0.19).
  New test test_task5_score_anchor_each_kind_calls_its_scoring_rule (score_anchor for energy / mscrps / haar, 32x32
  grid; 3 mutations caught).
  E5c MS4 RESULT (ended 13:19 with post hoc; readings.py e5c MS=3 HA=3 MS4=1): R4 1 of 4 (clip 3: a bar over a
  short vertical line; clips 1, 2, 4 dots / round blobs) -> "restores energy with unstructured noise"; R2 (amended)
  fails (1.22x / 1.15x TW's); energy score 1.03-1.07x MS's; samples vs MS: D5 0.95x -> no clear effect by the
  rule, worse on every other measure. wm_samples stays 2.
  E5c CONCLUSION: HA beats MS by the fixed rule on my R4 count (D5 0.64x, post hoc), but the in-run draw at 6000
  reverses it (0.211 vs 0.176); over the last 26 in-run evaluations (3500-6000) D5 HA/MS 0.92x (HA lower in 20 of
  26), t8 brightness 1.04 vs 0.84 (HA brighter in 23 of 26): HA at least as good on every measure, by a small
  margin. Consequence as fixed: suggested Task 5 value -> wm_score = "haar" ("mscrps" about as well supported).
  Updated: postmortem.md (root cause 10 bullets, run plan), notebooks/05 guide + notebook comment,
  task5_world_gan.py config comment; stage test runs one step with "haar". Notebook 06 unchanged (its optional
  third arm is MS; the user may already be running it).
  E5 RESULT (ES ended 07:03, its post-hoc evaluation 07:05; evidence.md "E5"): fails. R1 fails at t4 and t8
  (decoded brightness 0.71 / 0.48 / 0.35); R1b passes (0.98 / 1.02 / 1.01); R2 fails (ensemble-mean MSE 1.28x /
  1.29x TW's); R3 passes (energy score 0.76-0.78x TW's at every horizon); R4 1 of 4 clips (2 if clip 2's short
  bar counts: dots and one stroke fragment at t4, no recognisable digit); R5 post hoc passes (1.00 / 0.86 / 0.88
  / 1.26, D5 0.227; TW fails, D5 0.673). TW = M0 bit for bit at all 61 evaluations; no memorisation (0.98 both).
  Not ported. For E5b's factor rule ES's R4 count is 1; where ES = 2 would change a verdict, report both. ESG
  started 07:05:39 (MS at step 3500, MSG 2800 at 07:10).
  CORRECTION ~07:40 UTC (user asked whether MSE beat ES): R2's 1.15x threshold is below the 1.25x that a perfect
  4-member ensemble scores (truth and members exchangeable: ensemble-mean MSE = (1 + 1/K) x the conditional
  mean's). Corrected for ensemble size (ens_mean_wm - ens_spread / 4), ES is 1.02-1.06x TW's at t1..t8; its
  spread is 0.96-1.03x TW's MSE (nearly calibrated). E5's verdict unchanged (R1 fails).
  R2 AMENDED for E5b and E5c, ~07:40 UTC, before any E5b or E5c result was read (only their step counts had been
  seen): R2 now reads the corrected mean, (ens_mean_wm - ens_spread / 4) <= 1.15x TW's ens_mean_wm at t1 and t4,
  and the original R2 is reported beside it ($S/e5/readings.py prints both and uses the amended one in the
  verdicts). Everything else in E5b/E5c unchanged.
  UNDER-TRAINING (~07:35 UTC; evidence.md "E5", bench/shift_ref.py): the bench's dynamics are deterministic
  (constant speed, elastic bounces); true future frames shifted 1 px score latent MSE 0.062-0.069, 2 px 0.20-0.22
  at every horizon; TW scores 0.195 / 0.557 / 0.716 at t1 / t4 / t8, does not memorise, and was still improving
  when its lr reached the floor (cosine 2e-4 -> 5e-5 over the 6000 steps). ES learned nearly the same mean. So the
  world model looks under-trained on this bench whichever loss; the loss only sets how the rest is shown. Proposed
  E6 (readings to be fixed before any run): can it learn the dynamics? O16 (MSE on 16 training clips, 3000 steps:
  can it fit them, toward the 1-px figure?), LR5 (full data, lr x5, 6000 steps: lr-limited?), L3 (full data,
  18000 steps at a third of the pace: step-limited?). MSE costs ~1.3 s per step on 1 thread: ~1.1 h, ~2.2 h,
  ~6.5 h. LR5 needs a new bench option (--lr_mult) and a check that the default path is unchanged. Asked the user
  (~07:45) whether E6 goes ahead of E5c.
  E6 READINGS, fixed 2027-01-01 ~09:38 UTC (commit 6b1f156) before any E6 run (L3 dropped: notebook 06's 30000-step GPU arm tests
  steps; MSE loss and TW's options otherwise; read at each run's final evaluation):
    O16 (--train_clips 16 --train_eval 16 --steps 3000 --pace 3.333e-4: lr and beta2 schedules over its 3000
    steps): single-sample MSE on its 16 training clips at t1 and t4. Fits if <= 0.10 at both (true frames
    shifted 1 px: 0.062-0.069; copy on TW's 40 training clips 0.40 / 1.18); does not fit if t4 >= 0.36 (0.8x
    TW's training-clip MSE at t4 at step 6000, 0.447); otherwise partial. Fits -> this model can learn the motion
    of a few clips, so the full-data shortfall is data, steps or generalisation (the GPU runs test steps). Does
    not fit -> an optimisation or architecture limit comes first (candidates: lr, context and conditioning noise,
    time positions), before more GPU time. Partial -> both.
    LR5 (--lr_mult 5: lr 1e-3 -> 2.5e-4; 6000 steps at TW's pace): held-out single-sample MSE at t1 and t4 against
    TW's at step 6000 (0.195 / 0.557). lr-limited if <= 0.8x at both; too high if any logged value is non-finite
    or >= 1.1x at t1 or t4; otherwise no clear effect. Reported beside: train / held-out at t4 (TW 0.80), fade,
    stroke F1.
  Bench change: --lr_mult (default 1: the new lines are skipped). Check before any E6 run: TW's options stopped
  at step 200 must reproduce TW.json at steps 0 / 100 / 200, plus a 1-step lr x5 smoke ($S/e5r/compat_lr/run.sh).
  Memory: MS4 holds ~3.7 GiB (4 samples), and F1 / F3, MS4, HA and ESG total ~11.4 GiB of 13.35: the check runs
  after ESG and its post-hoc evaluation end (~11:00); O16 then starts when RSS < 10000 MiB with no HOLD and F3 not
  pending; LR5 when another slot frees.
  E6 CHECK PASSED 11:20 UTC: TW's options with --lr_mult left at 1, stopped at step 200, reproduced TW.json's rows
  at steps 0 / 100 / 200 (every key but "sec": "mismatches []"); the 1-step smoke with --lr_mult 5 printed "lr
  schedule 0.001 -> 0.00025" and ended rc 0. O16 started 11:20 (pid 20243; 3000 steps, ~2-2.5 h with 4 heavy
  jobs); LR5 starts when the next slot frees (HA ends ~13:35). Outputs $S/e6/<name>.json / .txt / .pt.
  O16 RESULT (ended 12:25 UTC): training-clip single-sample MSE at step 3000 t1 0.176, t4 0.318 -> PARTIAL
  (consequence as fixed: both). Still falling at the end (t4 0.388 at 2000); training-clip brightness 0.53 /
  0.28 / 0.23 (fades even on its own clips); held-out MSE rises throughout (memorising 16 clips, expected).
  evidence.md "E6". LR5 started 12:25 (pid 23616; e6.sh took the slot O16 freed), ~4-4.5 h -> ~16:45-17:00.
  E6 FOLLOW-UP O16L5, readings fixed 2027-01-01 ~12:29 UTC before it starts (seen by then: O16's result above;
  LR5 below step 500): O16's exact options with --lr_mult 5 (lr 1e-3 -> 2.5e-4 over its 3000 steps; same clips,
  seed and random draws: the lr does not touch the random stream). At step 3000, training-clip single-sample MSE
  at t1 and t4: (a) as O16: fits if <= 0.10 at both; does not fit if t4 >= 0.36; otherwise partial. (b) against
  O16 (0.176 / 0.318): lr-limited on 16 clips if <= 0.8x at both (<= 0.141 and <= 0.254); too high if any logged
  value is non-finite or >= 1.1x O16's at t1 or t4; otherwise no clear effect. Consequences: fits -> this model
  can learn the motion of 16 clips and the default lr is too low for it here (LR5 says whether that carries to
  the full data); lr-limited but partial -> the lr is one limit, not the only one (left: steps, motion of 2-4 px
  against the 8 px latent cell, context and conditioning noise, time positions); no clear effect -> the lr is
  not what stops it fitting 16 clips. Prediction: lr-limited, still partial (t1 > 0.10); risk of instability at
  1e-3 with Adam beta1 0. Launcher $S/e6/e6b.sh: starts when fewer than 4 heavy jobs run (HA ends ~13:35), RSS
  < 10000 MiB, no e5r/HOLD; outputs $S/e6/O16L5.json / .txt / .pt; ~70 min.
  O16L5 RESULT (ended 14:06 UTC): training-clip MSE at 3000 t1 0.025, t4 0.030 -> FITS and LR-LIMITED (0.14x /
  0.094x O16's; nothing non-finite). Below the 1 px shift (0.062-0.069); training-clip brightness 0.96-1.01.
  Consequence as fixed: the model can learn 16 clips' motion; the default lr is too low here. Held-out worse
  than copy from step 1000 (memorising, expected). Prediction wrong on "partial". Recorded: evidence.md "E6",
  postmortem.md root cause 10 (E6 bullet, LR5 marked running). LR5 at step 4100 at 14:06 (information only:
  held-out 0.148 / 0.437 at 4000, TW at 4000 0.202 / 0.570); readings at 6000 (~16:45-17:00).
  E6 HA5, readings fixed 2027-01-01 ~14:09 UTC (the commit that adds this text), before it starts. Seen by then:
  O16L5's result; HA's and MS4's results; LR5's in-run rows to step ~4100 (held-out single-sample MSE 0.148 /
  0.437 at 4000; stroke F1 at t4 0.34 / 0.33 at 3500 / 4000, copy 0.19). Why: the suggested Task 5 anchor is
  "haar" and O16L5 shows the default lr is too low here; if LR5 also passes, the combination is what Task 5 would
  run, so test it on the bench first. Run: HA's exact options (--loss haar, 6000 steps, pace 1.667e-4, --ens 4,
  --train_eval 40, --save) with --lr_mult 5; then its post-hoc evaluation (post_HA5.json, as the E5 arms).
  Launcher $S/e6/e6c.sh; outputs $S/e6/HA5.json / .txt / .pt, post_HA5.json. ~3-4 h.
  Readings at step 6000, against HA at step 6000:
    H1 (learning): corrected 4-sample-mean latent MSE (ens_mean - spread / 4) at t1 and t4 against HA's (0.211 /
    0.595): the lr helps the Haar model if <= 0.8x at both (<= 0.169 and <= 0.476); too high if any logged value
    is non-finite or >= 1.1x HA's at t1 or t4; otherwise no clear effect.
    H2 (strokes in place): stroke F1 at t4, in the run's evaluation and post hoc, against HA's (0.276 and 0.226):
    better placed if both are >= 0.05 higher; worse if both are >= 0.05 lower; otherwise no clear difference.
    Reported beside (no thresholds): R1 fade, R1b energy, energy score against TW and HA, R4 (my visual count on
    HA5_rollout_06000.png, rows 2-3, column 8), D5 post hoc and its mean over the last 26 in-run evaluations (HA
    0.171), train / held-out single-sample MSE at t4, LR5 beside it.
  Consequences: LR5 lr-limited and H1 helps -> port an opt-in world-model lr multiplier to Task 5 (default 1:
  the current schedule bit for bit, with a test), suggested with wm_score = "haar" for a Colab A/B (untested
  with the critics); LR5 lr-limited and H1 no clear effect -> the multiplier only for the MSE anchor; LR5 not
  lr-limited -> no port (HA5 reported as information); H1 too high -> not with "haar".
  Prediction: H1 helps (LR5's held-out MSE at step 4000 is 0.73x / 0.77x TW's at the same step); H2 uncertain.
  LR5 RESULT (ended 14:47 UTC): held-out single-sample MSE at 6000 t1 0.142 (0.73x TW's), t4 0.458 (0.822x) ->
  NO CLEAR EFFECT (lr-limited needed <= 0.8x at both); t8 1.11x. Beside: train / held-out t4 0.39 (TW 0.80),
  brightness 0.67 / 0.46 / 0.38, stroke F1 t4 0.38 (copy 0.19), held-out t4 lowest at 3100 (0.429) then rising.
  Consequence as fixed in E6 HA5: no world-model lr port; HA5 (running, ends ~17:30-18:00) is information only.
  HA5 RESULT (ended 18:39 UTC, post hoc 18:40; $S/e6/ha5_read.py): H1 corrected mean t1 0.165 / t4 0.479 (0.78x /
  0.81x HA's) -> NO CLEAR EFFECT (t4 misses <= 0.8x by 0.003); H2 stroke F1 t4 0.342 in-run (+0.066) / 0.369 post
  hoc (+0.143) -> BETTER PLACED. Beside: brightness 0.86 / 0.86 / 1.02 (post hoc 0.93 / 1.09 / 1.01), energy score
  0.88-0.98x HA's, D5 0.027 post hoc (HA 0.122), training / held-out t4 0.84 (LR5 0.39), R4: fragments near the
  true places in 3 of 4 clips, no whole digit ($S/e6/ha5_t4_compare.png). Information only, as fixed. Recorded:
  evidence.md (E6, after LR5), postmortem.md (root cause 10, E6 bullet).
  Recorded: evidence.md "E6", postmortem.md (root cause 10 E6 bullet, summary table).
  FULL TEST SUITE ~14:49 UTC caught test_notebooks_are_what_their_generator_writes failing since d115043 (09:31):
  the wm_score comment was added to notebooks/05_task5_world_gan_1024.ipynb but not to tools/make_notebooks.py
  (the notebooks' source). Fixed in the generator (the "haar" wording); the test passes. Lesson: after editing a
  notebook, run the notebook test (or the full suite), not only the task's tests.
  FULL SUITE after the fix (ended 14:55 UTC): 99 passed in 308 s (warnings only: torchvision's "pretrained"
  deprecation in the LPIPS test, and fid.py's KID dividing by m (m - 1), which is 0 when a smoke test scores a
  single sample: m = min(subset, reals, fakes) = 1 gives NaN KID there; real evaluations score thousands).
  E6 D4, readings fixed 2027-01-01 ~16:52 UTC (the commit that adds this text), before it starts. Seen by then:
  LR5's result; HA5's in-run rows to step 3400 (information only). Why: LR5 fits its 360 training clips far
  better than new ones (training / held-out MSE at t4 0.39, TW 0.80) and its held-out t4 error was lowest at step
  3100, then rose: at 5x the lr the bench may be limited by its data. Task 5 trains on 950 clips of 72 frames,
  7.9x the bench's 360 x 24 (both also on mirror images). Run: LR5's exact options (--loss mse, --lr_mult 5, 6000 steps,
  pace 1.667e-4, --ens 4, --train_eval 40, --save) with --train_clips 1440 --emb_ref_train 360. Bench change
  (t5_rehearsal.make_data ref_train, t5_mse_only --emb_ref_train, default 0 = as before): the clip embeddings are
  centred on the clips a 360-clip run has, so the first 360 training clips, the 40 held-out clips and the
  conditioning vectors of both are LR5's bit for bit (checked, $S/e6/d4check/check.py: frames and vectors equal;
  the default gives the same data as before; without the option the held-out vectors would move by up to 0.008,
  cosine >= 0.998); TW's options still reproduce TW.json's rows at steps 0 / 100 / 200 and the last check's
  (compat_lr) exactly, every key but sec ($S/e6/compat_d4: COMPAT PASS, so notebook 06's bench is unchanged).
  The one change is 1080 more training clips (and the batches drawn from them). Then post-hoc
  evaluations of D4 and LR5 (a second draw each). Launcher $S/e6/e6d.sh; outputs $S/e6/D4.json / .txt / .pt,
  post_D4.json, post_LR5.json. ~2.5-3 h.
  Reading at step 6000, against LR5 at step 6000 (the runs' own evaluations, as LR5's reading was):
    G1 (generalisation): held-out single-sample latent MSE at t1 and t4 against LR5's (0.142 / 0.458): more clips
    help if <= 0.90x at both (<= 0.128 and <= 0.412); hurt if any logged value is non-finite or >= 1.10x at t1 or
    t4; otherwise no clear effect.
    Reported beside (no thresholds): training / held-out MSE at t4 (LR5 0.39: the memorisation the reading is
    about), t8 against LR5's and TW's, the held-out t4 minimum and its step (LR5 0.429 at 3100), the averages over
    steps 3500-6000 (LR5 0.144 / 0.452), brightness (LR5 0.67 / 0.46 / 0.38), stroke F1 (LR5 0.76 / 0.38 / 0.19),
    energy score against LR5's and TW's, the post-hoc draws of D4 and LR5, the t4 frames.
  Consequences: G1 helps -> at 5x the lr the bench's world model is limited by its 360 clips and generalises
  better with more: port an opt-in world-model lr multiplier to Task 5 (default 1.0: the current schedule bit for
  bit, with a test), suggested for a Colab A/B (untested with the critics). No clear effect or hurts -> 4x the
  clips is not what limits it at this lr: no port; root cause 10 stays open, with this result recorded.
  Prediction: t4 improves (the minimum at 3100 and the rise after it are the memorisation signature); t1
  uncertain (LR5's t1 stayed flat from ~3000, lowest 0.1395 at 5400), so G1 as a whole is uncertain.
  D4 RESULT (ended 19:51 UTC, post hoc 19:53; $S/e6/D4.json, post_D4.json): held-out single-sample latent MSE at step
  6000 t1 0.114 (0.81x LR5's 0.142), t4 0.313 (0.68x LR5's 0.458); every logged value finite -> MORE CLIPS HELP (G1:
  <= 0.128 and <= 0.412). Prediction: t4 improves (right); t1 uncertain (it passed too). Beside, as fixed: training /
  held-out MSE at t4 0.94 (LR5 0.39, TW 0.80): no memorisation; t8 0.529 (0.66x LR5's 0.798, 0.74x TW's 0.716);
  held-out t4 lowest at step 5600 (0.304; LR5 0.429 at 3100), still falling; averages over steps 3500-6000 0.120 /
  0.327 (LR5 0.144 / 0.452); brightness 0.63 / 0.27 / 0.16 of the real frames at t1 / t4 / t8 (LR5 0.67 / 0.46 / 0.38,
  TW 0.41 / 0.06 / 0.03): dimmer than LR5 beyond t1; stroke F1 0.79 / 0.32 / 0.16 (LR5 0.76 / 0.38 / 0.19, copying the
  last frame 0.62 / 0.19 / 0.10), ink 0.61 / 0.22 / 0.10 of the real frames' (LR5 0.65 / 0.42 / 0.34); latent energy
  0.87 / 0.72 / 0.63 (LR5 0.88 / 0.78 / 0.72); energy score 0.89 / 0.82 / 0.82x LR5's at t1 / t4 / t8, 0.78 / 0.76 /
  0.87x TW's. Post hoc (a second draw): t1 / t4 / t8 0.1145 / 0.3107 / 0.526 (LR5 0.1419 / 0.4587 / 0.796), brightness
  0.64 / 0.28 / 0.16, stroke F1 0.79 / 0.33 / 0.15 (LR5 0.76 / 0.37 / 0.19). The t4 frames (e6/D4_rollout_06000.png
  against LR5_rollout_06000.png), looked at, not a reading: both faint; LR5 keeps a green stroke in clip 1 to t8, D4
  does not; D4 keeps clip 3's yellow digit longer, as a blob in its place. What it means (not a reading): at 5x the
  lr, 4x the clips remove the memorisation and cut the held-out error by a third at t4 and t8; the mean prediction is
  better and its decoded frames dimmer (MSE averages what it cannot tell apart; E5's loss question stands apart). D4
  does not separate the lr from the data at 1440 clips: the default lr was not run on them (D1 below).
  PORT DONE (the commit that adds this text): Task5Config.wm_lr_mult (default 1.0: opt_G stays one group, as before;
  otherwise G_wm's parameters in a second Adam group at wm_lr_mult x the stage's lr at every step, logged wm_lr; G_img
  and the critics keep the stage's lr; a value <= 0 is refused). Test
  test_task5_world_model_lr_multiplier_scales_only_the_world_models_updates (default: one group, no wm_lr; x3: two
  groups with the lr ratio 3, logged wm_lr = 3 x lr, from the same start G_img's first update unchanged and G_wm's 3x
  the default's). Also fixed: load_compatible (cocogoat/tasks/common.py, every task's resume) loaded the models before
  finding that an optimizer's groups had changed, so the fresh start it announced kept the checkpoint's weights beside
  new optimizers; _fits now makes the optimizer's two load checks (group count, parameters per group) before anything
  loads (test_a_checkpoint_whose_optimizer_groups_differ_is_archived_before_any_model_loads). Notebook 05: the option
  in cell 5's comments and in its guide; postmortem.md (Task 5 root cause 10, the Colab advice).
  FULL SUITE (ended 20:10 UTC, OMP_NUM_THREADS=1, beside F3 and F4): 108 passed in 283 s (warnings only: the
  known ones); test_core's notebook check passed again after notebook 05 was regenerated.
  E6 D1, readings fixed 2027-01-01 ~20:25 UTC (the commit that adds this text), before it starts. Seen by then: D4's
  result (above). Why: D4 changed only the clip count (both at 5x the lr), so it does not show whether the 5x rate
  still matters with 1440 clips, which decides whether a Colab A/B of wm_lr_mult is worth GPU time. Run: D4's exact
  options without --lr_mult 5 (the default rate, cosine 2e-4 -> 5e-5: TW's options with --train_clips 1440
  --emb_ref_train 360; the same training clips, held-out clips and conditioning vectors as D4), 6000 steps, then a
  post-hoc draw. Launcher $S/e6/e6e.sh; outputs $S/e6/D1.json / .txt / .pt, post_D1.json. ~2.6-3 h.
    Reading at step 6000 (the runs' own evaluations), D4 against D1: L1 (the rate with 1440 clips): held-out
    single-sample latent MSE at t1 and t4: the 5x rate helps if D4's <= 0.90x D1's at both (D1 >= 0.127 and >= 0.348);
    hurts if D4's >= 1.10x D1's at t1 or t4; otherwise no clear difference. Reported beside (no thresholds): D1
    against TW (the default rate on 360 clips): t1 / t4 / t8 and training / held-out at t4; brightness, stroke F1 and
    energy score of D1 against D4; the held-out t4 minimum and its step; the post-hoc draws.
  Consequences: helps -> the Colab A/B of wm_lr_mult = 5.0 against 1.0 stays suggested (the rate, beside the data,
  explains D4). No clear difference or hurts -> with enough clips the default rate learns as well here: the option
  stays in the code (opt-in, default 1.0) and the A/B is not suggested (Task 5 has about twice D4's frames: 950 clips
  of 72 frames). Prediction: helps at both (at the default rate the bench under-fits rather than memorises: TW's
  training / held-out ratio 0.80; more clips should help it less than they helped LR5).
  D1 RESULT (ended 23:02 UTC after one resume from its step-1000 checkpoint, exact in this bench; post hoc 23:04;
  $S/e6/D1.json, post_D1.json): held-out single-sample latent MSE at step 6000, D4 against D1: t1 0.114 against
  0.181 (0.63x), t4 0.313 against 0.499 (0.63x); every logged value finite -> THE 5x RATE HELPS (L1: <= 0.90x at
  both; D1 >= 0.127 and >= 0.348). Prediction: helps at both (right). t8 0.529 against 0.688 (0.77x). Beside, as
  fixed: D1 against TW (the default rate on 360 clips) t1 / t4 / t8 0.181 / 0.499 / 0.688 against 0.195 / 0.557 /
  0.716 (0.93 / 0.90 / 0.96x: at the default rate 4x the clips moved the held-out error 4-10%, at 5x the rate
  19-34%, D4 against LR5); training / held-out at t4 0.92 (TW 0.80, D4 0.94); training MSE at t4 0.457 (D4 0.293):
  at the default rate it fits its own training clips worse, so it under-fits rather than memorises. Against D4:
  brightness 0.45 / 0.06 / 0.03 of the real frames at t1 / t4 / t8 (D4 0.63 / 0.27 / 0.16, TW 0.41 / 0.06 /
  0.03); stroke F1 0.54 / 0.02 / 0.00 (D4 0.79 / 0.32 / 0.16; copying the last frame 0.62 / 0.19 / 0.10); ink
  0.38 / 0.01 / 0.00 of the real frames' (D4 0.61 / 0.22 / 0.10); latent energy 0.78 / 0.51 / 0.35 (D4 0.87 /
  0.72 / 0.63); energy score D4 0.81 / 0.80 / 0.88x D1's (D1 0.96 / 0.95 / 0.99x TW's). Held-out t4 lowest at the
  last step (0.499 at 6000; 0.547 at 3500, 0.519 at 5000: still falling slowly; D4 0.304 at 5600); averages over
  steps 3500-6000 0.188 / 0.525 (D4 0.120 / 0.327). Post hoc (a second draw): t1 / t4 / t8 0.1791 / 0.4967 /
  0.6865 (D4 0.1145 / 0.3107 / 0.526: 0.64 / 0.63 / 0.77x); brightness 0.46 / 0.06 / 0.02, stroke F1 0.54 / 0.05 /
  0.00. The rollouts (e6/D1_rollout_06000.png against D4_rollout_06000.png), looked at, not a reading: D1's
  predicted frames are blank from about the fifth frame in clips 1, 2 and 4, D4's keep faint strokes longer; clip
  3's yellow blob is gone by about frame 8 in D1 and stays to the last frame in D4. Consequence as fixed: the
  Colab A/B of wm_lr_mult = 5.0 against 1.0 stays suggested (postmortem.md, evidence.md, notebook 05's guide and
  cell 5 say so). What it means (not a reading): at the default rate the bench is limited by optimisation, not by
  its data; untested: the rate with the critics, at Task 5's frame count, and at 5x longer schedules, where the
  default rate might catch up.
  GPU A/B (user ~07:50: "I think ES was doing better than TW there... we'd need to do it in Colab, at least using
  a Tesla T4 GPU"; asked for a notebook, supersedes the E6 question): notebooks/06_world_model_loss_ab.ipynb (+
  .md). TW and ES at 6000 steps (the CPU schedule) and 30000 (5x longer), same bench with --device cuda, same VAE
  file (sent to the user as wm_bench_vae.pt, md5 d5dfdbe52ed852b6f3b80f91fb28cd3d) or one trained on the GPU.
  Bench changes: --device (default cpu: TW's options reproduce TW.json's rows at steps 0/100/200 exactly, every
  key but sec, $S/e5r/compat_dev: COMPAT PASS), CUDA random state in resume checkpoints; stroke F1 logged
  (ink_f1, ink_ratio, copy_ink_f1; cocogoat.metrics.video.stroke_f1, unit-tested; old keys unchanged with it, COMPAT PASS:
  $S/e5r/compat_ink). Device audit ($S/e5r/audit): every tensor made without a device in a short CPU run is module
  construction (moved to the device after), the CPU-only ResNet-18 features or the PNG writer; none in the loop.
  READINGS FOR THE GPU A/B, fixed ~07:55 UTC before any GPU run (bench/wm_ab_report.py prints them), from each
  finished run's final evaluation (40 held-out clips), ES against TW at the same schedule:
    C1 ES's energy score lower at every horizon t1-t8;
    C2 stroke F1 at t4 (ES - TW) >= +0.05 favours ES, <= -0.05 favours TW, otherwise a tie;
    C3 ES's corrected mean (ens_mean_wm - ens_spread / 4) <= 1.15x TW's ens_mean_wm at t1 and t4;
    C4 each arm: decoded brightness / real >= 0.7 at t1, t4, t8;  C5 each arm: train / held-out MSE t1 >= 0.8.
    Verdict: ES better if C1, C2 favours ES and C3; TW better if C2 favours TW or C3 fails; else no clear winner.
    Longer training helps an arm if its 30000-step single-sample MSE <= 0.8x its 6000-step one at t1 and t4.
    With the CPU VAE file the report also shows the 6000-step GPU runs beside the CPU runs (a port check only).
  References for stroke F1 on the held-out clips (bench/shift_ref.py, decoded frames vs decoded true frames):
  copy last frame 0.62 / 0.19 / 0.10 at t1 / t4 / t8; true frames shifted 1 px 0.966-0.975, 2 px
  0.79-0.83. E5's final CPU models (post-hoc, information only): stroke F1 t1 / t4 / t8 TW 0.49 / 0.04 /
  0.01, ES 0.50 / 0.21 / 0.09, copy 0.62 / 0.19 / 0.10 (evidence.md, end of "E5").
  OOM at 07:47 (my error): with the four experiments running (~10 GiB) I started the stroke check, two device
  audits and shift_ref together; the kernel killed F1 (3.3 GiB). dec/orch.sh restarted it from its step-2500
  checkpoint at 07:49 (resume restores G, EMA, critics, optimisers, decoder and the random state; aug_p and lr are
  schedule-based), so F1's result is unchanged but ~1 h later (step 4000 ~11:40). Rule from now: one extra
  process at a time while the four experiments run.
  E5b MS RESULT (MS ended ~08:50 UTC, post hoc 08:50; evidence.md "E5b"; $S/e5/readings.py e5b ES=1 MS=3):
  fixes fading (MSE-only setting) by the fixed rule. R1 1.18 / 0.96 / 0.72; R1b 1.01 / 1.05 / 1.00; R2 amended
  1.13x / 1.06x (as first fixed 1.40x / 1.33x); R3 0.77-0.81x TW's energy score; R4 3 of 4 (my visual count:
  clips 1, 3, 4 strokes, clip 2 dots; only clip 1 a whole digit, misplaced); R5 passes, D5 0.191. Loss factor
  on D5 already "no clear effect" (MS/ES 0.84x). Stroke F1 (information): 0.52 / 0.21 / 0.12, ink ratio 1.10 /
  1.00 / 0.73: as much ink as the real frames, but at t4 no better placed than ES's or the copy's (0.21 / 0.19).
  HA (E5c) took MS's slot at 08:50 (with the current bench: device and stroke F1 included).
  E5b MSG RESULT (ended 09:23, post hoc 09:23; readings.py e5b ES=1 MS=3 MSG=1): restores energy with
  unstructured noise. R1 1.02 / 1.12 / 1.19; R2 amended fails at t1 (1.21x; t4 1.15x); R3 passes (0.80-0.89x TW,
  1.03-1.10x MS); R4 1 (2 if clip 4's smear counts: same verdict); R5 fails (pool 8: 1.67), D5 0.511; spread
  0.68-0.80x its error. Stroke F1 0.43 / 0.16 / 0.10. Noise factor: MSG/MS 2.68x; ESG (~11:00) decides. MS4
  took MSG's slot at 09:23 (current bench). MS stays the recommended wm_score value.
  E5b ESG RESULT (ended 11:09, post hoc 11:12; readings.py e5b ES=1 MS=3 MSG=1 ESG=1, and ESG=2: same):
  restores energy with unstructured noise. R1 1.18 / 0.94 / 0.74 in-run (post-hoc draw 1.06 / 0.57 / 0.63: would
  fail; information only); R1b 1.01 / 1.03 / 1.06; R2 amended 1.09x / 1.04x; R3 0.78-0.80x TW; R4 1 (clip 4 a
  diagonal stroke; 2 if clip 1's scattered dots count); R5 fails worst of all arms (pool 8: 17.3), D5 2.853.
  FACTORS (E5b, final): loss no clear effect (MS/ES 0.84, MSG/ESG 0.18); noise (shared per frame) worsens
  structure (ESG/ES 12.5, MSG/MS 2.68). Task 5 draws noise per token already (world.py forward): no change.
  Brightness differs between in-run and post-hoc draws by up to 0.33-0.36 for the shared-noise arms (TW 0.002,
  ES 0.06, MS 0.17); R1b within 0.035 for all. Recorded in evidence.md ("ESG", factor effects, stability) and
  postmortem.md (Task 5 root cause 10, "Tried, worse"). E5b complete.
  Consequence (E5's rule; E5b's verdicts are "as E5's"): an opt-in two-sample score anchor for Task 5's
  world-GAN stage (Task5Config.wm_score, default "mse" = the current loss bit for bit), untested with the
  critics, recommended for a Colab A/B; MS's loss (mscrps) as the recommended value unless MSG/HA/MS4 beat it
  by their fixed rules. Notebook 06 gets MS as an optional arm (off by default), read against TW with C1-C5
  unchanged.
  PORT DONE (d115043, pushed 09:31 UTC): Task5Config.wm_score ("mse" default | "energy" | "mscrps" | "haar")
  and wm_samples (2); score_anchor / score_scales in task5_world_gan.py (pooling: every power of two dividing the
  latent grid: 1-8 on the smoke config's 8x8, as on the bench). The critics see the first sample; wm_adv_cap's
  reference = mse_weight x the score's rollout term; ValueError for an unknown value or wm_samples < 2. Test
  test_task5_score_anchor_scores_several_rollouts_per_context (red first, then green; 363 s). Default path bit
  for bit: $S/e5r/port/compat.py runs the pre-change module (git HEAD copy, $S/e5r/port/task5_old.py) and the
  new one for 3 smoke steps with the stage's clock frozen (its schedules read wall time; frozen at progress 0:
  lr 2e-4, mse_w 1, ot_w 0.1, so the anchor and OT terms were active) -> identical training rows and E_img /
  E_wm weights. A first run with the real clock differed in lr / mse_w / ot_w / g_loss and the weights; freezing
  the clock removed every difference. Docs: postmortem Task 5 root cause 10 "Fix (opt-in)", run plan step 3
  (OVERRIDE '{"wm_score": "mscrps"}'; add "batch": 16 if memory runs out; second arm in a new folder with
  copied vae/ and sr/), notebook 05 settings comment and guide paragraph.
  READINGS MS AGAINST ES ON THE GPU, fixed ~09:00 UTC before any GPU run of MS (wm_ab_report.compare_pair):
  E1 stroke F1 at t4, a difference >= 0.05 favours the higher; E2 a run's energy score is "not worse" if <= 1.05x
  the other's at every horizon. Better: E1 favours it and its energy score is not worse; on an E1 tie, the run
  holding C4 while the other fails it; otherwise no clear winner. Dry run of the report on the CPU models' post-hoc
  evaluations (a test of the code, not a reading: CPU, 6000 steps): ES and MS each beat TW (C2 +0.17), MS beats
  ES on the tie-break (E1 +0.004; only MS holds C4).

## Decoder experiments (user back ~19:20 UTC; decoder = main image-quality bottleneck, user ~19:45)
User's side conversation ("VAE crop explanation") asked: (1) what Task 3's critics see as real and whether they
ever used real pixels; (2a) decoder fine-tuning (frozen encoder + reconstruction anchor) with a real-pixel
critic; (2b) GRN (ConvNeXt V2) in the VAE; (2c) a lower KL weight. Then: "addressing the decoder will be
mandatory"; encoder + a parallel embedding model for control; world model: memory expected to be the issue,
absolute time positions, relative positions / JEPA as future options.
Answered without CPU:
- (1) Task 3: image critic = decoded fakes vs decoded *posterior samples* of real images; latent critic = fakes
  vs posterior samples. Decoded reals since the first Task 3 commit (4bfb0fa) and the design spec (f637ac6),
  both 2026-11-05, justified by a theory ("the D cannot win by spotting VAE blur"), never by a measured
  collapse; no later change. The 2022-23 code is a pixel-space GAN (4 discriminators, BCE), no VAE. The VAE
  stage's own critic does compare true pixels with reconstructions (RpGAN, VQGAN adaptive weight 0.1 from 35%).
- (2c) $S/klcheck/kl_check.py on V8_crop step 7000 (f8 bench VAE, kl 1e-3): posterior std = 2.4% of the latent
  spread; decoding a posterior sample instead of its mean costs 0.007 dB PSNR (19.661 vs 19.654) and 0.0006
  LPIPS; |grad beta*KL| / |grad L1+LPIPS| = 0.024 on the encoder (cosine -0.02). A lower KL weight cannot
  noticeably sharpen reconstructions at this setting: no arm run. Its effect on the latent space's regularity
  (downstream generation) is untested.
- World model (code read): Task 5's G_wm uses learned absolute time positions (pos_t, max_frames = T-1 = 7;
  generation slides a 7-frame window on trained positions) + EMA memory (decays 0.5/0.9/0.98). Opt-in, untested
  in Task 5: rope_time (rotary relative time positions) and an LTM (cross-attention to memory slots with
  log-spaced age buckets) in models/world.py + models/ltm.py.
Code (committed with this section): VAEConfig.grn / cocogoat.nn.GRN (test
test_grn_matches_convnext_v2_starts_as_identity_and_is_opt_in; 5 mutations caught); vae_bench --grn,
--freeze_encoder, --stop_at; lgan_bench --img_real pixels, --dec_ft (+ --dec_lr 2e-5, --dec_adv 0.1,
--dec_lpips 1.0; logs fd_rec / psnr_rec of the tuned decoder; smoke: fd_rec = fd_vae = 209.1 at step 0).
Experiments, criteria fixed ~19:58 UTC before any result (single seed each; differences under ~5% may be noise):
- E1, branches from V8_crop's step-7000 checkpoint (f8 bench VAE, resize, 32 px crops, 12000-step schedule),
  2000 more steps, evaluated at 8000 and 9000: C0 control (same recipe), C1 decoder-only (--freeze_encoder 1:
  encoder frozen and run without gradients, no KL), C2 --adv 0.5 (LDM's disc_weight; ours 0.1). Reading at
  9000: C1 keeps up if FD <= 1.05x and LPIPS <= 1.03x C0's; then recommend a decoder-only phase if its step is
  >= 20% cheaper (timed separately, interleaved); C1 worse -> the encoder still needs training -> longer full
  VAE stage instead. C2 helps if FD <= 0.95x C0's with LPIPS <= 1.03x (PSNR change reported); hurts if FD >=
  1.05x or LPIPS >= 1.03x; else no measurable difference. Predictions: C1 close to C0; C2 lower FD, slightly
  lower PSNR.
- E2, GRN from scratch: V8_crop's exact arguments (--reseed 1: same batches) + --grn 1, to step 7000, against
  V8_crop's log. Helps if at each of steps 5000, 6000, 7000 FD <= 0.95x and LPIPS <= 0.98x V8_crop's; hurts if
  FD >= 1.05x or LPIPS >= 1.02x at all three; else no measurable difference. Prediction: no measurable
  difference. Step cost measured separately.
- E3, decoder in the GAN stage (lgan_bench, f4 V0_s2000 VAE, L_hold's exact arguments, 4000-step schedule):
  F1 --img_real pixels --dec_ft 1; F2 --img_real pixels (frozen decoder: isolates the real-pixel critic).
  Compared with L_hold at step 4000 (or, if stopped early for time, at the last common evaluation >= 2000,
  said so). F1 helps if FD vs held-out real images <= 0.90x L_hold's AND fd_rec <= 1.10x fd_vae (209.1: the
  reconstructions did not drift); hurts if FD >= 1.10x L_hold's or the image critic shows the failure
  signature (gap and pair spread climbing while FD stalls); else inconclusive. F2: same FD rule. Predictions:
  F2 worse than L_hold (the critic can win on the decoder's signature); F1 unknown.
  F2 result (04:31): FD 1336.6 vs L_hold's 1250.7 at step 4000 (1.069x): inside 0.90x-1.10x; no failure
  signature (pair spread falls 0.965 -> 0.620, FD keeps falling) -> inconclusive. The image critic's gap climbs
  2.08 -> 2.82 while L_hold's falls 1.72 -> 1.11 (evidence.md, E3 table).
  F1 result (step 4000 logged 11:38 UTC, 2027-01-01): FD 1551.0 vs L_hold's 1250.7 (1.240x) -> HURTS by the
  fixed rule. fd_rec 155.4 (<= 1.10x 209.1: reconstructions improved, PSNR 23.52 dB); no failure signature (pair
  spread falls 0.994 -> 0.553, FD keeps falling); FD ratio 1.02x at 500 rising to 1.24x; F1/F2 1.16x at 4000.
  Recorded in evidence.md (E3, F1 table) and postmortem.md (Task 3 root cause 2 (g)). F3 started 11:38 (dec/F3;
  f3.sh set e5r/HOLD at F1's step 4000); ~10.7 h of F1's elapsed time -> F3 step 4000 ~22:00-22:30 UTC.
  F3, readings fixed 2027-01-01 ~05:15 UTC, before it starts (seen by then: F2 complete; F1 to step 1500: FD
  1.019x / 1.023x / 1.051x L_hold's at 500 / 1000 / 1500, fd_rec 209.1 -> 203.8 -> 192.9 -> 183.9, psnr_rec
  22.28 -> 22.90 dB). F1's exact arguments with --dec_adv 0: the decoder trains on its reconstruction anchor
  alone (L1 + LPIPS on posterior samples of training images: the loss of Stability AI's sd-vae-ft-ema, which
  fine-tuned only the decoder), next to the same real-pixel critic and generator. The random draws are F1's
  (dec_adv only scales a gradient), so the batches are identical. Question (the user's reply to the F2 result:
  the decoder must not be degraded):
  does the decoder's adversarial gradient add sample quality beyond the anchor's training, and at what cost to
  reconstructions? Readings at step 4000 (or the last common evaluation >= 2000, said so):
  (i) F1 vs F3: the adversarial part helps if FD(F1) <= 0.90x FD(F3) and fd_rec(F1) <= 1.10x fd_rec(F3); hurts
  if FD(F1) >= 1.10x FD(F3) or fd_rec(F1) >= 1.10x fd_rec(F3); else no measurable difference, and the
  anchor-only version is preferred (nothing pulls its decoder away from reconstructing). (ii) F3 vs F2 (same
  critic, decoder frozen): fine-tuning on reconstruction alone helps if FD(F3) <= 0.90x FD(F2), hurts if >=
  1.10x, else no measurable difference. (iii) As F1: fd_rec(F3) <= 1.10x fd_vae (209.1). Predictions: (i) no
  measurable difference (at dec_adv 0.1 the adversarial gradient is a tenth of the anchor's at the decoder's
  last layer); (ii) unknown: the bench's FD is dominated by the generator's own error (FD vs decoded reals
  ~860-900 at step 4000 against the decoder's 209). Launcher $S/dec/f3.sh: starts F3 in F1's slot when F1 ends
  (e5r/HOLD for ~1 min so the world-model orchestrator does not take it); ~9 s per step -> ~10 h.
  E3 POST HOC, FD SPLIT (reading fixed 2027-01-01 ~17:14 UTC, the commit that adds this text, before computing it).
  The user (~17:10 UTC) asks whether F1's higher FD is a "false positive": samples more diverse than the reals,
  which would push the feature statistics apart. Seen by then: the logged step-4000 rows (F1 precision 0.085 /
  recall 0.003, L_hold 0.137 / 0.022, F2 0.131 / 0.0035). Script $S/dec/fdsplit/fdsplit.py: 2000 EMA samples of
  L_hold, F1 and F2 from final.pt (step 4000), the same latent draws for all three (seed 0), decoded by each run's
  own decoder (F1's tuned one); the bench's ResNet-18 features at 64 px against the 2000 held-out reals; FD = mean
  term M = |mu_f - mu_r|^2 + covariance term C; spread = tr(Sigma_f) / tr(Sigma_r) and the mean pairwise feature
  distance over the reals'; precision / recall (k = 3). Reading, on these recomputed values:
    the over-dispersion explanation is supported if F1's tr(Sigma_f) is >= 1.10x L_hold's and above the reals'
    and F1's recall is not below L_hold's; contradicted if F1's tr(Sigma_f) <= L_hold's, or its recall is <= half
    of L_hold's; otherwise unclear. Also reported: which term (M or C) carries F1's FD excess over L_hold.
  Prediction: contradicted (recall, the diversity side of precision / recall, is lower in the logged rows).
  RESULT (~17:20 UTC; $S/dec/fdsplit/out.txt, fdsplit.json; held-out features equal the bench's cache bit for
  bit): FD, mean term + covariance term, spread tr(Sigma_f) / tr(Sigma_r), precision, recall:
    L_hold 1268.9 (logged 1250.7) = 659.9 + 609.0, spread 1.098, precision 0.129, recall 0.0160;
    F1 1570.3 (logged 1551.0) = 837.0 + 733.3, spread 1.082, precision 0.087, recall 0.0035;
    F2 1348.3 (logged 1336.6) = 684.9 + 663.4, spread 1.005, precision 0.148, recall 0.0040.
  -> CONTRADICTED on both counts: F1's spread is below L_hold's (1.082 vs 1.098 of the reals'), and its recall is
  0.22x L_hold's. F1's FD excess over L_hold (+301.4) is 59% mean term (+177.1: its samples' average features
  moved away from the reals') and 41% covariance term (+124.3). Mean pairwise feature distance over the reals':
  L_hold 1.047, F1 1.038, F2 1.000. Recorded: evidence.md (E3, after the F1 paragraph), postmortem.md (g).
  USER'S DECISION (~18:50 UTC): keep F1's verdict ("hurts", not adopted) for now; with F3's result, check whether
  the decoder is degraded and, if it is, how much of that is acceptable.
  E3 POST HOC, DECODER SWAP (readings fixed 2027-01-01 ~18:57 UTC, the commit that adds this text, before computing
  anything; runs when F3's final.pt exists: $S/dec/decswap/). 2000 EMA samples from each of L_hold, F2, F1 and F3
  at step 4000, the same latent draws for all (seed 0, as the FD split), each set decoded by the original decoder
  D0 and by F1's and F3's tuned decoders (12 sets): FD against the 2000 held-out reals (the bench's ResNet-18
  features at 64 px), mean and covariance terms, precision / recall (k = 3); and the 2000 held-out posterior means
  decoded by each decoder (fd_rec; PSNR on the first 500, as the bench). Readings:
  S1 (is a tuned decoder worse at decoding generated latents?): for D_X = D_F1 and D_F3, FD(G, D_X) / FD(G, D0)
  for G = L_hold and G = F2 (generators trained against D0). Degraded if >= 1.05 for both; improved if <= 0.95
  for both; otherwise no clear change. (The latents are paired; FD moved 0.9-1.5% between two draws of different
  latents in the FD split, so 5% is more than 3x that.)
  S2 (is it a better reconstructor?): fd_rec(D_X) / fd_rec(D0): improved if <= 0.90, degraded if >= 1.10 (rule
  (iii)'s threshold), else no clear change; PSNR beside.
  S3, beside (no thresholds): for X = F1 and F3, FD(G_X, D_X) - FD(G_F2, D0) (the run against the frozen-decoder
  run) split into a decoder part FD(G_X, D_X) - FD(G_X, D0) and a generator part FD(G_X, D0) - FD(G_F2, D0); the
  logged FD ratios to F2 at every evaluation (is the gap closing by step 4000?).
  Prediction: S1 no clear change for both decoders (the generators' own error dominates: FD ~1300 against the
  decoder's 209); S2 improved for both; S3: F1's excess mostly on the generator side.
  RUN PLAN (~19:01 UTC): $S/dec/decswap/decswap.py (dry run at N = 250 to check the code: not a reading; it
  pointed to D_F1 worse on generated latents, 1.14-1.16x, and better at reconstructions, 0.75x, against my
  prediction). $S/dec/decswap/chain.sh: now, N = 2000 for the finished runs (L_hold, F2, F1; D0, D_F1) ->
  part1.txt (deterministic: the same numbers as in the full run); when F3's final.pt exists and its process has
  exited: f3_read.py -> f3_read.txt, then the full swap -> full.txt, decswap.json. Watcher $S/e6/wait11.sh (wait10
  + the chain's events).
  Asked the user ~19:05 UTC (no answer yet): should S1's 5% also be the acceptance bar (a tuned decoder passes
  only if it decodes other generators' latents at most 5% worse at step 4000), fixed before F3 lands?
  PART 1 RESULT (N = 2000, ended 19:07 UTC; $S/dec/decswap/part1.txt, decswap_part1.json). Checks: D0's fd_rec
  209.1 and PSNR 22.28 = the bench's fd_vae and step-0 values; D_F1's 155.4 / 23.52 = F1's logged step 4000;
  L_hold / F2 with D0 and F1 with D_F1 = the FD split's 1268.9 / 1348.3 / 1570.3.
    generator   with D0 (mean + cov, precision)      with D_F1 (mean + cov, precision)    ratio
    L_hold      1268.9 (659.9 + 609.0, 0.129)        1525.9 (816.2 + 709.8, 0.098)        1.203
    F2          1348.3 (684.9 + 663.4, 0.148)        1555.2 (809.1 + 746.2, 0.090)        1.153
    F1          1312.7 (681.9 + 630.8, 0.131)        1570.3 (837.0 + 733.3, 0.087)        1.196
  S1 (D_F1): 1.203 / 1.153 -> DEGRADED. S2 (D_F1): fd_rec 0.743 -> IMPROVED (PSNR 23.52 vs 22.28 dB). S1 against
  my prediction (no clear change); S2 as predicted. S3: F1's gap to F2 +222.0 = decoder
  +257.6 + generator -35.6: F1's generator with D0 scores 0.974x F2's (1.035x L_hold's), so F1's "hurts" is its
  decoder's, not its generator's; this contradicts both of my earlier untested readings (both had the generator
  slowed). No co-adaptation: D_F1 degrades F1's own latents (1.196) as much as the others'. Recall with D_F1:
  0.0135 / 0.0025 / 0.0035 (D0: 0.0160 / 0.0040 / 0.0040). So the decoder got better on the encoder's latents and
  worse on generated ones, the only kind it decodes at inference. D_F3 (full swap after F3) says whether the
  anchor alone does this (it trains the decoder only on the encoder's posterior samples) or the adversarial
  gradient does. Recorded: evidence.md (E3, after the FD split), postmortem.md (g).
  F3 DECODER SNAPSHOTS (information only, no thresholds; fixed ~19:11 UTC, the commit that adds this text, before
  computing; the user's "possibly before it gets optimized and improves more"): F3 saves only its latest state
  (resume.pt, rewritten after each evaluation, not atomically), so $S/dec/decswap/snap.sh copies it at steps
  2500 (now), 3000 and 3500 (after the write, checked by loading the copy: step and decoder present) and runs
  decswap_snap.py on each: S1's ratios for D_F3 at that step on L_hold's and F2's step-4000 latents (the same
  draws as above), fd_rec / PSNR, and F3's own generator at that step with D0 and with its decoder. With step
  4000 from the full swap: does the decoder's effect on generated latents grow or shrink with training? F1 has no
  such snapshots (its resume file was overwritten).
  SNAPSHOT 2500 (ended 19:20 UTC; $S/dec/decswap/snap_s2500.txt / .json; information only). Checks: L_hold with D0
  = part 1's 1268.9313; D_F3@2500's fd_rec 175.0 and PSNR 23.16 dB = F3's logged step 2500. D_F3@2500 on the
  step-4000 latents: L_hold 1451.0 (1.143x D0's; mean 768.2 + cov 682.8, precision 0.105), F2 1490.4 (1.105x;
  precision 0.097); F3's own step-2500 generator 1843.0 with its decoder vs 1688.0 with D0 (1.092x; logged
  1869.1, another draw). Reconstructions 0.837x D0's. So the anchor alone (no adversarial gradient) already
  makes generated latents decode 9-14% worse at step 2500, while reconstructions improve 16%; F1's decoder at
  step 4000: 15-20% worse, reconstructions 26% better. Snapshots 3000 / 3500 and the full swap at 4000 follow.
  THE USER'S THEORY (~19:30 UTC, from their own latent-GAN experiments): the encoder puts its latents in a
  particular distribution and the generator starts elsewhere, so generated samples are worse early; as the
  generator is pushed toward the encoder's distribution (the one the decoder is tuned to), they get better. A KL
  loss pulling the generator to the encoder's statistics gave them complete mode collapse; the latent critic is a
  better regulariser. Their proposal: train the decoder on reconstruction alone at first and raise the
  generative (adversarial) part as the generator fits the decoder. Already seen (bench logs, descriptive): the
  coarse statistics match by step ~2000 in every run (generated latents' global std 0.98-1.01 vs 1.00; share of
  spectral energy above half Nyquist 0.495-0.503 vs 0.498; at step 0: 0.812), while the tuned decoders are
  9-20% worse on generated latents at steps 2500-4000; the logged FD ratio F1 / F2 rose over training (1.03 at
  500, 1.05 at 2000, 1.13 at 2500, 1.19 at 3500, 1.16 at 4000) with both the decoder and the generator moving.
  Readings fixed ~19:38 UTC (the commit that adds this text), before computing any of them:
  U1 (does a tuned decoder's penalty shrink as the generator trains?): F1's final decoder D_F1 held fixed; F3's
  EMA generator at steps 2500, 3000, 3500 (snapshots) and 4000 (final.pt), the same latent draws (seed 0).
  Penalty dFD(s) = FD(G_F3@s, D_F1) - FD(G_F3@s, D0). Noise: dFD at step 2500 recomputed on a second draw
  (seed 1); e = |difference|. Shrinks if dFD(4000) <= 0.8 x dFD(2500) and the fall is > 3e; grows if dFD(4000)
  >= 1.2 x dFD(2500) and the rise is > 3e; else no clear change. The user's theory predicts "shrinks"; my
  prediction: no clear change (at step 2500 D_F3 added a similar 142-182 to generators of quite different
  quality). D_F1 was trained with none of F3's generators, so no co-adaptation enters. Beside: the ratios; the
  same with D_F3@4000 held fixed (after F3 ends; its own step-4000 generator co-adapted to it); dFD against
  FD(G, D0) for all seven generators.
  A1 (does the adversarial part help the decoder on generated latents? the second half of the proposal needs
  it): S1 of D_F1 vs S1 of D_F3@4000 on L_hold's and F2's latents: helps if S1(D_F1) <= S1(D_F3) - 0.05 for
  both, hurts if >= + 0.05 for both, else no clear difference. Prediction: no clear difference (at dec_adv 0.1
  the adversarial gradient is a tenth of the anchor's).
  If U1 shrinks and A1 helps: the ramp (dec_adv from 0 up over the run) is the next test; otherwise the ramp's
  premises fail on this bench's budget (they may still hold closer to convergence, which the bench does not
  reach: FD ~1300 against the decoder's 209).
  U1 AT STEP 2500 (19:43 UTC; $S/dec/decswap/u1_s2500.txt / .json): F3's step-2500 generator, seed 0: D0
  1688.0, D_F1 1901.6 -> dFD +213.6 (1.127x); seed 1: 1712.9 / 1917.6 -> +204.8; e = 8.8, 3e = 26.5. So at
  step 4000: shrinks needs dFD <= 170.9; grows needs >= 256.3. Beside (seen): D_F1's extra FD on the step-4000
  generators L_hold / F2 / F1 is +257.0 / +206.9 / +257.6 (their FD with D0 1268.9 / 1348.3 / 1312.7). U1 at
  3000 / 3500 comes with the snapshots (decswap_snap.py now also decodes F3's generator with D_F1); 4000, A1 and
  the fixed-D_F3 comparison: u1_final.py via $S/dec/decswap/chain2.sh after the full swap. Watcher
  $S/e6/wait13.sh (F3's end wakes once, when u1_final.txt is written).
  F4, THE USER'S SCHEDULE (the user's go ~19:50 UTC, "Start ramp arm"; readings fixed 2027-01-01 ~19:53 UTC, the
  commit that adds this text, before it starts). F3's exact arguments with --dec_adv 0 0.2 (new option, below):
  the decoder's adversarial / anchor ratio follows a cosine from 0 at step 0 (the anchor alone, as F3) to 0.2 at
  step 4000 (0.05 at step 1333, 0.1 at 2000, 0.15 at 2667); its average over the run is 0.1, F1's constant, so only
  the timing differs. Readings at step 4000 (or the last common evaluation >= 2000, said so):
  (a) F4 vs F1 (timing at equal average weight): the schedule helps if FD(F4) <= 0.90x FD(F1) and fd_rec(F4) <=
  1.10x fd_rec(F1); hurts if FD(F4) >= 1.10x FD(F1) or fd_rec(F4) >= 1.10x fd_rec(F1); else no measurable
  difference. (b) F4 vs F2 (same real-pixel critic, frozen decoder): scheduled fine-tuning helps if FD(F4) <=
  0.90x FD(F2), hurts if >= 1.10x, else no measurable difference. (c) fd_rec(F4) <= 1.10x fd_vae (209.1).
  (d) Decoder swap after F4 ends (as S1 / S2): D_F4 on L_hold's and F2's step-4000 latents (the same draws):
  degraded if >= 1.05x D0's FD for both, improved if <= 0.95x for both, else no clear change; reconstructions
  fd_rec(D_F4) / fd_rec(D0): improved if <= 0.90, degraded if >= 1.10. Beside: S1 of D_F4 against D_F1's and
  D_F3's; F4's own generator with D0 and D_F4; F4's logged FD ratio to F1 / F2 / F3 by step.
  The user's theory predicts (a) helps and (b) at least not hurts. My predictions: (a) no measurable difference
  (the adversarial part is small beside the anchor at these weights; A1's prediction); (b) hurts (F1 ended at
  1.16x F2's; F3 was at 1.09x at step 2500); (c) pass; (d) degraded, reconstructions improved. One run per arm:
  run-to-run spread is not measured on this bench, which is why the bands are +-10%.
  Code: lgan_bench.py --dec_adv takes one value (a constant, as before) or two (a cosine from the first to the
  second; dec_adv_at(), build_parser()); tests/test_lgan_bench.py; the committed and the new code give bit-for-bit
  the same final.pt and log on F1's and F3's arguments over 3 steps ($S/f4/eq/, eq.log; F4 starts only if both
  compare equal). Launcher $S/dec/f4.sh (after the check; 1 thread; ~10 h -> ~06:30-07:30 UTC 2027-01-02);
  afterwards $S/dec/f4chain.sh runs f4_read.py and decswap_f4.py.
  F4 STARTED 20:04 UTC: both equivalence compares equal ($S/f4/eq/eq.log: "final.pt 194 tensors, all equal; logs
  (except elapsed) equal (2 rows)" for F1's and for F3's arguments). Ends ~06:30-07:30 UTC 2027-01-02; then
  $S/dec/f4chain.sh (running, waits) writes $S/dec/decswap/f4_read.txt and decswap_f4.txt. Watcher $S/e6/wait14.sh
  (wait13 + F4's start, failed end, non-finite values, launcher or chain gone, outputs written).
  SNAPSHOT 3000 (ended 20:04 UTC; information only; $S/dec/decswap/snap_s3000.txt / .json): D_F3@3000 fd_rec 171.4
  (0.820x D0's), PSNR 23.28 dB; S1 ratios (D_F3 / D0) L_hold 1.157, F2 1.117 (1.143 / 1.105 at 2500); F3's own
  generator 1526.6 with D0, 1.111x with D_F3. U1 at 3000: F3's generator with D0 1526.6, with D_F1 1748.6: +222.0
  (1.145x; +213.6 at 2500).
  SNAPSHOT 3500 (F3 resumed with the fixed resume after the restart; swap ended 22:31 UTC; information only;
  snap_s3500.txt / .json): D_F3@3500 fd_rec 168.7 (0.807x D0's), PSNR 23.40 dB; S1 ratios L_hold 1.179, F2 1.134;
  F3's own generator 1377.3 with D0, 1.142x with D_F3. U1 at 3500: F3's generator with D0 1377.3, with D_F1 1603.7:
  +226.4 (1.164x). The readings (U1, S1-S3) are at step 4000.
  F3 RESULT (ended 23:48 UTC, rc 0; $S/dec/F3/final.pt, log.jsonl; $S/dec/decswap/f3_read.txt, recomputed from
  the logs: the same). Step 4000: FD F1 1551.0, F2 1336.6, F3 1502.3, L_hold 1250.7; fd_rec F1 155.4, F3 164.4.
  (i) FD(F1) / FD(F3) 1.032, fd_rec(F1) / fd_rec(F3) 0.945 -> NO MEASURABLE DIFFERENCE, the anchor-only version
  preferred (prediction: no measurable difference; right). (ii) FD(F3) / FD(F2) 1.124 -> FINE-TUNING ON
  RECONSTRUCTION ALONE HURTS (prediction: unknown). (iii) fd_rec(F3) 164.4 <= 230.0 -> PASS (PSNR 23.51 dB, start
  22.28). Beside: F3 / L_hold 1.201 (F1 1.240, F2 1.069); precision F1 / F2 / F3 / L_hold 0.085 / 0.131 / 0.097 /
  0.137, recall 0.003 / 0.004 / 0.002 / 0.022; image critic gap 2.49 / 2.82 / 3.10 / 1.11; FD(F3) / FD(F2) by step
  1.016 / 0.978 / 1.055 / 1.006 / 1.091 / 1.124 / 1.127 / 1.124 (500-4000), FD(F1) / FD(F3) 1.011-1.058. What it
  means (not a reading): the decoder's fine-tuning damages the decoded samples with or without its adversarial
  gradient (at 0.1); the anchor alone does it.
  FULL DECODER SWAP (ended 2027-01-02 00:01 UTC, 764 s; $S/dec/decswap/full.txt, decswap.json; D0 and D_F1 rows
  equal part 1's). FD (mean + cov, precision, recall) with D0 / D_F1 / D_F3:
    L_hold 1268.9 / 1525.9 / 1504.7 (D_F3: 801.1 + 703.6, 0.096, 0.0155)
    F2     1348.3 / 1555.2 / 1538.8 (D_F3: 797.1 + 741.8, 0.087, 0.0025)
    F1     1312.7 / 1570.3 / 1545.5 (D_F3: 821.4 + 724.0, 0.087, 0.0050)
    F3     1295.8 / 1516.5 / 1494.9 (D0: 667.5 + 628.3, 0.142, 0.0085; D_F3: 786.8 + 708.2, 0.098, 0.0120)
  S1: D_F1 1.203 / 1.153, D_F3 1.186 / 1.141 (L_hold / F2) -> BOTH DEGRADED (prediction: no clear change for both;
  wrong). S2: fd_rec D_F1 0.743, D_F3 0.786 -> BOTH IMPROVED (PSNR 23.52 / 23.51 vs 22.28; as predicted). S3: F3's
  gap to F2 +146.6 = decoder +199.1 + generator -52.5 (F1: +222.0 = +257.6 - 35.6): F3's generator decoded by D0
  scores 0.961x F2's and 1.021x L_hold's; the gap is the decoder's, as for F1 (prediction for F1 had the
  generator side; wrong). Logged FD(F3) / FD(F2) stayed 1.12x-1.13x from step 3000 (not closing).
  U1 / A1 (ended 00:05 UTC; u1_final.txt / .json). U1: F3's generator with D_F1 held fixed, extra FD over D0 at
  steps 2500 / 3000 / 3500 / 4000: +213.6 / +222.0 / +226.4 / +220.8 (1.127x / 1.145x / 1.164x / 1.170x; FD with
  D0 1688.0 / 1526.6 / 1377.3 / 1295.8); dFD(4000) / dFD(2500) 1.034, change +7.2 < 3e = 26.5 -> NO CLEAR CHANGE
  (the user's theory predicted "shrinks"; my prediction: no clear change). A1: S1(D_F1) - S1(D_F3) +0.017 / +0.012
  -> NO CLEAR DIFFERENCE (prediction: no clear difference). Beside: with D_F3@4000 held fixed, +191.9 / +197.8 /
  +202.5 / +199.1 on F3's own generator at the same steps (flat although that generator trained with this
  decoder); D_F1's extra FD on all seven generators (FD with D0 1269-1688) is +207 to +258: about constant in
  absolute terms, so a growing fraction as the generators improve. Consequence as fixed: U1 did not shrink and A1
  did not help, so the ramp's premises fail on this bench's budget (they may still hold closer to convergence,
  which the bench does not reach). F4 runs on (the user's go; its readings stand). The acceptance question (how
  much degradation is acceptable) is the user's: every tuned decoder here decodes generated latents 14-20% worse
  (precision down a quarter to two fifths) for 21-26% better reconstructions; the S1 5% bar I proposed ~19:05 UTC
  (unanswered) would reject both.
  USER'S DECISION (2027-01-02 ~00:10 UTC): OVERRIDE, decoder fine-tuning IS ADOPTED for Task 3 ("The fact that the
  Decoder is still our bottleneck to image quality, was improving and the generator can't overcome its limits by
  its own makes me unable to reject using a fine-tuning Decoder during Latent GAN training."). F4 decides the
  schedule: constant 0.1 (F1) or the ramp 0 -> 0.2. NO NEW TESTS/BENCHES beyond the ones planned (F4, f4_read,
  the F4 decoder swap): "those tests planned shall be the last ones". Then the user runs everything on Colab again.
  Notebook 06's GPU A/B has not finished; the user will report it.
  PORT (done ~01:10 UTC): Task3Config.img_real ("decoded" default | "pixels"), dec_ft (False), dec_adv ((0.1,);
  one value = constant, two = cosine start -> end over the budget), dec_lr 2e-5, dec_lpips 1.0; AdamW betas
  (0.5, 0.9) on vae.decoder; anchor L1 + LPIPS on posterior samples of images OUTSIDE the VAE holdout (run()
  passes `hold` to train_latent_gan); balance_decoder_gradients = the bench's/VQGAN weight; clip 1.0. Each
  evaluation adds rec_fid / rec_psnr (tuned decoder on the VAE holdout, posterior means) and rec_*_start
  (vae.pt's decoder, once); vs_decoded_* and vae_floor_* stay vae.pt's decoder's (a deep copy, vae0). Checkpoint
  and exports (ckpt/latest.pt, ckpt/best_G_ema.pt, G_ema_best.pt, G_ema_final.pt) carry "decoder" (+ "opt_dec" in
  latest.pt); a run resumed with dec_ft off keeps the decoder its generator trained with (frozen). check_decoder_
  options refuses dec_ft without "pixels" and bad dec_adv at the start of run(). Tests:
  tests/test_task3_decoder_ft.py (6; four mutants caught: generator step decoding its reals, anchor keeping the
  holdout, finalize_best not restoring the decoder, rec metrics with vae.pt's decoder). Default path BIT-FOR-BIT
  unchanged (old vs new module on the same VAE, --hours 1e9 so the schedules stay at their start values; weights,
  optimizer and RNG states, 8 evaluations, cached stats identical; $S/t3port/same/). DEFAULTS ON since ~01:20 UTC
  (img_real "pixels", dec_ft True, dec_adv (0.1,); the default smoke test in test_world.py now checks it); docs
  updated: module docstring, notebook 03 intro and cell 5 (tools/make_notebooks.py, regenerated), its guide
  ("Decoder fine-tuning (2 January 2027)"), postmortem.md (table row 3, run plan item 2, Task 3 expected result,
  (g)). AFTER F4: apply the SCHEDULE RULE below; if it picks the ramp, set dec_adv (0.0, 0.2) and update the
  guide's "The default is the constant 0.1" and (g)'s "with the constant weight 0.1".
  FULL SUITE after the default switch (ended 01:31 UTC, OMP_NUM_THREADS=1, beside F4): 118 passed in 461 s.
  Cost estimate (bench/task3_cost.py, second table added): ~108.5 vs ~90.1 GFLOP per sample and step (1.20x).
  FULL SUITE (ended 01:14 UTC, OMP_NUM_THREADS=1, beside F4): 118 passed in 436 s (warnings only).
  SCHEDULE RULE (fixed 2027-01-02 ~01:20 UTC, before F4's result; F4 at step ~1500 of 4000): from reading (a) only.
  (a) helps -> ship the ramp, dec_adv (0.0, 0.2); (a) hurts -> ship the constant, dec_adv (0.1,); (a) no
  measurable difference -> the constant (0.1,): one setting fewer, and it is F1's recipe, run to 4000 steps (the
  same preference for the simpler of two equal arms as F1 vs F3). (b)-(d) are reported beside it and do not
  choose. The user can override either way.
  TASK 5 PORT (the user's answer ~01:40 UTC to "Should Task 5's world GAN also fine-tune its decoder in this
  Colab run?": "Port to Task 5"; I had recommended keeping it frozen). Done ~02:10 UTC, defaults ON:
  Task5Config.img_real "pixels", dec_ft True, dec_adv (0.1,), dec_lr 2e-5, dec_lpips 1.0 (check_decoder_options
  shared with Task 3, first line of run() and train_worldgan). D_img's reals = the training frames themselves,
  mirrored like their latents (LatentClipBank.sample_clips(..., return_index=True) gives the frame indices and
  flips; frame_pixels reads them from the memory-mapped array, or bank.frames without precompute_latents). After
  opt_G.step(): decoder_step (anchor on posterior samples of random training frames, batch cfg.batch; encoder
  pass each step: the bank holds means only). LPIPS is built under its own seed (fork_rng): random weights (CPU
  tests) are the same in every session, so the exact-resume test passes (the root cause of its failure after the
  default switch: the resumed session, seed 1, drew another random LPIPS). rec_fid / rec_psnr on the first 2,000
  held-out frames (posterior means, cached) beside rec_*_start (vae.pt's decoder, vae0). ckpt/latest.pt carries
  "decoder" + "opt_dec"; world_gan.pt "decoder"; DONE "decoder_fine_tuned". load_tuned_decoder: WorldGANSystem
  (generation, final_eval; report note) and the SR stage's lr_map (when world_gan.pt exists; else a warning).
  Only G_img's frames reach the decoder's adversarial gradient (D_img never sees world-model predictions).
  Tests: tests/test_task5_decoder_ft.py (6 tests; 9 of 9 mutants caught after adding the posterior-sample
  assertion: $S/t5port/mutants.py), test_world.py smoke test checks the default (RED then GREEN), the
  lr-multiplier test now records opt_G's clip calls only (max_norm 10; the decoder's is 1). Off path
  (img_real "decoded", dec_ft False) BIT-FOR-BIT the previous module (6 steps, gan_hours 1e9, global RNGs seeded:
  0 differences in world_gan.pt, ckpt/latest.pt and 13 metric rows; $S/t5port/same/). Cost (bench/task5_cost.py,
  new last lines): +394.9 GFLOP per clip and step (~1,340 -> ~1,735, 1.29x); saved activations per sample: the
  generators' decode 90.9 -> 98.9 MiB, the anchor 308.1 MiB (9.63 GiB at batch 32, after the G graph is freed).
  Docs: module docstring, notebook 05 intro and cell 5 comment (regenerated; only 05 changed), its guide
  ("Decoder fine-tuning (2 January 2027)"), postmortem.md (table row 5, run plan item 3, Task 5 "Decoder
  fine-tuning" paragraph, (g)). AFTER F4: if the SCHEDULE RULE picks the ramp, set Task 5's dec_adv too (and its
  guide's "default 0.1" and the Task 5 paragraph's "(0.1)"). Task 3's LPIPS is still built from the session's
  RNG (same issue for a resumed CPU smoke run with a new seed; real runs use the pretrained LPIPS: no effect).
  FULL SUITE after the Task 5 port (ended 02:20 UTC, OMP_NUM_THREADS=1, beside F4): 124 passed in 489 s.
  F4 RESULT (ended 2027-01-02 07:00 UTC; $S/dec/decswap/f4_read.txt 07:01, decswap_f4.txt / .json 07:06):
  (a) FD(F4)/FD(F1) 0.954, fd_rec 0.990 -> NO MEASURABLE DIFFERENCE -> by the SCHEDULE RULE the constant,
  dec_adv (0.1,), stays the default in Task 3 and Task 5 (already so; no code change). (b) FD(F4)/FD(F2) 1.107 ->
  hurts. (c) fd_rec 153.7 <= 230.0 -> pass. (d) S1 of D_F4: L_hold 1.208, F2 1.160 -> degraded; S2 0.735 ->
  improved (PSNR 23.48 vs 22.28 dB). All four as I predicted; the user's theory predicted (a) helps and (b) not
  hurts. Beside: F4's own generator FD 1247.8 with D0, 1485.9 with D_F4 (1.191x; F1's 1.196x, F3's 1.154x).
  Written: evidence.md ("F4", table by step), postmortem.md ((g): F4's result, "14-21%" and "precision down
  22-41%" now that D_F4 is in; table rows 3 and 5; Task 3 expected result), notebook 03's guide (the constant
  stays), notebook 05's guide (14-21%). Docs only (no code, no notebook generator change): no test run needed.
  DEC0 METRIC (the bench's S1 had no Colab counterpart; I asked "Should I add that metric to Task 3's and Task 5's
  evaluations before your Colab run?", the user answered "Yes, add it."; done ~15:35 UTC 2 January). While the
  decoder in use is not vae.pt's (`tuned`), each evaluation decodes the SAME generated latents with vae0 (vae.pt's
  decoder, frozen) in the same batches and scores them like the tuned decoder's: Task 3 dec0_fid, dec0_kid_x1000,
  dec0_precision, dec0_recall (sample_features: periodic, final and best evaluations; report note explains them);
  Task 5 dec0_image_fid_256, dec0_image_kid_256_x1000 (G_img's frames) and dec0_wm_frame_kid_t{H}_x1000 (the world
  model's last predicted frames). Not in Task 5's 1024 px final_eval (the SR stage trained on the tuned decoder's
  outputs). No extra draws from the training RNG (kid uses its own seeded generator), so the run is unchanged.
  Tests: test_task3_decoder_ft.py (smoke test: dec0_* finite and != fid in every evaluation, named in the report;
  new test: dec_lr 0.0 -> dec0_* EQUAL the tuned scores; frozen decoder -> no dec0_* keys),
  test_task5_decoder_ft.py (new test, eval_horizon 4 so the frame KID is finite: the same three checks). RED
  (KeyError dec0_fid / dec0_image_fid_256) then GREEN. Mutants ($S/dec0/mutants.py, mutants_m5.py): 9 of 10
  caught; the 10th (T5 M5) changed only the guard that collects the features, not the one that logs them (extra
  compute, no output change: an equivalent mutant); its corrected forms M5b (image scores logged without
  fine-tuning) and M5c (frame score) were both caught. BIT FOR BIT against dd4fc3b ($S/dec0/same/, both modules
  loaded from file copies, fine-tuned and frozen arms): 0 differences in Task 3's G_ema_final/best.pt,
  ckpt/latest.pt, final_metrics.json and 11 metric rows, and in Task 5's world_gan.pt, ckpt/latest.pt and 13
  metric rows, except the added dec0_* keys (frozen arms: none added). Cost: one more decoder pass and feature
  pass per evaluated sample (not measured on a GPU). Docs: module docstrings, notebook 03/05 cell comments
  (regenerated), both guides, postmortem.md ((g), table rows 3 and 5, Task 3 expected result, the Task 5 "Decoder
  fine-tuning" paragraph). FULL SUITE (ended 15:32 UTC, OMP_NUM_THREADS=1, nothing else running): 126 passed in
  804 s (warnings only). Also restored the header "- NOTEBOOK 06: HA ARM AND RUN ALL" below, which my edit in
  39d405d had dropped.
- NOTEBOOK 06: HA ARM AND RUN ALL (user's request ~17:10 UTC: "Add the Haar arm to colab", and a notebook that
  gives readable results from "Run all"). Done ~17:33 UTC, not yet run on a GPU:
  - ARMS = TW, ES, HA ('--loss haar', the CPU run's options); MS stays optional. READINGS FOR HA, fixed ~17:18 UTC
    before any GPU run of HA (docstring of bench/wm_ab_report.py; notebooks/06_world_model_loss_ab.md): HA vs TW:
    C1-C5 with HA in ES's place; HA vs ES (and MS): E1-E2 as for MS vs ES. Prediction: HA better than TW; better
    than ES (E1, or C4 on an E1 tie); vs MS unclear.
  - Notebook 06 is now generated (tools/make_notebooks.py, gpuType T4), so test_notebooks_are_what_their_generator
    _writes covers it. Run all needs no manual step: VAE_FILE used if present, else the rehearsal VAE trains on the
    GPU (VAE_MINUTES; a VAE already in RUN_DIR is reused; another VAE over existing runs is refused); the smoke
    test's timing is saved (RUN_DIR/timing.json) so a rerun skips it; a failed run is reported and the others go
    on; cell 8 prints summary.txt (plain words: verdicts with their numbers), shows the figures and the report,
    zips everything but the .pt files (wm_loss_ab_results.zip) and downloads it.
  - bench/wm_ab_report.py: summary_block() -> summary.txt and the top of report.md; ref_facts()/pair_facts() share
    the readings' formulas with compare()/compare_pair() (verdicts unchanged: same formulas); CPU_REF gets HA.
    tests/test_wm_ab_report.py (4 tests): each verdict on synthetic logs, and a partial set of runs.
  - Checked in the container ($S/e6/nbsim): the notebook's cells run as written but for the Colab-only lines, with
    a stand-in bench replaying the CPU runs' logs (fake_bench.py): run 1 with HA_30000 failing half-way (the other
    five finished, report with HA_30000 as not finished, zip 8 MB, 61 files, no .pt); run 2 (VAE_FILE missing,
    VAE already there): smoke test skipped, finished runs skipped, HA_30000 resumed and finished, resume file
    removed, full report. Not checkable here: the bench on CUDA (cell 6's smoke test checks it first on Colab).
  - The VAE fallback's command (bench/t5_rehearsal.py --stages vae, 0.003 h): rc 0, vae.pt written and read by
    bench/shift_ref.py. FULL SUITE (ended ~18:06 UTC): 103 passed in 316 s, run with OMP_NUM_THREADS=1 (a
    4-thread run beside the three single-thread experiments starved: a tiny-VAE test at 2 min per step; I stopped
    it at 18:00; warnings only: the known ones).
  F1 interim at 07:10 (not a reading; the rule is read at step 4000): FD 1.019 / 1.023 / 1.051 / 1.097 / 1.185x
  L_hold's at steps 500-2500 (fd_dec 1481 vs 1168 at 2500), while fd_rec falls 209.1 -> 170.8 and psnr_rec rises
  22.28 -> 23.19 dB; image critic gap 2.38 vs 1.38. F2 was at 1.048x at 2000 and 1.032x at 3000.
Step cost (bench/vae_step_cost.py, 1 thread, interleaved, ~20:05 UTC; the VAE part of a step: forward, L1 +
LPIPS + KL, backward; f8 bench config, 16 x 32 px crops): plain 722 ms, GRN 785 ms (+8.8%), decoder-only 616 ms
(-14.8%); the critic's share of a full step dilutes both. Under the E1 rule (>= 20% cheaper) a decoder-only
phase does not pay for cost alone; it would need better quality per step than C0.
Orchestrator changed at 20:27 UTC, before any arm started: F1/F2 also wait for the markers $S/dec/C.done and
$S/dec/GRN.done (written when those arms end, whatever the outcome), so the two ~4-5 GB latent-GAN arms never
overlap the VAE arms; an arm stopped by the OOM killer (rc 137) restarts from its resume.pt, up to 3 times.
Progress: C0 done 21:30 (step 8000: PSNR 19.554, LPIPS 0.1922, FD 240.2; 9000: 19.726, 0.1897, 237.9; V8_crop
at 7000: 19.478, 0.1973, 227.8, so FD is noisy at the ~5% level between evaluations); C1 started 21:30. GRN vs
V8_crop: step 0 identical (FD 3614.6: GRN starts as the identity), 1000 FD 729.6 vs 699.6, 2000 491.2 vs 489.3.
C1 done 22:26 (8000: 19.712 / 0.1909 / 237.9; 9000: 19.783 / 0.1899 / 237.4): keeps up with C0 (FD 0.998x,
LPIPS 1.001x); step only 14.8% cheaper -> E1 rule: no decoder-only phase for cost (evidence.md "Decoder
experiments E1-E3"). C2 started 22:26. GRN at 5000: 19.338 / 0.2076 / 271.7 vs V8_crop 19.395 / 0.2077 / 284.6
(FD 0.955x, LPIPS 0.999x): already neither "helps" (needs LPIPS <= 0.98x at all of 5000/6000/7000) nor "hurts"
(needs FD >= 1.05x or LPIPS >= 1.02x at all three), so E2's verdict is "no measurable difference" whatever 6000
and 7000 show; it still runs to 7000 as planned.
GRN done 23:23: 6000 19.460 / 0.2000 / 260.8 (FD 1.005x, LPIPS 1.000x), 7000 19.521 / 0.1967 / 241.7 (FD 1.061x,
LPIPS 0.997x): E2 = "no measurable difference" (the prediction). C2 done 23:26: 8000 18.537 / 0.2067 / 230.7, 9000
18.587 / 0.2040 / 229.2 vs C0: FD 0.963x, LPIPS 1.076x, PSNR -1.14 dB -> E1's C2 rule: "hurts" (LPIPS >= 1.03x);
the adversarial weight stays 0.1. Both in evidence.md and the report (Task 3 root cause 2 (c), (f), (g)). E1 and
E2 complete; E3 (F1, F2) starts when the Task 5 A/B ends (orch.sh: C.done and GRN.done exist).
Schedule ($S/dec/orch.sh, idempotent, logs $S/dec/orch.log): C0 and GRN started 20:28-20:29 UTC (L_lat ended);
C1 and C2 follow C0; F1 and F2 when the Task 5 A/B ends (~00:30) and C2 and GRN are done, for memory (13.35 GiB limit: latent-GAN arms peak at
~4-4.5 GB, A/B arms ~3-4 GB, VAE-bench arms ~2 GB). Outputs $S/dec/<arm>/log.jsonl.

## User's direction for the world model (~20:25 UTC; recorded as proposal 5 in the report's "Control")
Plan and predict in embedding space; sample/decode frames from the embeddings; control by embedding sums; text
prompts, maybe a language model on top, "similar to DeepMind's Genie". Facts checked for the reply: Task 5
already accepts text prompts (LAFITE-style training on noised CLIP ViT-L/14 image embeddings, `perturb`; text
embeddings moved by the mean modality gap, `text_conditions`), so prompts need no new model; embedding sums are
the report's control proposal 1. Memory tiers in the code (the user recalled three): exact window attention
(Task 5: 7 frames, absolute positions; `rope_time` option), EMA channels (decays 0.5/0.9/0.98, ~1/10/50 frames;
restarted per window in Task 5), surprise-gated LTM (Task 2.1 only; log-spaced age buckets). Earlier reply said
"text prompts stay out": wrong for Task 5, corrected in the next reply.

## Noted, not acted on
- torch 2.16: F.pixel_unshuffle on an empty batch returns its input unchanged (checked), so the VAE's encoder
  fails on one (channel-count error in the down-sampler's 1x1 conv). The product's only fit_latent_stats call
  (task2_world.py) passes 512 frames; the VAE bench's end-of-run fit needs >= 4000 training images.
- data/images.py load_array_images caches `<stem>_u8.npy` by file name only (local and Drive caches): a dataset
  replaced under the same name would be served stale. Not linked to any observed failure; a cheap guard would
  compare the source's shape or mtime.

## Next steps
1. When results land, fill the "running" items in postmortem.md: E5b done (MS, MSG, ESG; Task 5 root cause
   10), E5c done (HA, MS4: suggested value "haar"), E6 (O16, O16L5, LR5, HA5, D4 done; D4 ported as
   wm_lr_mult; D1 done 23:02: the 5x rate helps, so the Colab A/B of wm_lr_mult stays suggested),
   E3 (F2 done, inconclusive; F1 done 11:38: hurts; F3 done 23:48: (i) no measurable difference, (ii) hurts,
   (iii) pass; full swap: D_F3 degraded too; U1 no clear change, A1 no clear difference; F4 done 07:00 UTC 2
   January: no measurable difference, so the constant 0.1 stays (written everywhere); Task 3 root cause 2 (g);
   the user adopted decoder fine-tuning ~00:10 UTC, ported to Tasks 3 and 5; dec0_* added at the user's go, so
   the Colab run shows the decoder swap). GPU A/B: the user
   runs notebook 06; read its report against the readings fixed above (C1-C5). (Done: pan proxy, L_hold vs L_def, L_lat,
   V_crop32, seams A/B, Task 1 C_ctrl vs C_trans, V8 up-sampler + crops, S_sub vs S_res, E1, E2, the cap A/B, E4,
   E5: fails, evidence.md "E5".)
2. Optional benches (CPU-cheap first): SR with a 1x1 conv before the last pixel shuffle (sr_bench; -24% SR
   FLOPs, quality unknown).
3. Full pytest before the final commit.
4. Memory: the benches hold ~2.8 GB (each latent-GAN bench), ~1.8 GB (VAE bench), ~1.4 GB (pan), ~1.5 GB (GAN
   bench); keep the total under ~12 GB before starting anything else (pytest adds ~1.5 GB).

## Bench operation notes
- venv: /root/cocovenv/bin/python (torch 2.16.0+cpu). 4 cores, 13.35 GiB cgroup limit (the OOM killer takes the
  largest process: it killed L_def once at ~13.9 GB total RSS). ~1.5 GB per wm/GAN bench, ~2 GB VAE bench, ~3 GB
  latent-GAN bench. Bench default --data paths are stale: pass --data. Scripts outside the repo need
  PYTHONPATH=/home/user/Cocogoat.
- Background tasks die at their timeout (max 2 h): launch long-lived orchestrators with
  `setsid nohup ./x.sh > log 2>&1 < /dev/null &`.
- Never sleep > ~110 s in a foreground Bash call; use background waiters.
- Never start a CPU job while multi-thread arms fill the 4 cores: one extra thread stalled the 3-thread
  rehearsal ~20x (18:28-18:56 UTC, OpenMP threads waiting at barriers); light reads (grep, tail) are fine.
- py-spy is installed in the venv: `py-spy dump --pid <pid>` shows where a run is.
