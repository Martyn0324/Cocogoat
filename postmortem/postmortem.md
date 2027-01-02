# Cocogoat post-mortem: root causes, fixes and expected results

December 2026 to January 2027. This report replaces an earlier draft (`postmortem_draft.md`, removed; it is in the git history).
The raw numbers behind it are in `evidence.md`, and the CPU benches that produced the new measurements are in
`bench/`.

## How this was done

- Evidence: the metrics, logs and samples each Colab run wrote to Drive (Tasks 1-5 and Task 2.1).
- Method: one hypothesis at a time, each tested with the smallest experiment that could falsify it, on a 4-core
  CPU, using the project's own modules. The benches are small (32 px GAN, 64 px VAE, latent GAN, Moving MNIST
  world model): they can falsify a mechanism or measure its size, but they cannot reproduce everything a
  multi-hour GPU run does. Where they could not, this report says so.
- Rules kept: no pre-trained generative models, no distillation, no human evaluation, no checkpoint selection on
  test data. Pre-trained networks are non-generative only, used as follows:
  - metrics: Inception, CLIP, LPIPS-VGG, and ResNet-18 features in the benches;
  - labels and conditioning: CLIP embeddings;
  - a training loss: LPIPS-VGG, in the VAE and SR stages;
  - Task 4's projected critic: frozen DINOv2-S features (part of the project's design before this post-mortem).
  - The user's ruling (2026-12-31): the ban covers pre-trained models that generate images. A pre-trained
    language model generates words, not images, so it is allowed (none is used yet).
- Confidence labels: **established** (measured or proven in code), **likely** (fits all evidence, not reproduced
  end-to-end), **open** (competing explanations, the next run's logs decide).

## Results at a glance

| Task | Colab result | Failure | Most likely root cause | Fix (status) | Expected with the fix |
|---|---|---|---|---|---|
| 1. GAN 64 px | Best FID 40.3 (50k) at 8.8k steps; final FID 169 | Within-class mode collapse after ~9k steps | Open: the critic's verdicts turned to noise (pair spread ~7 at zero gap) from ~8.5k steps; the precision and blind-spot mechanisms below are the candidates | fp32 critic head + level/spread logging (done); best checkpoint exported (done); transitional conditioning ported, on in the notebook (done); same-class minibatch-std groups as an option, off (done); see Task 1 | No collapse if precision or conditioning caused it; otherwise the blind spot remains. The best checkpoint (FID ~40) is kept either way |
| 2. VAE + world model | t+1 latent MSE 0.028-0.039, worse than copy-last-frame (0.020) | Predictions worse than not moving | Established: every evaluation prediction used an untrained temporal position. Also memorisation (19M params, 5,130 frames) | Window = trained positions only; validation-chosen checkpoint; dropout option (done, tested) | t+1 error without the position penalty (-3% to -7% on the proxy, least where the model memorises) and at the validation minimum (-9% vs the final model on the proxy); long rollouts gain from the window only once the model stops memorising. In a Shelter-like proxy (copy is strong, no memorisation) the same trained model beats copy by 32% at t+1 with the window and loses to it at the Colab positions |
| 2.1 Long-term memory | No measurable difference | Comparison had no confidence intervals | Same memorisation as Task 2 (rotary time positions, so not the position bug) | Paired bootstrap CIs; validation-chosen checkpoints (done) | A meaningful A/B once the base model beats copy |
| 3. Latent GAN | FID 64.8 vs reals, 27.2 vs decoded reals; stalled from 11.8k steps | Image critic diverged; decoder floor high | Established: image critic diverged once its R1/R2 weight decayed (gamma 2 -> 0.2). Likely: the VAE decoder (rFID 33) caps FID vs reals | gamma held (done, 0d0b7af; on a latent-GAN bench the decayed schedule stalled at the same point and ended 6% behind); longer VAE budget; resize decoder in the VAE (done, tested); VAE trained on 32 px crops (done, tested); best checkpoint exported (done, tested); decoder fine-tuned in the GAN stage against a real-pixel critic, on by default (the user's decision against the bench's rule; done, tested) | Training keeps improving after 12k steps; FID vs decoded reals below 27; FID vs reals limited by the VAE until its decoder improves (crops give it ~3x more steps per FLOP; f8 bench at equal compute: LPIPS 0.197 vs 0.229, FD 228 vs 396). The fine-tuned decoder reconstructed held-out images 21-26% better on the bench but decoded generated latents 14-21% worse in FD; at Task 3's scale not measured, so each evaluation now scores both (`dec0_fid`: the same samples through vae.pt's decoder) |
| 4. 1024 px GAN | FID_1024 11.4 (base 11.06, still falling) | Base still improving at the end; SR only +0.7 dB over bicubic | Established: base stage budget-limited. The SR's small PSNR gain is by design (L1 + LPIPS loss): LPIPS 0.304 -> 0.168 | More base hours (user's budget); no change to the gamma schedules. A Frechet distance in CLIP space as a check on Inception FID, which can fall without better faces (done, tested) | Lower FID along the observed curve (11.15 -> 11.06 over the last hour: slow gains); if the gain is real, `fd_clip_1024` falls too |
| 5. World GAN 1024 | Never trained | CUDA out of memory at the first batch | Established: 3.1 GB of saved activations per clip (100 GB at batch 32). Also: the first frames of generated videos came from outputs training never reached. On a CPU rehearsal, its first training: the world model does not learn motion, with its critics in charge (frames keep texture, lose the dynamics) or capped (predictions shrink toward the mean latent and fade); open (root cause 10) | Gradient checkpointing (done, tested): 0.43 GB per clip with the KV cache; window fix (done); context loss (done, tested); KV-cached rollout + pre-encoded latents: ~2.4x fewer FLOPs per step, 9 GB less GPU memory (done, tested); resize decoder in the VAE (done, tested); VAE trained on 128 px crops (done, tested); decoder fine-tuned in the world-GAN stage against real frames, Task 3's recipe (the user's decision; on by default, tested) | Trains at batch 32 (~14 GB of activations), up to ~2.4x more steps per hour. Its VAE needs a longer budget first (undertrained: 7.5k steps, LPIPS still falling); crops give it ~3.5x more steps per FLOP (bench, at equal compute: +4.6 to +5.5 dB, LPIPS 0.28-0.39x, FD 0.1-0.2x of whole-image training's); the resize decoder removes the row seams (1.34 on Colab; none on the bench). Motion: not yet shown to train (root cause 10: on the CPU bench the world model learns it too slowly at the default learning rate (it fits 16 clips in 3,000 steps only at 5x the rate), and at 5x it memorises 360 clips instead of generalising, but not 1440 (held-out error a third lower; opt-in `wm_lr_mult`, untested with the critics); a Haar CRPS over two rollouts, opt-in `wm_score = "haar"`, keeps the frames bright with plausible strokes, not the motion); watch `shrunk_copy_latent_mse` and `wm_latent_energy`. Decoder fine-tuning: on the Task 3 bench it reconstructed held-out images 21-26% better in FD but decoded generated latents 14-21% worse; untested on Task 5 (watch `rec_fid` / `rec_psnr` against `rec_*_start`, and `dec0_image_fid_256` against `image_fid_256`), ~1.29x the FLOPs per step (estimate) |

## Colab run plan (in this order; the budgets are yours)

1. **Task 2, Shelter.** In Drive, rename `runs/task2/shelter/wm` to `wm_run1`. Run notebook 02 (cell 7). The VAE
   stage is skipped (already done) and the world model trains from scratch with the fixes. Settings cell:
   `WM_OVERRIDE = '{"wm": {"dropout": 0.1}}'`. Read `wm/report_best_val.md` (checkpoint chosen on validation,
   scored on test).
2. **Task 3.** New `RUN_DIR` (default now `runs/task3_v2`; the VAE changes the latent space, so the GAN must be
   retrained with it). Give the VAE stage the longest budget you can afford (it was still improving after 2 h),
   then the GAN with the held gamma (default now). Keep the VAE's adversarial weight at 0.1. The VAE now
   up-samples by resize-convolution: no seams on the f4 and f8 benches and sharper at equal compute, at +13% FLOPs
   per step. It also trains on 32 px crops of the 64 px images (~3x fewer FLOPs per step; on the f8 bench sharper
   than whole images at equal compute; `OVERRIDE = '{"vae_stage": {"vae_crop": 0}}'` turns it off). Its speed-up
   on the GPU is not measured: compare the VAE log's it/s with the old run's 8.1 (4.1 once its critic started).
   The best periodic checkpoint is now exported with a 50k evaluation (`gan/G_ema_best.pt`, `samples/best.png`).
   The GAN stage now fine-tunes the decoder against an image critic that sees the real images (the user's
   decision, root cause 2 (g); ~1.2x the FLOPs per step). Watch `rec_fid` / `rec_psnr` against `rec_*_start`
   in the report (the decoder must not get worse at reconstruction), and decode with the `decoder` saved in
   `gan/G_ema_best.pt`. `OVERRIDE = '{"img_real": "decoded", "dec_ft": false}'` keeps the decoder frozen.
3. **Task 5.** New `RUN_DIR` (the notebook's default is now `runs/task5_v2`): a finished VAE stage is never
   extended (raising VAE_HOURS on the old folder would reuse the 1.5 h VAE), and the world GAN must train on the
   new VAE's latents. Set VAE_HOURS well above 1.5 (it reached 7.5k steps; Task 3's VAE needed 39.5k to stop
   improving fast), then GAN_HOURS and SR_HOURS as before. The VAE now up-samples by resize-convolution (no seams
   on the f4 and f8 benches; +17% FLOPs per step) and trains on 128 px crops of the frames (3.5x fewer FLOPs per
   step; on the bench, at equal compute, far sharper than whole frames; `{"vae_stage": {"vae_crop": 0}}` turns it
   off). Its speed-up on the GPU is not measured: compare the VAE log's it/s with the old run's 1.27-1.83. The new
   folder repeats the data stage (~15-25 min of download and decoding). The SR validation now also scores decoder
   outputs (`lpips_sr_mapped` against `lpips_bicubic_mapped`). If the SR's gain over bicubic there is much smaller
   than on the degraded inputs (`lpips_sr` against `lpips_bicubic`), cell 8 runs the optional A/B of training the
   SR on them.
   Optional, about a minute of extra time (estimated):
   `OVERRIDE = '{"vae_stage": {"vae_profile_steps": 20}}'` writes GPU profiles of the VAE's steps without and
   with the critic (`profile_critic_off.txt`, `profile_critic_on.txt` in the VAE folder), to explain why its
   critic steps run slow (Task 5 review, "Image quality" item 2).
   World model: on the CPU rehearsal it did not learn the digits' motion (Task 5 root cause 10), so read its
   curves in `worldgan/metrics.jsonl` against the new baselines: it has learned motion only where
   `wm_latent_mse` is below `shrunk_copy_latent_mse` with `wm_latent_energy` near 1 (energy near 0 = fading to
   the mean). Keep `wm_adv_cap` off (tested, not adopted).
   New option for the world model's anchor: `OVERRIDE = '{"wm_score": "haar"}'` replaces the rollout MSE with
   the Haar CRPS of 2 rollouts per context (Task 5 root cause 10: on the CPU bench, without critics, the MSE
   world model faded and this one did not; `"mscrps"`, the multi-scale CRPS, did nearly as well; with the
   critics both are untested). The generator step then runs
   the world model on twice the contexts (about twice its memory and time in that step): if memory runs out,
   add `"batch": 16`. To compare it with the MSE anchor at the same budget, run it as a second arm in a new
   folder into which you first copy `vae/` and `sr/` from the finished first run: those stages are then skipped
   (their `DONE` markers, same budgets), the data stage repeats, and `worldgan/` and `eval/` are the new arm's.
   Compare the two `eval/` folders and the world models' curves in `worldgan/metrics.jsonl`
   (`wm_latent_energy` near 1 and `wm_latent_mse` below `shrunk_copy_latent_mse`).
   Second option, the world model's learning rate: `OVERRIDE = '{"wm_lr_mult": 5.0}'` trains it at 5x the stage's
   rate (the image generator and the critics keep theirs). On the CPU bench (no critics) the world model fitted 16
   clips only at 5x, memorised 360 clips at 5x, and with 1440 clips at 5x it did not, its held-out error a third
   lower; the default rate on the same 1440 clips did not do as well (its held-out error about 1.6x the 5x
   rate's: Task 5 root cause 10, D1). Untested with the critics: run it as an arm in the same way, against
   `'{}'`. Set it when the stage starts: a run resumed with another value starts its world-GAN stage afresh (the
   checkpoint is archived).
   The world-GAN stage now fine-tunes the decoder against an image critic that sees the real frames (the user's
   decision, 2 January 2027; Task 3's recipe, root cause 2 (g); the encoder stays frozen). Watch `rec_fid` /
   `rec_psnr` against `rec_*_start` in `worldgan/metrics.jsonl` (the decoder must not get worse at
   reconstruction). `worldgan/world_gan.pt` carries the tuned decoder; generation, the final evaluation and the
   SR stage's VAE round trip use it. Cost (estimates, `bench/task5_cost.py`): ~1.29x the FLOPs per step, so about
   22% fewer steps in the same GAN_HOURS; its anchor's activations (~9.6 GiB at batch 32) come after the
   generator's backward has freed its own, so the peak memory should not rise (not measured on a GPU).
   `OVERRIDE = '{"img_real": "decoded", "dec_ft": false}'` keeps the decoder frozen (the stage as before).
   For steps 2 and 3: a VAE stage that you already started in the new folder with the old code no longer fits the
   new decoder, nor the crop-size critic. It is archived (`vae/ckpt/incompatible_*.pt`) and the stage
   starts over; it no longer crashes. To continue it with the old settings instead, pass this override:
   - Task 3 (`OVERRIDE`): `{"vae_stage": {"vae": {"up": "subpixel"}, "vae_crop": 0}}`
   - Task 5 (`OVERRIDE`): `{"vae_stage": {"vae": {"up": "subpixel"}, "vae_crop": 0}}`
4. **Task 1.** New `RUN_DIR` (default now `runs/task1_v3`: on `task1_v2` the finished run would be skipped, or
   with a larger budget continue from the collapsed weights), same settings, plus transitional conditioning
   (`OVERRIDE = '{"cond_transition": [0.1, 0.3]}'`, the notebook's new default; `'{}'` tests the fp32 head
   alone). The run now logs the critic's logit level and pair spread (`logit_mean`, `pair_std`) and the losses of
   its unconditional and class branches. If it collapses again, candidates 1 and 3 are not enough (see Task 1):
   rerun in a new folder with `OVERRIDE = '{"cond_transition": [0.1, 0.3], "mbstd_same_class": true}'`
   (candidate 2).
5. **Task 4.** Only if more base budget is available: the base stage was still improving. First, for a baseline
   of the new CLIP-space distance: in Drive, rename `runs/task4/eval` to `eval_run1`, then Run all with the same
   budgets. The finished base and SR stages are skipped; the data step re-downloads on a fresh VM (~20-30 min);
   then the evaluation re-runs. Then raise BASE_HOURS on the same `RUN_DIR` to continue the base stage (the SR
   stage is kept and the final evaluation re-runs). Read `fd_clip_1024` next to `fid_1024`. The schedules stretch to
   the new budget, so training resumes partway along them: from 7 to 10 h, at the 70% point, where the learning
   rate is back up by about a fifth of its start-to-end range.

## Task 1: 64 px class-conditional GAN

**Evidence (Colab, 27k steps, batch 256, 45,935 images, 100 CLIP k-means classes).**
- FID(10k): 79.7 (2.9k) -> 52.8 (5.8k) -> 42.2 (8.8k; 50k FID 40.3) -> 43.7 -> 63.6 -> 98.5 -> 152.5 -> 173
  -> final 168.7. Recall 0.115 (8.8k) -> 0. In the final grid every class row is one image repeated: the
  generator stopped using z within each class.
- From ~8.5k steps the sum of critic and generator losses rose from 1.7 to 5.7 while the mean real-fake logit
  gap stayed near 0. For RpGAN pairs, a loss sum of 5.7 at zero mean gap means the per-pair differences had a
  spread of about 7 logits: the critic strongly preferred one image of each pair, at random with respect to
  which was real. Real and fake images in a pair share the class label (checked in the code), so class offsets
  cannot produce this.

**Ruled out (tested).** Decaying R1/R2 weight (the run held gamma at 2.0 throughout: a guard fired at step 100);
lazy regularisation every 8 steps (a toy with Adam reaches the same equilibrium for k = 4, 8, 16); the bf16
penalty gradient (cosine 0.9995 to fp32 on the real critic); the CUDA-only depthwise path (identical in fp32).
The 32 px benches (same trainer, critic, schedules and augmentation; unconditional and 100-class) did not
collapse in 6,000 steps. Nor did a 100-class bench on 2,000 images (k-means classes of 1-50 images, median 18:
the regime of candidate 3), with or without transitional conditioning (`bench/gan_bench.py --transition 0.1 0.3`;
32 px, 4,000 steps, one seed each): within-class diversity of fakes over reals (ResNet-18 features, 10 largest
classes) was 1.2-1.3 in both arms from step 1,500 on, and never below 0.99.

**Candidates for the root cause (open).**
1. *Precision.* RpGAN sees only real-fake differences, so nothing anchors the critic's output level, and the
   Colab runs evaluated the critic head in bf16 (8 significant bits). Once the level drifts, rounding noise grows
   with it (a level of 1000 gives rounding errors of 1.8 against a signal spread of 2.4). This would explain why
   the fp32 CPU benches never collapse. Fixed regardless: the head runs in fp32 (ca72dff) and the trainer logs
   the logit level and the pair spread. The Colab logs did not record the level, so its role is unknown.
2. *A blind spot for within-class collapse.* The critic's only batch-level diversity signal is the minibatch
   standard deviation over groups of 4 images, and groups are formed by stride from batches of random classes.
   With 100 classes drawn independently, a group holds two images of one class only ~6% of the time (1 - 0.99 x
   0.98 x 0.97 if the classes were equally likely; more if they are uneven), so the signal measures variety
   between classes and cannot see a class collapsing to one image. Candidate fix: tile each batch's class list
   so that every group shares a class (bench: `--mbstd_same_class`; Task 1: `mbstd_same_class`, off by default;
   *tested*: each group shares a class, each image is still drawn equally often, and on a batch whose classes
   each repeat one image the feature is zero only with the tiling). Not yet shown to matter, because no bench has
   collapsed.
3. *Collapse by conditioning* (Shahbazi et al., "Collapse by Conditioning: Training Class-conditional GANs with
   Limited Data", arXiv 2201.06578): conditional GANs collapse within classes when classes are small (their
   sets: 20 classes of ~100 images); the fix is to start unconditional and phase the condition in
   (`G(S(z) + lambda_t E(c))`, critic loss `L_uc + lambda_t L_c` with separate unconditional and class branches).
   Evidence against it as Task 1's cause: ~460 images per class (above the paper's regime), and Task 3 trained
   on the same images and labels, with class-conditional generator and critics, without within-class collapse.
   Bench (above): the control did not collapse, so the bench cannot show that the transition prevents collapse.
   With the transition the run was behind until step 2,500 (unconditional until 10% of training, class phased in
   until 30%) and ahead at the end: FD 466 vs 609, precision 0.52 vs 0.52, recall 0.27 vs 0.30. One seed each,
   and the control's FD rose from 548 (step 2,500) to 609, so part of that gap may be noise. Ported to Task 1
   (`cond_transition`, tested; the critic's two branches are logged as `img/d_loss_uc` / `img/d_loss_c`).

**Fix and expected result.** The best checkpoint is exported (G_ema_best.pt, FID 40.3), so the run's best result
is never lost (a flaw that could let a slightly worse final model replace it is fixed: Cross-cutting fixes). The
next run has the fp32 head (against 1) and, as the notebook now sets it, transitional conditioning (against 3);
`OVERRIDE = '{}'` turns the latter off. Expected: training past 9k steps without collapse, FID below 40. If it
still collapses, neither change was enough and the blind spot (2) remains, with `mbstd_same_class` as its candidate
fix (`OVERRIDE = '{"cond_transition": [0.1, 0.3], "mbstd_same_class": true}'`); the logged level, pair spread and
class-branch loss show what the critic did. If it does not collapse, this run cannot tell (1) from (3); a run with
`'{}'` would.

## Task 2 / 2.1: VAE + latent world model

**Evidence (Colab, Shelter, 17.2k steps).** Held-out t+1 latent MSE was 0.028 at the first evaluation (2.1k
steps) and rose to 0.039. Copying the last frame scores 0.0197, about 2% of the latent variance (latents are
normalised per channel). Training MSE fell 0.016 -> 0.002. The model is residual with a zero-initialised head, so
it starts as "copy"; it was worse than copy within the first 2k steps and never recovered. Over the 41-step horizon
it beat copy on average (0.231-0.254 vs 0.271), because it drifts towards the mean.

**Root cause 1: every evaluation prediction came from an untrained temporal position (established).** Training
uses 16-frame clips with the loss on outputs 0..14 (the output at the last frame has no target), so the learned
temporal position embeddings pos_t[15..] never receive a gradient: they stay at their random initialisation,
shrunk by weight decay. The Colab run set max_frames = eval_context + 1 = 65 and gave the model 42 context frames,
so each t+1 prediction came from position 41 and the rest of the horizon from positions 42..64. Measured on the
Moving MNIST proxy (same model code and training step; one trained model scored both ways on the same targets,
bench/wm_posthoc.py): t+1 MSE after 42 frames 0.525 at absolute positions vs 0.490 with the attention window on
the trained positions (+7.2%). In absolute terms the penalty is 0.035, 3.5% of the latent variance: larger than
Shelter's entire copy error (2%). It holds at every training-set size, smaller where the model memorises:

| Proxy run | t+1 after 42 frames: absolute / window | 41-step rollout mean: absolute / window |
|---|---|---|
| P2048 (2048 sequences) | 0.525 / 0.490 (+7.2%) | 1.027 / 0.963 (the window is better) |
| P256 | 0.571 / 0.537 (+6.2%) | 1.200 / 1.211 (absolute slightly better) |
| P32 (memorises, like the Colab run) | 0.764 / 0.742 (+3.0%) | 1.248 / 1.331 (absolute better) |

The long rollouts reverse for the memorising models (likely explanation: with absolute positions the model keeps
all 42 real context frames in view for the whole rollout, while the 15-frame window soon holds only its own
predictions, and a memorising model's predictions degrade fast). So the window fix is right for t+1, but for long
rollouts it pays only once the model generalises; the memorisation fixes below come first.

A second proxy puts copying in the strong-baseline role it has on Shelter (`bench/wm_pan_bench.py`, run A65).
- Data: slow sub-pixel camera pans over anime images; train, validation and test use disjoint images.
- Copy's t+1 error is 0.022, about 2% of the latent variance (Shelter: 0.0197).
- Setup: 256 training shots of 20 frames (Shelter: 5,130 frames); 2.45M parameters; `max_frames` 65 as on Colab.
- One trained model is scored two ways on the same 256 test shots: "window" (the fix) and "absolute positions"
  (the Colab evaluation).

| Test error (copy-last-frame in brackets) | Window (the fix) | Absolute positions (Colab) |
|---|---|---|
| t+1 after 24 frames (0.0220) | 0.0149 (-32%) | 0.0182 (-17%) |
| t+1 after 42 frames (0.0223) | 0.0152 (-32%) | 0.0231 (+3.5%: worse than copy) |
| 41-step rollout mean after 42 frames (0.734) | 0.557 (-24%) | 7.58 (diverges) |
| the same, validation-chosen checkpoint (step 2500) | 0.523 (-29%) | |

Over training, the window's t+1 error after 42 frames fell from 0.0198 (step 250) to 0.0150-0.0152 (steps
2500-3000). At absolute positions it was lowest early (0.0204 at step 750), then rose to 0.0231 while the model
improved. That is the Colab curve's shape: worse than copy early, never recovering. So, in the regime that
Shelter is in, the position bug alone turns a model that beats copy by a third into one that loses to it. One
difference: on Colab the long rollouts stayed near the mean (0.23-0.25 against copy's 0.27) instead of
diverging, so how much the untrained positions hurt long rollouts depends on the model. (Estimate, not measured:
Task 2's latents are normalised, so if they have unit variance there, the last frame shrunk toward the mean by its
best factor would score ~0.25 at copy's 0.27: those rollouts did about what shrinking does. Shrinking cannot
explain the t+1 gain: at copy's ~0.020 the best shrunken copy would score ~0.0199. Task 5 root cause 10.) This proxy does not
memorise (the validation-chosen checkpoint is barely better than the final one). Shelter's 19M-parameter model
does, which is why the dropout and the validation choice below come with the fix.

Fix: the model is only given clip_len - 1 frames (training feeds clip[:, :-1]; max_frames = clip_len - 1);
rollouts slide that window, and older frames reach the model through its EMA memory. Task 5 had the same issue in
long generations (fixed: max_frames = ctx + roll - 1). Tests:
test_world_model_is_only_given_temporal_positions_that_training_supervises,
test_task2_sizes_the_world_model_window_to_the_training_clips. Task 2.1 uses rotary time positions, so this root
cause does not apply to it.

**Root cause 2: memorisation (established on the proxy; the Colab curve has the same shape).** The Colab model has
19M parameters for 5,130 training frames (3.7k parameters per frame). The proxy at the same ratio (P32: 32
sequences x 20 frames, 2.45M parameters) reproduces the curve: held-out error bottoms out early and rises while
training error keeps falling. Held-out t+1 MSE after 15 frames (copy: 0.95-1.00 on this data):

| Proxy run | Training sequences | Best held-out (step) | Final (3000) | Training (final) |
|---|---|---|---|---|
| P2048 | 2048 | 0.479 (3000) | 0.479 | 0.443 |
| P256 | 256 | 0.508 (2750) | 0.510 | 0.341 |
| P32 | 32 | 0.663 (750) | 0.730 | 0.041 |
| P32, dropout 0.1 | 32 | 0.652 (750) | 0.684 | 0.066 |
| P32, smaller model (dim 96) | 32 | not finished (stopped at step 500 of 3000 to free the CPU) | | |
| P32, no x-flip | 32 | not finished (stopped at step 150 of 3000 to free the CPU) | | |

Data is by far the strongest lever (P32 -> P256 -> P2048). At a fixed data size, choosing the checkpoint on held-out
data recovers the early minimum (P32: 0.663 vs 0.730 final, -9%), and dropout 0.1 lowers both the minimum and the
late rise.

Fixes (done, tested): the best checkpoint is chosen on a validation block cut from the end of the training frames,
on shot boundaries, and reported on the test clips (`wm/report_best_val.md`; the old run chose it on the test
clips, but its reported metrics came from the final model, so nothing leaked); optional dropout
(`WorldModelConfig.dropout`).

Also fixed earlier: the copy-last-frame baseline used real pixels (49 dB at t+1, which no latent model can reach,
since the VAE alone tops out at 30 dB); it now decodes the copied latent with the same VAE. Task 2.1's differences
were within noise; the comparison now reports paired bootstrap 95% confidence intervals over held-out clips (clip
noise only: one training run per arm).

## Task 3: latent GAN

**Evidence (Colab, VAE 2 h + GAN 3 h, 15.9k GAN steps).**
- No collapse: fake latent statistics match the data throughout (mean 0.00, std 1.00, same batch diversity);
  per-class grids are diverse. The problem is quality.
- FID vs decoded reals: 56.5 (3.9k) -> 37.3 (7.8k) -> 27.1 (11.8k) -> 28.4 (15.7k), final 27.2: it stopped
  improving at 11.8k steps. FID vs reals: best 63.8 (10k), final 64.8.
- Image critic: loss sum 1.6-1.7 until 6k steps, 1.9-2.7 for 6k-10k (gamma_img 0.87 -> 0.45), then 5.5, 10, 16,
  13, 39, 101 (gamma_img 0.36 -> 0.20, augmentation p 0.50 -> 0.60), with generator-loss spikes of 19.5 and 145:
  single optimiser steps moved its logits by ~100. The latent critic stayed healthy (gap rising smoothly to 2.5).
- The image critic compares decoded reals with decoded fakes, so it cannot win by spotting VAE blur (checked).
- VAE (9.78M params, batch 128): PSNR 25.5, LPIPS 0.096, rFID 33.3 at n = 2000. Its adversarial term starts at
  35% of the budget and halves throughput (8.1 -> 4.1 it/s). In FLOPs that phase added 56% per step
  (`bench/vae_cost.py --task 3`), of which the adaptive weight's repeated backward pass is now removed: +41%
  (Task 5 review, "Image quality" item 2). 39.5k steps in 2 h; training LPIPS was still
  falling at the end (0.0995 at 20k -> 0.076 at 39.5k, learning rate at its floor). The adversarial weight is
  0.1 times the VQGAN adaptive weight (LDM's KL autoencoders use 0.5); its critic won throughout (d_loss 0.02).
  The KL term is ~3% of the loss and not a blur source.

**Root causes.**
1. *Image critic divergence* (established): the stress test on the 32 px bench reproduces its signature only
   with a low R1/R2 weight (gamma 0.2 doubles the pair spread, grows the features and the logit level, and
   doubles the overfitting gap); high augmentation alone does none of this. Fixed: gamma held at 2.0 (image) and
   1.0 (latent) (0d0b7af). *Confirmed on a 64 px latent-GAN bench* (`bench/lgan_bench.py`: Task 3's two
   critics on the bench's f4 VAE, 4000 steps, same start, one seed; evidence.md). The decayed schedule was
   2-5% ahead until 75% of its schedule, then stalled there (FD vs decoded reals 1007 -> 1010 over steps
   3000-3500) while the held one kept improving, and it ended 6% behind (921 vs 863). Colab's run made no gain
   after 74% of its schedule. On the bench, the decayed image critic's gap, loss sum and pair spread rose from
   step 1500 on and the held one's fell: the early course of Colab's image critic, before it blew up.
2. *The decoder floor* (likely): the best FID vs reals was 63.8 while the decoder alone scores rFID 33.3, so the
   VAE accounts for a large share of the gap. Levers, in order of evidence: (a) a longer VAE budget (its training
   LPIPS was still falling with the learning rate at its floor); (b) a wider decoder with the same latent space
   (`VAEConfig.decoder_channels`; Zhu et al., arXiv 2306.04632); (c) the adversarial weight: 0.5 was not better
   than 0.1 on the bench (step 2,000: LPIPS 0.214 vs 0.199, PSNR 19.0 vs 19.7, FD 534 vs 564), nor late in
   training (E1 below: from step 7000 of the f8 bench VAE, at step 9000 LPIPS 1.076x, PSNR -1.14 dB, FD 0.963x,
   inside the bench's ~5% FD noise), so it stays at 0.1;
   (d) the resize up-sampler, now Task 3's setting (*done*, tested). On the 64 px bench it was sharper at equal
   steps: LPIPS 0.104 vs 0.126, FD 134 vs 209 at step 2000 (Task 5 root cause 4). An f8 bench VAE (Task 3's latent
   shape) agrees by a wider margin: at step 2000, 19.1 vs 17.4 dB, LPIPS 0.229 vs 0.284, FD 396 vs 1486, and the
   sub-pixel decoder's seams at the 8 px latent cell are 1.57/1.74 (resize: 0.96/0.86).
   (e) Crop training (*done*, tested): the VAE now trains on 32 px crops of the 64 px images, ~3x fewer FLOPs per
   step over its schedule (`vae_cost.py --task 3`: 7.0 / 13.8 vs 28.2 / 38.0 GFLOPs per image before / after the
   critic starts). On the f4 bench, crops with 4x the steps were far sharper at equal compute (25.0 vs 20.4 dB;
   Task 5 review, "Image quality" item 2). On an f8 bench VAE (Task 3's latent shape: 4x4 latents in a crop) the
   margin is smaller but holds: at 0.95x the compute, 19.5 vs 19.1 dB, LPIPS 0.197 vs 0.229, FD 228 vs 396 (floor
   123), with mild seams at the 8 px latent cell (1.12/1.08).
   (f) Tested at the user's request on the f8 bench VAE (2026-12-31; criteria fixed before the runs, one seed each;
   evidence.md "Decoder experiments E1-E3"); none of the three is adopted. *GRN*, the global response
   normalisation of ConvNeXt V2 blocks (`VAEConfig.grn`, opt-in, tested): no measurable difference over
   7000 steps from scratch (FD 0.955x / 1.005x / 1.061x and LPIPS 0.999x / 1.000x / 0.997x at steps 5000 /
   6000 / 7000) for +8.8% step
   cost. *A lower KL weight*: not run. The KL term's gradient on the encoder is 2.4% of the reconstruction
   terms', and decoding a posterior sample instead of its mean costs 0.007 dB, so it has little to free. *A
   decoder-only phase* (encoder frozen at 58% of the schedule): it keeps up with full training (FD 0.998x, LPIPS
   1.001x after 2000 more steps), but its step is only 14.8% cheaper, under the 20% the rule asked for. That a
   frozen encoder cost nothing measurable is the premise of (g).
   (g) Fine-tuning the decoder in the GAN stage against an image critic that sees real pixels (E3,
   `bench/lgan_bench.py --img_real pixels --dec_ft 1`, with a frozen-decoder arm that isolates the real-pixel
   critic; Task 3's critics see decoded reals, as they have since its first commit). Criteria in CHECKPOINT.md,
   results in evidence.md. The frozen-decoder arm F2 is *inconclusive* under its rule: FD 1.069x the control's at
   step 4000 (inside the 0.90x-1.10x band; 0.98x-1.07x over its eight evaluations), while its image critic's
   gap climbs from 2.08 to 2.82 against the control's fall to 1.11. A critic shown real pixels tells them from
   decoded fakes ever more easily, and the generator cannot close that gap through a frozen decoder: a
   real-pixel critic alone is not a fix. The fine-tuned-decoder arm F1 *hurts* under its rule: FD 1.24x the
   control's at step 4000, up from 1.02x at step 500 and 1.18x-1.24x over the last four evaluations (1.16x the
   frozen-decoder arm's), while its decoder reconstructs held-out images better than the frozen one
   (reconstruction FD 209 -> 155, PSNR +1.2 dB). The decoder was not degraded as a reconstructor, yet the samples
   it decodes got worse: keeping the reconstructions intact is not enough. My rule said not to adopt it; the
   user adopted it on 2 January (end of this item). The higher FD is not a
   side effect of more diverse samples (checked at the user's request, with a reading fixed first): F1's samples
   are slightly less spread in feature space than the control's (total variance 1.08x the reals' against 1.10x),
   cover fewer real images (recall 0.0035 against 0.016) and pass as real less often (precision 0.087 against
   0.129); 59% of the FD gap is a shift of their average features away from the real images'. A decoder swap
   (the same generated latents through the original and the tuned decoder; readings fixed first) puts the whole
   gap in the decoder: F1's generator decoded by the original decoder scores as well as the frozen-decoder arm's
   (FD 0.97x), while the tuned decoder makes every generator's samples worse (FD 1.15x-1.20x, precision down by
   a quarter to two fifths) as it reconstructs held-out images better (0.74x). The decoder got better on the
   encoder's latents and worse on generated ones, which are all it decodes at inference. The anchor-only
   control F3 (the same run with the decoder trained on its reconstruction loss alone; rules fixed first) shows
   that the reconstruction anchor alone does this: its samples end at 1.12x the frozen-decoder arm's FD (the rule
   says "hurts" from 1.10x), and F1, anchor plus adversarial gradient, is within 3% of it (FD 1.03x,
   reconstruction FD 0.95x: no measurable difference, so of the two the anchor-only version is preferred). Both
   tuned decoders reconstruct held-out images better than the frozen one (reconstruction FD 209 -> 164 for F3,
   PSNR +1.2 dB), and both make the samples worse; the anchor trains the decoder only on the encoder's latents.
   The decoder swap with F3's decoder confirms it: it decodes the latents of the two generators trained against
   the frozen decoder 1.19x and 1.14x worse in FD (F1's decoder: 1.20x and 1.15x), while F3's own generator,
   decoded by the original decoder, scores 0.96x the frozen-decoder arm's: the whole gap is the decoder's. The
   user's theory, checked with rules fixed first, had two premises: the penalty shrinks as the generator fits the
   encoder's latents (U1: with F1's decoder held fixed, the extra FD on F3's generator stays at +214 to +226 from
   step 2500 to 4000 while that generator's own FD falls from 1688 to 1296: no clear change), and the
   adversarial part helps the decoder on generated latents (A1: no clear difference between F1's and F3's
   decoders). Neither holds on this bench's budget; both may still hold closer to convergence, which the bench
   does not reach. Whether a degradation of this size is acceptable is the user's call: every tuned decoder here
   decodes generated latents 14-21% worse in FD (precision down 22-41%) for 21-26% better reconstructions, and
   at inference it decodes only generated latents. The user's schedule (anchor alone at first, the adversarial
   weight rising to 0.2 as the generator trains, the same average as F1's) is F4 (`--dec_adv 0 0.2`; readings
   fixed first). Against F1 it ended at 0.95x the FD and 0.99x the reconstruction FD: *no measurable
   difference* (helping needed 0.90x). Against the frozen-decoder arm it ended at 1.11x the FD (*hurts*). Its
   reconstructions passed (FD 209 -> 154), and its decoder decodes the latents of the two generators trained
   against the frozen decoder 1.21x and 1.16x worse, as F1's and F3's do; its own generator, decoded by the
   original decoder, scores 0.98x the control's. Within the bench's bands, the timing of the adversarial weight
   made no difference.
   *The user's decision* (2027-01-02 ~00:10 UTC): adopted, against my rule. In the user's words: "The fact
   that the Decoder is still our bottleneck to image quality, was improving and the generator can't overcome its
   limits by its own makes me unable to reject using a fine-tuning Decoder during Latent GAN training." Task 3
   now has the bench's recipe as options (`img_real = "pixels"`, `dec_ft`, `dec_adv`, `dec_lr`, `dec_lpips`;
   tested, `tests/test_task3_decoder_ft.py`): the image critic sees the training images, the anchor never
   reconstructs the VAE's held-out images, each evaluation scores the tuned decoder's reconstructions of them
   (`rec_fid`, `rec_psnr`, beside vae.pt's decoder's `rec_*_start`), and every checkpoint and export carries the
   decoder its generator trained with. It is on by default, with the constant weight 0.1; with
   `img_real = "decoded"` and `dec_ft` off the stage is bit-for-bit what it was. F4 kept the constant: no
   measurable difference from F1 (the rule, fixed before its result: CHECKPOINT.md). So that the Colab run
   measures what the bench's decoder swap did, each evaluation also decodes the same generated latents with
   vae.pt's decoder and scores them the same way (`dec0_fid`, `dec0_kid_x1000`, `dec0_precision`,
   `dec0_recall`; the user's go, 2 January; *tested*: with the decoder's learning rate at 0 they equal the tuned
   decoder's scores exactly, and a smoke run trains bit for bit as before). Cost (estimate,
   `bench/task3_cost.py`): ~108 GFLOPs per sample and step against ~90 (1.20x): the real pixels save the two
   decodes of real latents, and the anchor adds one decoder forward and backward pass and LPIPS. Task 5's
   world-GAN stage has the same recipe, on by default, since the same day (the user's decision; Task 5,
   "Decoder fine-tuning").

**Cost** (*measured* FLOPs, `bench/task3_cost.py`): ~90 GFLOPs per sample and step, of which the image critic
is 52%, the decoder 23% (its two decodes of real latents 9%), the generator 12% and the latent critic 12%. No cheap
lever: caching the decoded reals would save at most 9%.

**Expected result.** With the held gamma, the run should keep improving after 12k steps instead of stalling
(FID vs decoded reals below its 27.1). FID vs reals stays limited by the decoder; the resize decoder, crop training
and a longer VAE budget should lower that floor (the VAE's rFID, 33.3 on Colab). By how much is not measured at
Task 3's scale. The best periodic checkpoint is now exported with a 50k evaluation (G_ema_best.pt), as in Task 1.
The fine-tuned decoder (on by default, root cause 2 (g)) should lower the floor further: on the bench its
reconstructions of held-out images were 21-26% better in FD. The risk, also from the bench: it decoded generated
latents 14-21% worse there, and it decodes only generated latents at inference. Which effect wins at Task 3's
scale is not measured; `rec_fid`, `fid` and `dec0_fid` (the same samples through vae.pt's decoder) in the
report show both.

## Task 4: 1024 px GAN (base 256 px + super-resolution)

**Evidence.** Base stage FID 53.4 (1 h) -> 35.1 -> 22.9 -> 17.4 -> 14.8 -> 12.3 -> 11.15 -> final 11.06: still
improving at the end of its 7 h. FID_1024 11.4, precision 0.80, recall 0.30, patch FID 25.2. Critic logs (gamma
pixel 30 -> 3, projection 1 -> 0.1): pixel critic d_loss 0.25-0.4 early and 0.6-1.6 late, no divergence; the
projection critic wins throughout (d_loss ~0.01, gap 5-7). Super-resolution (SRNet 1.09M params): validation PSNR
35.29 dB at step 8,073 vs 34.02 for bicubic, 34.4-34.9 once the adversarial term ramps up, final 34.71; LPIPS
0.167-0.170 (bicubic 0.304); training L1 flat at 0.025-0.033 from step 1k.

**Root causes.** The base stage is budget-limited (established: FID still falling, healthy critics). The pixel
gamma never drops below 3, so nothing in the logs argues for changing the gamma schedules. The super-resolution
stage is not broken: its loss is L1 + LPIPS, which trades PSNR for perceptual similarity. The 16 -> 64 px bench
(same SRNet and degradation) shows the same pattern at 1k steps: PSNR 18.25 vs 18.06 for bicubic (+0.2 dB) while
LPIPS halves (0.442 -> 0.228); Colab: +0.7 dB, LPIPS 0.304 -> 0.168. What the SR stage may lack is robustness to
the base generator's own artifacts: it trains on mildly degraded real images (blur 0.2-1.2, noise up to 0.04) and
runs on generated ones; patch FID 25.2 against FID_1024 11.4 says 1024 px detail is the weak part. That is a
hypothesis (open), not tested here.

**Expected result.** More base hours give lower FID along the observed curve, with slow gains (11.15 -> 11.06 in
the last hour).

**How far FID can be trusted here (a measurement caveat, open; a check is added).**
- Task 4 trains on FFHQ faces, uses a projected critic on frozen DINOv2-S features, and is judged by Inception
  FID/KID alone.
- Kynkaanniemi et al., "The Role of ImageNet Classes in Frechet Inception Distance" (ICLR 2023, arXiv
  2203.06026), show that FID can be lowered without better images through ImageNet class information. FFHQ is
  their main case, since ImageNet has no face class. On FFHQ, resampling StyleGAN2 images to match the reals'
  Top-1 ImageNet class histogram lowered FID from 5.30 to 4.70; matching all their "fringe features" lowered it
  to 1.78. FID in CLIP space moved only from 2.76 to 2.64. In their abstract, an ImageNet-pre-trained Projected
  FastGAN "achieves a FID comparable to StyleGAN2, while being worse in terms of human evaluation".
- Their recommendation is to verify FID gains with a Frechet distance whose features never saw ImageNet; they
  use CLIP ViT-B/32.
- Whether Task 4's DINOv2 critic does this is unknown. DINOv2 is self-supervised, not trained on ImageNet labels.
  In the paper, distances on self-supervised SwAV features also fell less than Inception FID under the
  manipulation. So the leak may be smaller than with a classifier's features, but it is not measured.
- Added (tested): the final evaluations of Tasks 4 and 5 also give the Frechet distance in CLIP B/32 image-
  embedding space (`fd_clip_1024`; Task 5 `image_fd_clip_1024`). They use the CLIP the prompt scores already
  load. The embeddings are L2-normalised, so the values are small (CPU check: 0.005 between two halves of one
  noise set, 0.31 between noise and flat colours). Compare them between runs, not with FID.
- How to read it: a real gain from more base hours lowers both distances; FID falling while `fd_clip` stays flat
  or rises points at the feature-space effect.

**Fixed on the way** (tested; it affects Task 4's and Task 5's SR stage).
- The bug: on a resume, `train_sr` restored the checkpoint's random state, then called `torch.manual_seed(123)`
  to draw its fixed validation crops. That reset the stream, so every resumed session replayed the batches of
  the first session's first steps: the same crops, flips and degradations.
- The fix: the validation crops are now drawn between saving and restoring the training state. A test
  interrupts a session at step 4 and resumes it; the resumed batches must equal those of an uninterrupted run.
  Before the fix they equalled steps 1-3.
- How much it cost on Colab: unknown, and likely little, since repeated batches are not lost data. Whether the
  SR stages resumed at all is in their `log.txt`.

## Task 5: world GAN at 1024 px

**Evidence.** The world-GAN stage ran out of CUDA memory at the first batch, even with one training clip (log:
95 GB GPU; the user reduced the clips 950 -> 1, which cannot help because the memory is per-batch activations).
Its VAE (256 px): PSNR 25.7, LPIPS 0.187, rFID 51.2, and visible horizontal seams at latent-cell boundaries
(row-boundary jumps 1.34x the rest; columns 0.95x; real frames 1.01x).

**Root causes.**
1. *Out of memory* (established): measured on CPU with a saved-tensor meter on the real configs, per clip in
   bf16: generator 0.19 GB, world-model rollout 2.25 GB, 256 px decode 0.57 GB, critic 0.12 GB = 3.1 GB (100 GB
   at batch 32). Each rollout step re-runs the whole window with gradients. Fixed: gradient checkpointing of the
   world-model and decoder blocks (identical outputs and gradients, tested): 0.51 GB per clip, 16 GB at batch 32;
   with the KV-cached rollout (below) 0.43 GB per clip, 14 GB at batch 32.
2. *The world model's long generations used untrained temporal positions* (established, same bug as Task 2):
   fixed (window = ctx + roll - 1, the positions training supervises).
3. *Undertrained VAE* (established): at 256 px it ran 1.3-1.8 it/s and got 7,500 steps in 1.5 h, against 39.5k
   steps for Task 3's VAE (same architecture, 64 px); training LPIPS was still falling ~0.01 per 500 steps at the
   end with the learning rate at its floor. Fixed in part: the VAE now trains on 128 px crops, 3.5x fewer FLOPs
   per step (*measured*; on the bench much sharper at equal compute: Task 5 review, "Image quality" item 2);
   the budget is yours.
4. *Seams* (established on the bench: the up-sampler). The decoder up-samples with sub-pixel convolutions
   (pixel shuffle), whose weights differ for each output position within a cell. Bench VAEs show strong seams
   early in training, in either direction (rows 1.33x at step 1000, matching Task 5's 1.34x). They did not fade
   from step 1000 to 2000 (rows 1.33 -> 1.31; columns 1.00 -> 1.14). Task 3's VAE lost them only after 39.5k
   steps (1.05/1.07).
   - Fixed: `VAEConfig.up = "resize"`, nearest-neighbour + 3x3 conv up-sampling, which has no sub-pixel weights
     (a constant input gives a constant output; unit-tested).
   - Bench A/B (64 px VAE, same settings and seed, one run each). At step 2000 the resize decoder has no seams:
     columns 0.98 and rows 0.90, against 1.14 and 1.31 (real frames 1.00 and 1.00). It also reconstructs
     better at equal steps: PSNR 23.04 vs 22.03 dB, LPIPS 0.104 vs 0.126, FD 134 vs 209 (noise floor 123). Step
     1000 agrees.
   - At equal compute it still leads: its step costs ~8% more at that scale, and a linear projection of the old
     decoder to step 2160 gives 22.3 dB, 0.116, FD 168.
   - Tasks 3 and 5 now train their VAEs with it; tested, smoke runs included. `VAEConfig`'s default stays
     "subpixel", so checkpoints saved before the option load as they were trained.
   - Cost: +17% FLOPs per Task 5 VAE step, +13% for Task 3's (critic on); GPU time not measured.
   - Tested at f8 too, the downsampling factor of the Task 3 and Task 5 VAEs (a 64 px bench VAE with 8x8
     latents; evidence.md): at step 2000 the resize decoder leads by 1.7 dB, LPIPS 0.229 vs 0.284, FD 396 vs 1486
     (floor 123), for ~10% more compute, and the sub-pixel decoder's seams sit at the 8 px latent cell (1.57/1.74),
     larger than at f4. Why: a sub-pixel convolution has its own weights for each output position, unequal from
     random initialisation on (Aitken et al., arXiv 1707.02937). Resize-convolution has none (Odena et al.,
     Distill 2016). The old decoder's weight-free shortcut also fills each cell's top and bottom rows from
     different channels, which fits seams that are mostly row seams.
   - Open: across cell rows the resize decoder's output is ~10% smoother than inside cells. That is a much
     weaker pattern than the old +31%, in the less visible direction. A candidate, not tested: the encoder's
     shortcut, which averages each 2x2 cell's top and bottom rows into separate channels when it doubles the
     channels. At f8 the smoothing is in both directions and largest at 2 px (0.79/0.79 at step 2000, as at step
     1000): about the size of the sub-pixel decoder's 2 px seams there (1.11/1.19), in the other direction, and
     not apparent in test reconstructions at 4x zoom.
   - An untested alternative at the old cost: ICNR initialisation of the sub-pixel weights (Aitken et al.). It
     would not change the shortcut, which has no weights.
   - Not changed: the SR's up-sampler. The same A/B on the SR bench (16 -> 64 px, one run each) is a tie at step
     1000 (PSNR 18.29 vs 18.24 dB, LPIPS 0.226 vs 0.227), but the resize SR draws row seams at its 2 and 4 px
     cells (1.32 and 1.26; sub-pixel 0.97 and 0.90; real frames 1.00), so the SR keeps sub-pixel up-sampling.

5. *The first frames of every generated video came from outputs that training never reached* (established;
   small measured effect). Training rollouts start from 4 real frames, so the losses reach outputs 3..6 only;
   generate() starts a video from one frame, so its first 3 predictions come from outputs 0..2 (unit test: zero
   gradient there). Fixed: the context pass already computes those outputs, and they now get the MSE anchor
   (teacher-forced, the same schedule as the rollout anchor; `wm_mse_ctx` in the logs). On a CPU proxy (MSE only,
   two seeds) this lowers the error of a video's first 3 frames by 2.1% (seed spread 0.3%) and the evaluation
   protocol's by 0.7%; without it the first generated frame is no better than copying the input frame
   (0.0217 vs 0.0216). A fuller alternative, rolling out from 1-4 context frames so every output is trained on
   the model's own predictions as in generation, was worse on the same proxy (two seeds, equal steps: +2.4% on
   the first 3 frames, +2.7% over the generated video, +13.6% in the evaluation protocol), so it is not
   proposed. The critics still judge only outputs 3..6 (see the weak points in the review below).

6. *Correction: the periodic evaluation would NOT have run out of memory.* An earlier version of this report
   (commit db21100) said it would: it encodes its 256 held-out clips x 12 frames in one call, and one pass of
   the 256 px VAE takes ~115 MiB per frame (measured, CPU, bf16, no gradients), so a 3072-frame pass would need
   ~340 GiB. But no such pass happens. Since 939f629 (November), `encode_normalized` and `decode_normalized`
   split every call made without gradients into passes of 32 frames at 256 px (`vae.BULK_PIXELS`), so that
   call peaks at ~3.6 GiB. The db21100 test only recorded the frame counts of the calls, not of the passes
   inside them. The redundant chunking (`vae_chunk`) is removed again. The smoke test now records the passes
   themselves, with the split shrunk to 2 frames, and fails if evaluation encodes in one pass (checked: 12
   frames). One part of db21100 stands: the generated images' Inception features were computed under bf16
   autocast while the real frames' were fp32; both are fp32 now, as in the other tasks (a small bias, not a
   failure).
7. *The SR stage copied all its training frames into host memory first* (a risk, not a measured failure). It took
   `hr[hr_train]`: 8,550 frames at 1024 px, 25 GiB of host RAM, before moving them to the GPU in chunks. Whether
   that fits depends on the Colab runtime's RAM, which this report does not know. Fixed: a lazy row view, so the
   GPU bank is filled chunk by chunk from the memory map, with the same frames (tested).
8. *A mismatch this post-mortem introduced, now fixed* (tested; its effect on a trained model is unknown). The
   world model takes 16 noise channels per token. The original training rollout re-ran the model on the
   growing sequence and drew fresh noise for every frame at every step, as generation does. The key/value-cached
   training rollout (c9360f6) draws each frame's noise once and keeps it, so in training the model sees, next to
   each past frame, the noise that produced the frame after it, and could learn to read that past choice (a
   motion direction, say) to continue it. Evaluation horizons past the 7-frame window and `generate()` still
   re-drew the past frames' noise at every step. Now one sliding rollout (`slide_rollout`) serves both: one
   draw per frame, the same in every window. Inside the window it equals the cached rollout (tested), and the
   test fails if the noise is re-drawn per step.
9. *Each Colab session scored the world-GAN's images against different reference frames* (found by a new resume
   test; fixed, tested). The periodic image FD compares samples with 5000 training frames. They were drawn from
   the training stream at each session's first evaluation, so after every disconnect `image_fid_256` used other
   frames, and the extra draw shifted the batches after the resume. They now come from their own seed. The test
   interrupts the stage after 3 of 6 steps: the resumed session draws the uninterrupted run's batches and ends
   with its weights (models, optimisers, EMA and RNG are restored; 5 mutations caught).
10. *The world model does not learn the digits' motion on a CPU rehearsal, with or without its critics*
   (established on the rehearsal; why is open). No Task 5 world model had ever trained (the OOM), so
   `bench/t5_rehearsal.py` runs Task 5's own `run()` (VAE stage, then the world-GAN stage with its evaluation) on
   coloured Moving MNIST at 64 px with small models (evidence.md, "Task 5 dress rehearsal"). Its pass criteria
   were fixed before any world-GAN result.
   - Symptom: the held-out latent MSE stayed at or above copying the last frame (t+1 0.361 / 0.392 / 0.389 at
     steps 373 / 698 / 889 against 0.379; t+8 1.706 against 1.636), and in the rollout grids the predicted
     digits faded or smeared into blobs.
   - Measured on its checkpoints (`bench/t5_grad_terms.py`): the critics' gradient on the world model's
     parameters was 2-4x the MSE anchor's, and the temporal critic's pointed against it (cosine -0.36 to -0.39 at
     step 373, -0.64 to -0.72 at step 899, at 2.2-2.5x the MSE gradient's norm). Adam runs with beta1 = 0 (the
     GAN setting), so each step follows the dominant gradient.
   - Candidate fix, tested, not adopted: `Task5Config.wm_adv_cap` (off by default). The critics see the
     predicted frames through a gradient-scaling view that scales their gradient down, when larger, to cap x
     the norm of the MSE anchor's (as weighted), as VQGAN's adaptive weight does for its critic (Esser et al.,
     CVPR 2021). Tested: with a vanishing cap the world model's gradient equals its critic-free gradient; the
     image generator's critic gradients are untouched (6 mutations caught).
   - A/B on the rehearsal (control vs cap 1.0, 1 thread each, 3.5 h, same seed; criteria fixed before the runs):

     | arm | latent MSE t+1 / t+4 / t+8 (copy 0.379 / 1.278 / 1.636) | image FID first -> final | frame KID t+8 x1000 |
     |---|---|---|---|
     | control | 0.361 / 1.597 / 1.606 | 688.5 -> 559.7 | 10555 |
     | cap 1.0 | 0.251 / 0.771 / 1.046 | 468.4 -> 496.0 | 12346 |

     The cap passed two criteria: below copy at every horizon and below the control at t+1 and t+8; FID 11%
     lower. It failed three: frame KID 17% worse (the limit was 10%); its image FID ended above its first value;
     its temporal critic's gap grew while its loss fell to zero (2.25 -> 4.92; 0.144 -> 0.019), one of the
     rehearsal's failure signatures. Neither arm continues the motion (final grids): the capped model's digits
     vanish within 3-4 frames, and the control's become colour blobs that stay where they started. Under the
     rule fixed in advance, a failed rehearsal criterion means no claim: the cap stays off.
   - Why "below copy" misled (post hoc, after the verdict; evidence.md). The latents are normalised (mean 0,
     variance 0.99), so predicting zeros, the mean latent, scores 0.99 at every horizon. Shrinking the last
     frame by alpha_k (fitted on training clips: 0.80 at t+1 down to 0.22 at t+8) beats copying it at every
     horizon: 0.33 / 0.86 / 0.96 at t+1 / 4 / 8. This decoder renders such latents nearly black: 0.8 x a latent
     decodes at 7.5% of the real frame's brightness. The capped model is 26% below the shrunken copy at t+1, 15%
     at t+4, level at t+7 and above zeros at t+8. Its frames are 79% / 10% / 5% as bright as decoded real frames
     at t+1 / 4 / 8. So it learned something about the next frames and fades after that. The control is above
     zeros from t+2 on, at 72-84% brightness: its critics keep the frames' energy but not the motion. The cap
     traded one failure for another. With the MSE in charge, predictions regress to the mean latent and fade;
     with the critics in charge, frames keep texture but lose the dynamics.
   - The rehearsal exaggerates the fading (`bench/shrink_decode.py`; evidence.md). Its VAE (30 CPU minutes) turns
     a latent shrunk by 10% into a frame 32% as bright; the anime VAE of E1 (9000 steps) keeps brightness and
     loses contrast in proportion (alpha 0.8: contrast x0.87; the mean latent: x0.27). On Task 5's natural frames,
     a world model that regresses to the mean should wash out toward an average frame, not go black. The latent
     energy ratio reads the same on both; the brightness ratio does not.
   - Now logged by Task 5's evaluation (*tested*): the zeros and shrunken-copy baselines and the energy ratio
     E[pred^2] / E[gt^2] per horizon (`zero_latent_mse`, `shrunk_copy_latent_mse`, `wm_latent_energy`; alpha is
     fitted once per session on fixed training clips). In Colab's `worldgan/metrics.jsonl`, a world model has
     learned motion only when it is below `shrunk_copy_latent_mse` with `wm_latent_energy` near 1.
   - Neither length nor momentum is the cause (investigation E4, criteria fixed in CHECKPOINT.md before its
     results; evidence.md). Trained on the MSE terms alone for 6000 steps (the A/B ran ~2550), the world model's
     held-out latent MSE keeps falling slowly (t+4: 0.614 / 0.570 / 0.557 at steps 2000 / 4000 / 6000) and stays
     26-44% below the shrunken copy, yet its decoded predictions fade from the first frames (t+8 at 3%
     brightness). It learns some of the motion and renders it as the mean of the possible futures. Adam with
     beta1 = 0.9 instead of 0 changes nothing (t+4 ratio 0.99-1.01 at all three steps). The A/B's two models,
     checked post hoc on 40 training and 40 held-out clips with 4 samples each, do not memorise (training /
     held-out t+1 MSE 1.08-1.09) and nearly ignore their noise input (ensemble spread <= 0.072, the latents'
     variance being 0.99): the critics did not make the world model stochastic.
   - *Candidate fix, tried: fails its rules* (E5, criteria fixed before the run; evidence.md, "E5"). The idea
     was to train the rollout on a proper scoring rule over two samples per context instead of MSE, so that the
     best answer is the distribution of futures, not their mean. E5 used the energy score of whole latent
     frames. Against MSE on the same bench (6000 steps) it restores the latents' energy (ratio 0.98 / 1.02 /
     1.01 at t+1 / t+4 / t+8, MSE's 0.77 / 0.51 / 0.37) and beats MSE's distributional forecast at every horizon
     (4-sample energy score 0.76-0.78x MSE's). But its decoded predictions stay dim (0.71 / 0.48 / 0.35 of the
     real frames' brightness; rule >= 0.7 at all three), and at t+4 they show a few dots or one stroke fragment,
     not digits (1 clip of 4; rule >= 3). Its mean is nearly MSE's: corrected for ensemble size, its 4-sample
     average is 2-6% behind MSE's prediction (the uncorrected 1.28-1.29x fails R2, but a perfect 4-sample
     forecaster would score 1.25x: R2's 1.15x threshold was set too low). Its spread matches MSE's error within
     4%: it is nearly calibrated, without the structure. This matches the toys: at this frame size (1024
     values) the whole-frame score cannot tell structure from noise of the right size (evidence.md, "Energy
     score: what it sees as the event grows"). Not ported.
   - *Likely cause on this bench* (evidence, not yet tested by training longer; evidence.md, "E5"): the world
     model has not learned the dynamics, whichever loss. The bench's motion is deterministic (constant speed,
     elastic bounces), so a perfect model is unsure only of sub-pixel position (and of strokes hidden where the
     digits overlap). A prediction whose digits are 1 px off scores a latent MSE of ~0.065, 2 px off ~0.21 (bench/shift_ref.py); the MSE model scores 0.195 / 0.557 /
     0.716 at t+1 / t+4 / t+8. It does not memorise and was still improving when its learning rate reached its
     floor (cosine 2e-4 -> 5e-5 over the 6000 steps). The energy-score model learned nearly the same mean, so the
     loss decides only how the model shows what it has not learned: MSE averages it (this VAE decodes the
     average as fading), the energy score samples it (calibrated noise, decoded as dots).
   - *Tested on the same bench (E6, readings fixed before each run; evidence.md, "E6"): can this world model
     learn the motion at all?* On 16 training clips for 3,000 steps at the default learning rate (cosine 2e-4 ->
     5e-5) it does not fit them: latent MSE on its own clips 0.176 / 0.318 at t+1 / t+4, worse at t+4 than the
     real frames shifted by 2 px (0.20-0.22), and its predictions fade even there. With the learning rate 5x
     higher (1e-3 -> 2.5e-4) and nothing else changed, it fits them: 0.025 / 0.030, closer than a 1 px shift
     (0.062-0.069), at the real frames' brightness (0.96-1.01). The architecture can represent this motion; at
     the default rate it learns it too slowly, an optimisation limit. On the full training set (LR5: 360 clips,
     6,000 steps, 5x the rate), by the fixed rule the higher rate has no clear effect: held-out latent MSE 0.73x
     the default rate's at t+1 but 0.82x at t+4 (the rule asked for <= 0.8x at both) and 1.11x at t+8. It learns
     more of the motion (a stroke F1 at t+4 twice the copied last frame's, 0.38 against 0.19; brightness at t+4
     0.46 of the real frames against 0.06), but it soon fits its 360 training clips far better than new ones
     (training / held-out error at t+4 0.39, at the default rate 0.80), and its held-out error at t+4 was lowest
     halfway through the run. At this rate the bench's limit becomes generalisation from 360 clips. With 4x the
     clips at the same rate (D4: 1440 training clips, the same held-out clips) it stops memorising (training /
     held-out error at t+4 0.94) and its held-out error falls by a third (0.81x / 0.68x / 0.66x LR5's at t+1 / t+4 /
     t+8), though its decoded frames are dimmer beyond t+1 (MSE averages the futures it cannot yet tell apart).
     Ported as an opt-in option for a Colab A/B, `wm_lr_mult` (default 1.0 = the current schedule; tested). The
     default rate on the same 1440 clips (D1, rule fixed before the run) does not do as well: D4's held-out error
     is 0.63x D1's at t+1 and at t+4 (the rule asked for <= 0.90x at both: the 5x rate helps), and D1 stays close
     to the default rate on 360 clips (0.93x / 0.90x / 0.96x at t+1 / t+4 / t+8) while fitting even its training
     clips worse than D4 (training error at t+4 0.46 against 0.29): at the default rate the bench under-fits, an
     optimisation limit, and the data mattered once the rate was high enough to memorise. So the Colab A/B of
     `wm_lr_mult` 5.0 against 1.0 stays suggested; untested with the critics and at longer schedules, where the
     default rate might catch up. Haar CRPS at the same 5x rate (HA5, information only, as fixed since
     the MSE run did not pass): its strokes land better than at the default rate (stroke F1 at t+4 0.34 against
     0.28 in the run, 0.37 against 0.23 post hoc), its mean error falls about 20% (0.81x at t+4, just short of
     the rule's 0.8x), it keeps the brightness (0.86-1.02 of the real frames) and, unlike the MSE model at the
     same rate, it does not memorise its training clips (training / held-out error at t+4 0.84 against 0.39).
   - *Candidate fix, passes its rules on the CPU bench: multi-scale CRPS* (E5b's MS, criteria fixed before the
     run, R2 amended before any E5b result; evidence.md, "E5b"). The same two-sample rollout, scored by the CRPS
     of every latent value at four scales (the 8x8 latent grid average-pooled by 1, 2, 4 and 8), keeps the
     decoded brightness (1.18 / 0.96 / 0.72 of the real frames at t+1 / t+4 / t+8; MSE's 0.41 / 0.06 / 0.03)
     and the latents' energy (1.01 / 1.05 / 1.00). It beats MSE's distributional forecast at every horizon
     (energy score 0.77-0.81x MSE's) and keeps MSE's mean (its 4-sample average, corrected for ensemble size,
     is 1.13x / 1.06x MSE's prediction at t+1 / t+4). At t+4 it draws strokes, not dots, in 3 of 4 clips (my
     visual count; one clip shows a whole digit, in the wrong place). What it does not do is learn the motion
     better: a stroke F1 measured afterwards (not one of the fixed readings) shows that it draws as much ink as
     the real frames, yet at t+4 lands on the real strokes no more often than the energy score's fainter strokes
     or than repeating the last context frame (0.21 / 0.21 / 0.19). It shows what the model has not learned as
     plausible strokes, where MSE averages it into fading and the energy score into dots. *Opt-in*:
     `Task5Config.wm_score = "mscrps"` makes this score the world-GAN stage's anchor in place of the rollout
     MSE (`wm_samples` = 2 rollouts per context; the critics see the first; pooling by every power of two up to
     the 32x32 latent grid, an untested generalisation of the bench's 1-8 on 8x8). The default stays the MSE,
     bit for bit (checked against the previous code). Untested with the critics (run plan, step 3).
   - *Tried, worse: one noise vector per frame, shared by all tokens* (E5b's MSG and ESG, with multi-scale CRPS
     and with the energy score). Both keep the brightness but put the samples' spread into frame-wide offsets: at
     t+4 the energy of the frame-wide latent average (8x8 pooling) is 1.67x the real frames' with multi-scale CRPS and 17x with the
     energy score, against 0.83x with per-token noise (MS). Strokes in 1 of 4 clips for both (my visual count), and the brightness
     rides on those offsets (ESG's at t+4: 0.94 of the real frames in one evaluation, 0.57 in a second noise
     draw). By the fixed factor rule shared noise worsens structure. Task 5's world model already draws its
     noise per token (`cocogoat/models/world.py`): nothing to change.
   - *Tried, no better: 4 samples per context at equal compute* (E5c's MS4: 3,000 steps with 4 rollouts against
     MS's 6,000 with 2). Strokes in 1 of 4 clips at t+4 (MS: 3), an energy score 1.03-1.07x MS's and a worse mean:
     `wm_samples` stays 2.
   - *Candidate fix, by a small margin the better one: Haar CRPS* (E5c's HA, criteria fixed before the runs;
     evidence.md, "E5c"). Multi-scale CRPS's cell averages plus, at each scale, the differences between each
     cell's half-size sub-cells (left minus right, top minus bottom, diagonal minus anti-diagonal), which see
     edges and orientation that averages cannot. It passes every reading that MS passes, with strokes in 3 of 4
     clips at t+4 (my visual count; one of the three is borderline, a short bar). By the fixed rule it improves
     structure over MS, but that call rests on one evaluation draw: over the last 26 evaluations its structure
     error is 0.92x MS's (lower in 20 of 26) and its brightness at t+8 1.04 of the real frames' against MS's
     0.84. Its stroke F1 at t+4 (0.23 afterwards, measured as MS's 0.21 was; 0.28 in the run's own evaluation) is
     close to the copied last frame's 0.19: like MS, it draws what it has not learned as plausible strokes, not
     the digits where they moved. *Fix (opt-in), the suggested value*: `Task5Config.wm_score = "haar"` ("mscrps"
     is about as well supported); pooling by every power of two up to the 32x32 latent grid, untested beyond the
     bench's 8x8 (unit test `test_task5_score_anchor_each_kind_calls_its_scoring_rule`). Untested with the
     critics (run plan, step 3). Other suspect, *not tested*: the motion is
     small for the latent grid (2-4 px per frame, a quarter to half of an 8 px latent cell).
   - *On a GPU, for you to run* (`notebooks/06_world_model_loss_ab.ipynb`, *Run all*; readings C1-C5 and E1-E2
     fixed before any GPU run): the same A/B, TW (MSE) against ES (energy score) and HA (Haar CRPS, the suggested
     value), at the CPU's 6,000 steps and at 30,000, with a stroke F1 (are the decoded digits within 1 px of the
     real ones?) beside the latent scores. It answers which loss gives digits in the right place once the model is
     trained longer, and whether longer training closes the gap to the 1-2 px references.

**Not changed: the critics' R1/R2 schedules** (the latent part tested on the bench; no Task 5 run has trained
yet). D_img decays gamma
30 -> 3, the schedule on which Task 4's pixel critic stayed healthy; D_lat and D_T decay 1.0 -> 0.1, the schedule
on which Task 3's latent critic stayed healthy. Task 3's divergence was its image critic, at gamma 0.2-0.4. On the
latent-GAN bench, decaying both critics' weights 10x stalled training (Task 3 root cause 1). A third arm (L_lat)
decays only the latent critic's weight, Task 5's D_lat and D_T schedule, with the image critic held: at step 4000
it matched the held arm (FD vs decoded reals 860 vs 863; vs real images 1282 vs 1251) and was still improving at
the end of its schedule (1075, 926, 860 at steps 3000, 3500, 4000). So the image critic's decay caused the stall,
not the latent critic's, and the rule fixed before the result keeps D_lat's and D_T's decaying schedules. The
latent critic's gap and pair spread still rose as in the fully decayed arm (+3.80 and 1.01, against +2.01 and
0.57 held) without costing FD by step 4000: in a longer run, watch them. No run has tested a temporal critic
(D_T, 4-frame windows) on this schedule: in
`worldgan/metrics.jsonl`, a rising `T/d_loss` and `T/pair_std` with `T/gap` near zero is the signature to watch
(as in Tasks 1 and 3).

**Efficiency** (same results, tested): the training rollout uses a key/value cache (7 frame-passes instead of
22), and the training frames are encoded once, with their mirror images, instead of twice per step
(`precompute_latents`, default on). Estimated FLOPs per training clip and step: ~3,220 -> ~1,340 (2.4x fewer);
the frames no longer sit on the GPU (13.4 GB of uint8 frames -> 4.5 GB of fp16 latents). The whole pipeline now has
an end-to-end smoke test (fake clips, 33 s on CPU).

**Decoder fine-tuning** (the user's decision, 2 January 2027; on by default; *tested*,
`tests/test_task5_decoder_ft.py`). The world-GAN stage now has Task 3's recipe (Task 3 root cause 2 (g)): `D_img`
sees the real frames, each mirrored like its latent, against `Dec(G_img output)`, and the decoder trains with the
generators (the encoder stays frozen, so the world model's latents do not move). Its gradient from `D_img` is
rescaled at its last layer to `dec_adv` (0.1) times a reconstruction anchor's: L1 + LPIPS on posterior samples of
training frames, never of the held-out clips. Each evaluation scores the tuned decoder's reconstructions of the
first 2,000 held-out frames (`rec_fid`, `rec_psnr`, beside vae.pt's decoder's `rec_*_start`), and decodes the same
generated latents with vae.pt's decoder too: `G_img`'s frames (`dec0_image_fid_256`, `dec0_image_kid_256_x1000`)
and the world model's last predicted frames (`dec0_wm_frame_kid_t8_x1000`, t8 = the evaluation horizon); *tested*
as in Task 3. The checkpoints carry the decoder and its optimizer, and `world_gan.pt` the decoder, which
generation, the final evaluation and the SR stage's VAE round trip use. With `img_real = "decoded"` and `dec_ft`
off the stage is what it was, bit for bit (*tested*: the weights, optimizer and random states, and every metric row
of a 6-step run, against the previous code). Only `G_img`'s frames reach the decoder's adversarial gradient; the
world model's predictions are judged as latents (`D_lat`, `D_T`), so the decoder is tuned on first frames, not on
predicted ones. Cost (estimates, `bench/task5_cost.py`): +395 GFLOPs per clip and step (~1,340 -> ~1,735, 1.29x).
The anchor saves 308 MiB of activations per sample (9.6 GiB at batch 32), but only after the generator's backward
has freed its graph, and the generator's decode saves 8 MiB more per sample: the peak should stay where it was (a
CPU count, not measured on a GPU). With `precompute_latents` each step also reads 3 x batch frames (~19 MB at batch
32) from the memory-mapped frame array on the host. Nothing of this is measured on Task 5 itself.

**Expected result.** The world-GAN stage trains at batch 32 (~14 GB of activations; the frame bank drops from
13.4 GB to 4.5 GB) with up to ~2.4x more steps per hour than without the cache and the latent bank (a FLOP count:
the wall-clock gain on the GPU will be smaller wherever kernels are memory-bound). The VAE needs several times its
1.5 h at 256 px; crop training gives it ~3.5x more steps for the same FLOPs. With the resize up-sampler the seams
should be gone from the start, and the VAE should be sharper at equal steps (bench: FD 134 vs 209 at step 2000).

## Task 5 review: bottlenecks, image quality and control

Task 5 chains the earlier tasks. A VAE (Task 2's trainer) maps 256 px frames to 16x32x32 latents; a latent
generator (Task 3) makes the first frame from noise and a CLIP embedding; the world model (Task 2) rolls the latent
forward one frame at a time under the same embedding; three critics judge single latents, decoded 256 px frames and
4-frame latent windows; the SR net (Task 4) maps 256 -> 1024 px. Everything is trained from scratch; CLIP is a
frozen embedding only. Labels below: *measured* (a number from this container), *tested* (a unit test),
*proposal* (not built or not measured).

**Strengths.**
- One latent space for all stages: each part can be trained, measured and replaced on its own (decoder floor,
  first-frame quality and motion each have their own metric).
- The world model starts as "copy the last frame" (zero-initialised residual head), the right prior at 15 fps.
- Self-forcing rollouts: the critics judge frames made from the model's own predictions, which limits drift.
- Text control without text-video pairs: CLIP image embeddings in training; at generation, text embeddings
  moved into the image-embedding region (minus the mean text embedding, plus the mean image embedding).

**Weak points.**
- The VAE decoder caps image quality: every frame is a decoded latent (see "Image quality" below).
- Frames are decoded and super-resolved one at a time, so nothing ties consecutive outputs together: flicker
  can only be measured (the frame-difference metric), not prevented.
- The critics judge only outputs 3..6 of each training clip, but a generated video's frames 1-3 come from
  outputs 0..2, which get only the MSE anchor (weight decaying to 0.05) and the shared weights. The tested
  alternative (variable context, above) lost on the MSE proxy; the critics' side is untested. *Proposal* if
  the first frames look weak in a trained run: let D_lat also judge the context outputs (3 more latents per
  clip, cheap).
- Learned absolute time positions cap the window at 7 frames, and a long video's frames older than the window
  are not seen at all. Each window recomputes the EMA memory from its own first frame, which matches training,
  where every clip fits the window. Passing the full-history memory instead, as Task 2's rollout does, would give
  the model memory states it never trained on. Rotary time positions with a longer training window would
  extend the memory (`rope_time`; *proposal*, needs retraining). The generation cache cannot slide either (see
  the big-O table). The code's third memory tier, Task 2.1's surprise-gated long-term memory
  (`cocogoat/models/ltm.py`: whole past frames kept by prediction error, read by cross-attention, each slot with a
  learned embedding of its age in log-spaced buckets), is not used by Task 5; its only test (Task 2.1) was
  confounded by memorisation.
- One CLIP embedding per video conditions everything (see "Control").
- No Task 5 world model has trained yet (the OOM): every expectation here is untested at full scale.

**Training cost, and where the bottleneck moved** (*measured* component FLOPs; per-step totals estimated with
forward 1x, backward 2x, checkpoint recompute +1x; evidence.md). Per training clip and step: ~3,220 GFLOPs before,
~1,840 with the KV-cached rollout, ~1,340 with the pre-encoded latents (both *tested* to give the same results). The
rollout went from 63% of the step to 48%, and the encoder's 502 GFLOPs (27% after the cache) went to zero. What is
left: rollout 48%, 256 px decodes 24%, critics 20%, first-frame generator 8%. The rollout's share is now mostly its
own backward pass, which any trainer pays. Remaining levers, in order of size:
1. *Proposal:* `grad_checkpoint = False` saves the world-model and decoder recompute (~13% of the step). With the
   KV cache the activations without checkpointing are 1.68 GB per clip, ~54 GB at batch 32 (*measured*: the
   rollout's share fell from 2.25 to 0.81 GB), against ~14 GB with it; that may fit a 95 GB GPU next to the
   4.5 GB latent bank and the models, but transient peaks are not in this count. Keep it on for the first rerun;
   to try it, check `torch.cuda.max_memory_allocated()` over the first steps.
2. *Proposal:* the real frame decoded for D_img each step (92 GFLOPs, 7%) is a fixed function of a stored
   latent, so it could be decoded once to a uint8 memory map on disk (~27 GB with mirror images). Small gain.

**Image quality: the cap is the VAE decoder.** Every generated frame is a decoded latent, so nothing downstream can
look better than the VAE's reconstructions: rFID 51 at 256 px, blur, and seams at latent-cell rows. The VAE got
7.5k steps (1.5 h); Task 3's needed 39.5k to lose its seams.
The decoder experiments asked for on 2026-12-31 ran on CPU benches: GRN, the KL weight, a decoder-only phase and
the adversarial weight on an f8 bench VAE with Task 3's latent shape, and decoder fine-tuning against real pixels on
the f4 latent-GAN bench; `train_vae` is shared, so they apply to Task 5's VAE too: Task 3 root cause 2 (c), (f), (g).
1. Longer VAE budget (run plan step 3). Seams: the resize up-sampler, now the Task 3 and Task 5 setting (f4 and f8
   benches: no seams, and sharper at equal steps and at equal compute; Task 5 root cause 4).
2. Train the VAE on 128 px random crops of the 256 px frames (*done*, now Task 5's setting, tested): 3.5x fewer
   FLOPs per step, so ~3.5x more steps for the same compute.
   *Measured* (`bench/vae_cost.py`, per 256 px image and step, critic on, with the adaptive-weight fix below):
   425 GFLOPs with the old sub-pixel decoder, of which the VAE's own forward and backward is 55%, LPIPS-VGG 28%,
   the EQ term 8% and the critic 9%; on CPU the VAE takes 67% of the time (its depthwise convolutions and norms
   do little arithmetic per byte). With the resize decoder (item 1): 497 GFLOPs, the VAE 60%. (A first version
   said 895 GFLOPs and 71%: torch's FLOP formula for convolution backward leaves out `groups`, so it counted each
   depthwise weight gradient C times over; the bench now counts it correctly.) On 128 px crops: 142.9 GFLOPs with
   the critic on and 113.2 before it (458.6 for whole frames), so 3.5x and 4.1x fewer. The critic is built at the
   crop size, which drops only its top stage, so it keeps most of its cost. The encoder and decoder are ConvNeXt
   blocks with per-pixel LayerNorm; only the one attention block at the lowest resolution sees a different image
   size (16x16 instead of 32x32 tokens). `Task2Config.vae_crop` (0 = whole frames) builds the critic at the crop
   size; evaluation, samples and latent statistics use whole frames.
   *Bench* (64 px VAE, 32 px crops with 4x the steps so the schedules match by fraction, against V0; FLOPs
   counted per part; evidence.md): at equal compute (crop step 4000 vs V0 step 1000, both before the critic
   starts) 25.01 dB vs 20.43, LPIPS 0.072 vs 0.187, FD 92 vs 463. With the critic on, crop step 7000 (0.94x the
   compute of V0's step 2000) gives 27.50 dB, LPIPS 0.035, FD 20 against V0's 22.03, 0.126 and 209. The arms are
   close at equal step counts, so the gain is the optimiser steps. One seed. The bench's 16x16 latent becomes
   8x8 on crops, the same halving as Task 5's 32x32 to 16x16. On the GPU the speed-up can be smaller than the
   FLOP ratio, because small images use it less efficiently (not measured). Task 3's VAE now trains on crops too
   (32 of 64 px): on an f8 bench, the same halving to 4x4 latents, the lead is smaller but holds at equal compute
   (19.5 vs 19.1 dB, LPIPS 0.197 vs 0.229, FD 228 vs 396; Task 3 root cause 2(e)).
   Also *measured*: on Colab the critic's start lowered the rate from 1.83 to 1.27 it/s (+44% time per step).
   - Part of the cause, found and fixed (*tested*). The critic phase added 83 GFLOPs per image (386 -> 469,
     +22%), not the ~10% an earlier version of this report said: that count left out the adaptive weight. Its
     two `autograd.grad` calls ran the backward passes through LPIPS-VGG and the critic a second time, on top of
     `loss.backward()`: 44 GFLOPs, the largest critic-phase part.
   - The fix: `vae_backward` takes each loss's gradient at the reconstruction once. It reads both last-layer
     gradients from them through the last layer alone, then sends the combined gradient on into the VAE.
     Tested: the same weight and parameter gradients, with one pass through LPIPS and the critic instead of
     two (a mutation that drops the adversarial gradient fails the test).
   - The critic phase now adds 39 GFLOPs (+10%): 425 instead of 469 per image, and 7% less CPU time in the
     same bench run. It is in `train_vae`, so the VAE stages of Tasks 2, 3 and 5 all get it.
   - *Expected* on Colab: ~9% faster critic-phase steps (~1.27 -> ~1.4 it/s), if those passes ran at the step's
     average speed. This is an estimate; the `it_per_s` in the VAE log will tell.
   - Still unexplained: time +44% against FLOPs +22%. So the critic parts run below the rest of the step's
     efficiency (~23 TFLOP/s of matmul/conv work before the critic, ~19 after). Candidates, not checked: the
     double-backward-safe attention in the critic (no fused kernel), DiffAugment's memory-bound ops, the R1/R2
     pass.
   - To find out (*added*, tested): with `{"vae_stage": {"vae_profile_steps": 20}}` in Task 5's `OVERRIDE`,
     `train_vae` profiles 20 steps before the critic starts and 20 after it. It writes `profile_critic_off.txt`
     and `profile_critic_on.txt` (ops sorted by GPU time, with ms per step) in the VAE folder. Task 3 takes the
     same through `--override` on the command line. Comparing the two tables shows which ops take the extra time.
3. Train the SR on decoded frames: input decode(encode(real 256 px frame)), target the real 1024 px frame. In
   Task 5 the SR only ever sees decoder outputs, which carry the decoder's own errors (lost fine texture, seams on
   its 8 px latent cells). Its SR is trained on degrade() of real frames instead: a mild blur (sigma <= 1.2 px at
   1024 px, so <= 0.3 px at 256 px) plus noise. Training on the degradation the model will meet is the idea of
   Real-ESRGAN (Wang et al., arXiv 2107.10833); it matches the open Task 4 question (patch FID 25.2 vs FID_1024
   11.4). *Built and tested*, off by default because no A/B exists yet (none is possible on CPU: no
   high-resolution data here):
   - `Task5Config.sr_mapped_prob`: the fraction of each SR batch whose input is the VAE round trip (average
     pool to 256 px, encode, decode) instead of degrade().
   - Training on those inputs is tested, and with the option at 0 the training batches are unchanged (tested).
     A one-time pass maps the bank; at 8,550 frames that is ~1.7 GB of uint8 on the GPU, and an estimated well
     under a minute.
   - The SR validation now always scores mapped inputs too (`psnr/lpips_sr_mapped` against
     `*_bicubic_mapped`). So a run at the default 0 already measures the gap: the SR's gain over bicubic on
     decoded inputs, next to its gain on degrade() inputs.
   - *Expected* with 0.5: lower `lpips_sr_mapped` and sharper 1024 px frames at generation (`image_fid_1024`),
     for at most a small loss on clean inputs. The size of the effect is unknown.
4. Flicker: decoder and SR run per frame. The final evaluation already compares the mean absolute frame
   difference of generated and real clips (`video_mean_abs_frame_diff_*`); excess over real is flicker.

**Big O** (N tokens per frame = 256, d = width, L = depth, W = window = 7, c context, k new frames, F = one
frame-pass = O(L (N d^2 + N^2 d)); spatial attention is quadratic in N):

| quantity | before | now / proposal |
|---|---|---|
| training rollout | (k c + k (k - 1) / 2) F = 22 F | (c + k - 1) F = 7 F (KV cache, done) |
| real latents per step | 2 B T encoder passes | none (latent bank, done) |
| frame bank memory | n x 3 x 256^2 bytes (13.4 GB) | n x 2 x 16 x 32^2 x 2 bytes (4.5 GB) |
| video of T frames | O(T W F): the cache cannot slide with learned absolute positions | O(T F) with rotary time positions + a window (`rope_time`, an existing option; proposal: needs retraining) |
| inference per 1024 px frame (measured: 460.7 GFLOPs) | SR 62%, world model 28%, decode 10% | SR's last x2 stage is 54% of the SR; a 1x1 instead of 3x3 conv before its pixel shuffle would cut 24% of the SR (proposal, risky: each 2x2 output block would then come from one input pixel, the structure behind the VAE's periodic seams). Nearest x2 + 3x3 conv (`SRConfig.up = "resize"`, *built and tested*: the same FLOPs as today's 3x3 + shuffle, a quarter of its weights) tied on sr_bench at step 1000 but drew row seams at its 2 and 4 px cells, so the SR keeps sub-pixel up-sampling (Task 5 root cause 4) |

At ~0.46 TFLOPs per 1024 px frame, generation should take a fraction of a second per frame on a current GPU (an
estimate, not measured), so it is practical; the training budget is what limits quality.

**Control over the output** (all *proposals*). Today one CLIP embedding per video fixes content, style and the
motion's conditioning together: expression, colours, strokes and background cannot be set separately.
1. Attribute directions in CLIP space, at no training cost: c' = normalise(c + a (CLIP("smiling face") -
   CLIP("face"))). It works to the extent that the generator responds smoothly to c, which can be measured
   (CLIP similarity of the output to the attribute text, as a function of a).
2. Conditions computed from the frames themselves, so no labels are needed: a colour palette (k-means colours) for
   colours, an edge map (Canny) for strokes and layout, the global motion between frames (phase correlation) for
   camera motion in the world model. Each becomes an extra conditioning input and needs retraining; each has a
   direct metric (palette distance, edge F1, motion error).
3. Style apart from content: condition on a second embedding taken from another frame of the same clip (same
   style and lighting, different pose); at generation it can come from a reference image. To be confirmed on a
   bench before relying on it.
4. For anime data specifically: flat colours and clean line art make decoder blur and seams more visible than on
   natural video, so the decoder items above matter more there.
5. Plan in embedding space, render in latent space (the user's direction, 2026-12-31). A small causal transformer
   predicts a per-frame CLIP-embedding trajectory: one token per frame, so a long history is cheap (7 frames x
   256 tokens today = 1,792 tokens = 1,792 frames at one token each). G_wm renders each frame from its planned
   embedding and its short window of latents, which keeps details consistent from frame to frame. Text prompts and
   events would enter the plan through CLIP's text encoder with the gap correction Tasks 4 and 5 already use
   (`text_conditions`); a language model could write them, as Genie 3 takes text "world events" (allowed: the
   user ruled that a language model fits the rules, since it generates words, not images). Needs per-frame
   embeddings in the latent bank,
   per-frame conditioning in G_wm (today one embedding per clip) and the planner. Risk: CLIP embeddings ignore
   much detail and change little within a shot, so the plan carries scene content and events, and consistency
   still rests on the renderer's window. Untested; after the image framework works.

## Cross-cutting fixes

- Critic head in fp32 and logging of the logit level and pair spread (ca72dff).
- lpips ships its calibration weights in the legacy torch format, which torch >= 2.6 refuses under the
  weights_only default; build_lpips loads them explicitly (tested).
- Task 2's copy-last-frame baseline used real pixels (49 dB at t+1, unreachable for any latent model, since the
  VAE alone tops out at 30 dB); it now decodes the copied latent with the same VAE.
- Task 3 evaluations report the decoder ceiling at the evaluation's own sample size (vae_floor_*).
- Optional asymmetric VAE (`VAEConfig.decoder_channels/decoder_blocks`): a wider decoder with the same latent
  space, as in Zhu et al., "Designing a Better Asymmetric VQGAN for StableDiffusion" (arXiv 2306.04632), where a
  heavier decoder gives more detailed recovery while the encoder is kept.
- Resuming (all stages): a checkpoint from another architecture is archived and the stage starts over, with
  every module checked before anything is loaded. Before, `load_compatible` could leave a "fresh" start
  half-loaded: a strict `load_state_dict` copies the matching tensors before it raises (tested). The VAE stage
  now uses it too; it used to crash on such a checkpoint (tested).
- VAE stage (`train_vae`, shared by Tasks 2, 3 and 5): the adaptive weight no longer repeats the backward
  passes through LPIPS-VGG and the critic (`vae_backward`; tested: the same weight and gradients). Steps with
  the critic on cost 425 instead of 469 GFLOPs per 256 px image (Task 5 review, "Image quality" item 2).
- Best checkpoints (Tasks 1 and 3): the final evaluation (50k samples) no longer competes with the periodic ones
  (10k) for "best". FID falls with the sample count (Task 1 on Colab: 42.2 at 10k vs 40.3 at 50k for one
  checkpoint), so a final model up to about that much worse could replace the best checkpoint (reproduced in
  the smoke tests with 32 vs 128 samples: the final took the best's place). Both are now exported with full
  evaluations; Task 3 gains Task 1's export of the best checkpoint (G_ema_best.pt, samples/best*.png). Task 4
  compares at equal sample counts and was not affected.
- Tasks 4 and 5: a second feature space for the final Frechet distance (CLIP B/32, `fd_clip_1024`), since
  Inception FID can move with ImageNet class statistics alone (Task 4, measurement caveat). Task 4 now also has
  an end-to-end smoke test.

## Benches

All in `postmortem/bench/` (CPU, one thread per run): `wm_bench.py` + `wm_posthoc.py` + `wmshow.py` (Task 2
proxy), `gan_bench.py` + `show.py` (Task 1), `lgan_bench.py` + `lshow.py` (Task 3), `vae_bench.py` +
`vae_export.py` + `seam_check.py` (VAEs), `sr_bench.py` (Task 4). Data: Moving MNIST, and the public Hugging Face
dataset huggan/anime-faces (21,551 faces at 64 px, scraped from getchu.com according to its card; exact duplicates
removed). Its card gives the license as cc0-1.0 in the header but "unknown" in its metadata, so treat the license
as unconfirmed: the benches only measure on it, and none of it is in the repository. None of the user's data was
used.

Resumes: four container restarts and one out-of-memory kill interrupted bench runs. Until 2027-01-01 the
latent-GAN, VAE and pixel-GAN benches resumed one step late: one update fewer per resume, and each later step drew
the previous step's random numbers. Fixed (ae3704b, 93957d2); tests now compare a resumed run with the
uninterrupted one bit for bit. The runs resumed before the fix (F1, F2, L_def, L_hold, L_lat, V_resize, C0-C2)
each lost one or two of their thousands of updates (evidence.md, under E3). I keep their verdicts, since that is
far below what the readings measure. The same tests found that `gan_bench.py` could not build its generator after
the Task 1 port (every run of it predates the port) and that `vae_bench.py` stopped after step 0 without
`--stop_at` (every run since passed one); both are fixed.
