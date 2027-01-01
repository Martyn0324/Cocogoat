# Post-mortem A/B: the world model's loss on a T4 GPU (MSE, energy score, Haar CRPS)

**Question.** Task 5's world model fades: trained with MSE, it predicts the average of the futures it cannot tell
apart, and on the CPU bench its predicted digits dim to near black within 4 frames. An energy-score loss (a proper
scoring rule for distributions; Gneiting & Raftery 2007) trains the model's noise to carry that uncertainty, so each
sample stays sharp. On the CPU bench (6,000 steps, `postmortem/evidence.md`, "E5") the energy-score arm kept the
latents' energy and scored a better energy score, but at t4 its digits were recognisable in only 1 or 2 of 4
clips, and both arms were
far from what the data allow: the bench's dynamics are deterministic, and true frames shifted by 2 px score a
latent MSE of ~0.21 where the MSE model scores 0.56 at t4. The world model looks under-trained whichever loss.
On the CPU, the Haar CRPS (E5c) kept the brightness best (0.99 / 0.88 of the real frames' at t4 / t8, against ES's
0.48 / 0.35) with ES's energy score; it is the setting suggested for Task 5 (`Task5Config.wm_score = "haar"`).
This notebook runs the A/B on a GPU, at the CPU's schedule and 5x longer.

**How to run.** `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all` and allow Google Drive
access when cell 1 asks: nothing else is needed. Optional, first: upload `wm_bench_vae.pt` (the CPU runs' VAE, sent
with the notebook) to `MyDrive/Cocogoat/`, so the 6,000-step runs are also checked against the CPU runs; without
it, cell 5 trains a VAE on the GPU (30 minutes) and skips that check. Cell 8 prints a summary in plain words (each
verdict with the numbers it rests on), shows the figures and downloads `wm_loss_ab_results.zip`. After a
disconnect, *Run all* again: finished runs are skipped, an interrupted run resumes from its last checkpoint, and a
run that failed is retried (cell 7 reports a failure and goes on with the other runs, so cell 8 always runs).
To send the results back: paste the summary (also `RUN_DIR/summary.txt`), or send the zip.

**What runs.** `postmortem/bench/t5_mse_only.py --device cuda`: coloured Moving MNIST at 64 px (2 digits, constant
speed, elastic bounces; 360 training clips, 40 held-out clips drawn with MNIST-test digits), the rehearsal VAE
(8x8x16 latents; the CPU runs' file, or one trained here), and Task 5's world model at a small size (4.6 M
parameters), 4 real context frames, 4 trained rollout positions, evaluated 8 frames ahead. Arms:

| Arm | Loss | Samples per context |
|---|---|---|
| TW | MSE on the rollout and on the context's next-frame predictions | 1 |
| ES | energy score on both (`cocogoat.losses.energy_score`) | 2 |
| HA | Haar CRPS on both (`cocogoat.losses.haar_crps`: the CRPS of every cell average after 1/2/4/8 average pooling, plus the three differences between half-size sub-cells at each scale) | 2 |
| MS (optional; cell 4, one line) | multi-scale CRPS on both (`cocogoat.losses.multiscale_crps`: the cell averages alone) | 2 |

Each arm runs 6,000 and 30,000 steps (batch 16; lr cosine 2e-4 to 5e-5 and beta2 0.9 to 0.99 over each run;
Adam beta1 0). Every 100 steps it logs held-out latent MSE per horizon, decoded brightness against the real
frames', and the stroke F1; every 500 steps a 4-sample ensemble (its mean's MSE, spread and energy score;
the report corrects the mean's MSE for ensemble size).

**Readings** (fixed 2027-01-01 ~07:55 UTC before any GPU run; `postmortem/CHECKPOINT.md`), from each finished
run's final evaluation, ES against TW at the same schedule:
- C1: ES's energy score is lower at every horizon;
- C2: stroke F1 at t4, ES minus TW: >= +0.05 favours ES, <= -0.05 favours TW;
- C3: ES's 4-sample mean, corrected for ensemble size, within 1.15x TW's latent MSE at t1 and t4;
- C4 (each arm): decoded brightness >= 0.7 of real at t1, t4 and t8; C5 (each arm): training / held-out latent
  MSE at t1 >= 0.8 (below: memorising);
- verdict: ES better if C1 holds, C2 favours ES and C3 holds; TW better if C2 favours TW or C3 fails;
  otherwise no clear winner. Longer training helps an arm if its 30,000-step latent MSE is <= 0.8x its 6,000-step
  one at t1 and t4.

**Optional arm MS** (added 2027-01-01 ~09:00 UTC, after MS passed the CPU bench's readings: `postmortem/evidence.md`,
"E5b"; it kept the brightness where ES faded, with the same stroke F1 at t4). MS against TW: C1-C5 as above, with
MS in ES's place. MS against ES, fixed before any GPU run of MS: E1, stroke F1 at t4: a difference of >= 0.05
favours the higher; E2, a run's energy score is "not worse" if it is <= 1.05x the other's at every horizon. A run is
better if E1 favours it and its energy score is not worse; on an E1 tie, the run that holds C4 while the other fails
it is better; otherwise no clear winner. Each MS run costs about as much as the ES run of the same schedule.

**Arm HA** (added 2027-01-01 ~17:18 UTC, before any GPU run of HA; on by default). HA against TW: C1-C5 as above,
with HA in ES's place. HA against ES, and against MS if it runs: E1 and E2 as for MS against ES. My prediction,
from the CPU runs (stroke F1 at t4: TW 0.04, ES 0.21, HA 0.23-0.28 across two noise draws; brightness at t4: TW
0.06, ES 0.48, HA 0.99): HA better than TW, and better than ES (by E1, or by C4 on an E1 tie); HA against MS not
clear (same brightness class, stroke F1 0.02-0.07 apart).

**How much C4 moves between noise draws** (information, added 2027-01-01 after the CPU runs; the readings above
are unchanged). On the CPU bench, two evaluations of the same weights on the same clips with different noise draws
gave brightness ratios up to 0.06 apart for ES and up to 0.17 apart for MS (`postmortem/evidence.md`, "How stable
the brightness reading is"). A C4 result decided by a brightness close to 0.7 may not repeat with another draw.

**Stroke F1** (`cocogoat.metrics.video.stroke_f1`). Decoded pixels whose brightest channel exceeds 0.25 are ink
(every digit is drawn with one channel at full intensity). Precision: predicted ink within 1 px of real ink;
recall: real ink within 1 px of predicted ink; F1 is their harmonic mean (0 for a frame with no ink). Both sides
are decoded, so the VAE's own blur does not count against the world model. References on the held-out clips:
copying the last context frame scores 0.62 / 0.19 / 0.10 at t1 / t4 / t8; true frames shifted by 1 px 0.97, by
2 px ~0.8.

**Outputs** (`RUN_DIR`, default `MyDrive/Cocogoat/runs/wm_loss_ab/`): `<arm>_<steps>.json` (all evaluations) and
`.txt` (the full log), `<arm>_<steps>_rollout_<step>.png` (4 held-out clips: real, decoded real, decoded context +
prediction), `<arm>_<steps>.pt` (final model), `timing.json` (the smoke test's seconds per step), `summary.txt`
(the verdicts and key numbers in plain words), `report.md` (the summary, then every table and reading) with
`curves_<steps>.png`, `rollouts_<steps>.png` and `t4_zoom_<steps>.png` (made by `postmortem/bench/wm_ab_report.py`),
and `wm_loss_ab_results.zip` (all of these but the `.pt` files).

**Time.** Cell 6 measures it with a 300-step smoke test per arm (saved, so a rerun skips it). Estimate before any
GPU run (unverified): 50 GFLOP per TW step and about 100 per ES or HA step (on the CPU an HA step took as long as an
ES step); a model this small runs far below a T4's peak, so roughly 1.5-5 h for the six runs; MS adds as much as
ES. GPU runs are not bit-identical to the CPU's (other random streams and kernels): at 6,000 steps with the same
VAE file their numbers should be close to the CPU runs', which the report shows side by side.
