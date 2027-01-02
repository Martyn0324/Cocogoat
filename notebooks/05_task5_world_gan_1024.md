# Task 5: latent world-GAN, one model for images and videos at 1024 px

**Goal.** A single system that makes a still image with the world model OFF, or a video with the world model ON. It combines the latent GAN (Task 3), the world model (Task 2) and super-resolution (Task 4). Data: Inter4K clips at 15 fps; latents at 256 px, frames upscaled to 1024.

**Idea.** Task 2's world model is deterministic. Trained with MSE, it predicts the *average* future, which blurs and drifts. Here the world model becomes a **stochastic generator**:
- noise tokens are fed in at every frame;
- a **temporal critic** judges whether a predicted next frame is a plausible continuation;
- **self-forcing** trains it on its own rollouts, so it learns to recover from its own errors.

## Architecture

```mermaid
flowchart LR
  P["prompt / CLIP ViT-L/14 embedding"] -.-> GI & GW
  subgraph Img["image mode (toggle OFF)"]
    Z["noise"] --> GI["G_img<br/>latent generator (Task 3)"] --> Z0["latent z_0 (32x32x16)"]
  end
  subgraph Vid["video mode (toggle ON)"]
    Z0 --> GW["G_wm: space-time transformer (Task 2)<br/>+ EMA memory + per-frame noise tokens<br/>+ adaLN(prompt)"]
    GW --> ZT["z_1 ... z_T"]
    ZT -->|autoregressive| GW
  end
  Z0 & ZT --> DEC["VAE decoder (fine-tuned)"] --> F256["256 px frames"] --> SR["SR x4"] --> OUT["1024 px image / mp4"]
```

## Critics and training

```mermaid
flowchart TB
  subgraph Critics["three RpGAN + R1/R2 critics"]
    DL["D_lat: single latent<br/>real vs G_img output and G_wm predictions"]
    DI["D_img: real frame vs Dec(G_img output)"]
    DT["D_T temporal: window z(t-3..t) + z(t+1)<br/>real continuation vs predicted"]
  end
  CTX["4 real context frames"] --> RO["self-forcing rollout, 4 steps"] --> DT & DL
  RO --> MSE["MSE anchor to true future<br/>and to the next real frame inside the context<br/>weight 1.0 to 0.05 (critics take over)"]
  OT["OT penalty on G_img"] --> GSUM
  DL & DI & DT & MSE --> GSUM["G_img + G_wm update, EMA"]
  DI -.->|"its gradient on Dec(G_img output), scaled by w"| DD
  AN["anchor: L1 + LPIPS on posterior samples<br/>of training frames"] --> DD
  DD["decoder update (AdamW 2e-5, encoder frozen)<br/>w = dec_adv x |grad anchor| / |grad adv| at its last layer"]
```

Image batches and clip batches are mixed in one run, so the same generator serves both modes.

## Measurement

- Image mode: FID, KID, precision and recall at 1024 px, plus CLIP score.
- Video mode: per-horizon PSNR, SSIM and LPIPS against held-out clips, with the copy-last-frame baseline.
- mp4 and GIF videos.
- With the fine-tuned decoder, each world-GAN evaluation also scores its reconstructions of held-out frames
  (`rec_fid`, `rec_psnr`), beside those of the VAE's own decoder (`rec_fid_start`, `rec_psnr_start`), and decodes
  the same generated latents with the VAE's own decoder: `G_img`'s frames (`dec0_image_fid_256`,
  `dec0_image_kid_256_x1000`) and the world model's last predicted frames (`dec0_wm_frame_kid_t8_x1000`; t8:
  `EVAL_HORIZON`).

## After the post-mortem (December 2026)

The world-GAN stage ran out of GPU memory at the first batch (3.1 GB of saved activations per clip). It now
recomputes world-model and decoder activations in the backward pass (0.43 GB per clip), rolls out with a
key/value cache, and encodes the training frames once instead of every step (`precompute_latents`): about 2.4x
fewer FLOPs per step, and 4.5 GB of latents on the GPU instead of 13.4 GB of frames. The world model's first
predictions in a generated video are now trained too (`wm_mse_ctx` in the logs). Use a new `RUN_DIR` and give the
VAE stage a much longer budget than 1.5 h: it reached 7.5k steps, and its blur and seams cap the quality of every
frame (on the old folder, a higher VAE_HOURS would reuse the finished 1.5 h VAE). The new VAE up-samples by
resize-convolution: on a 64 px bench it had no latent-cell seams and was sharper at equal compute. It also trains
on 128 px crops of the frames, 3.5x fewer FLOPs per step; on the bench, crops with the same compute were far
sharper than whole images (evaluation always uses whole frames).

The SR stage trains on degraded real frames but, at generation, upscales decoder outputs. Its validation now
also scores the VAE's round trips of held-out frames (`lpips_sr_mapped` vs `lpips_bicubic_mapped` in
`sr/metrics.jsonl`), which measures that gap. Cell 8 is an optional A/B, off by default: a second SR stage
trained half on those round trips (`sr_mapped_prob = 0.5`, experimental) with its own final evaluation, reusing
the VAE and world GAN. Details: `postmortem/postmortem.md`, Task 5 and the Task 5 review.

On a small CPU rehearsal of this stage (coloured Moving MNIST, the first time this world model trained), the
world model did not learn the digits' motion: with the critics in charge its frames kept texture but not the
dynamics, and with their gradient capped (`wm_adv_cap`, tested, off by default, not recommended) its
predictions shrank toward the mean latent and faded to black (post-mortem, Task 5 root cause 10; still under
investigation). Beating copy-last-frame in latent MSE does not show learned motion: in these normalised latents,
shrinking the last frame toward the mean beats copy at every horizon. So in `worldgan/metrics.jsonl` compare
`wm_latent_mse` with `shrunk_copy_latent_mse` (the last frame times a factor fitted on training clips) and
`zero_latent_mse` (the mean), and check `wm_latent_energy` (near 1 = predictions keep the real frames' energy,
near 0 = fading to the mean). The log line shows `wm_latent_energy_t8`.

Option (January 2027): `OVERRIDE = '{"wm_score": "haar"}'` trains the world model on a Haar CRPS over 2
rollouts per context instead of the MSE (the CRPS of every latent value after average pooling and of the
differences between each cell's half-size sub-cells, at every scale). A proper scoring rule is minimised by the
distribution of futures, not by their mean, so the samples need not shrink. On the post-mortem's CPU bench (no
critics) the MSE world model's decoded frames kept 3% of the real brightness at t+8 and this one's 88%, but its
strokes were no better placed: it draws what it has not learned as plausible strokes (post-mortem, Task 5 root
cause 10). `"mscrps"` (the multi-scale CRPS, without the differences) did nearly as well (72%). Untested with the
critics. It logs `wm_score` beside `wm_mse` (the first sample's MSE). The generator step runs the world model on
twice the contexts: if memory runs out, add `"batch": 16`.

Option (January 2027): `OVERRIDE = '{"wm_lr_mult": 5.0}'` trains the world model at 5x the stage's learning rate
(both ends of its cosine); the image generator and the critics keep theirs. On the post-mortem's CPU bench (no
critics, MSE anchor) the world model fitted 16 clips only at 5x; at 5x it memorised 360 training clips, and with
1440 it did not and its held-out error fell by a third; at the default rate the same 1440 clips left its held-out
error about 1.6x as high (post-mortem, Task 5 root cause 10, D1). Untested with the critics: an A/B against `'{}'`,
in a second folder. It logs `wm_lr` beside `lr`. Set it when a run starts: a run
resumed with another value starts the world-GAN stage afresh (its checkpoint is archived).

## Decoder fine-tuning (2 January 2027)

**What changed.** The image critic `D_img` now sees the real frames (`img_real = "pixels"`, each mirrored like
its latent) against `Dec(G_img output)`, and the decoder trains with the generators (`dec_ft`; the encoder stays
frozen, so the latents the world model learns do not move). The decoder's gradient from `D_img` is rescaled at its
last layer to `dec_adv` (default 0.1) times a reconstruction anchor's gradient (L1 + LPIPS on posterior samples of
training frames, as in the VAE's own training), and the anchor's gradient is added. This is Task 3's recipe
(notebook 03's guide, "Decoder fine-tuning"); the user extended it to Task 5 on 2 January 2027.

**Why, and what is known.** The decoder caps the quality of every frame. On the post-mortem's CPU bench (Task 3,
single images) the fine-tuned decoder reconstructed held-out images 21-26% better in FD but decoded generated
latents 14-21% worse. On Task 5 nothing is measured: not at this scale, not with the world model or the SR stage.

**What to watch.** In `worldgan/metrics.jsonl`: `rec_fid` / `rec_psnr` against `rec_fid_start` /
`rec_psnr_start` (the decoder must not get worse at reconstruction), and `image_fid_256` as before. Beside it,
`dec0_image_fid_256`: if `image_fid_256` stays above it, the tuned decoder renders `G_img`'s frames worse than the
VAE's own decoder would (the Task 3 bench's pattern); `dec0_wm_frame_kid_t8_x1000` against
`wm_frame_kid_t8_x1000` does the same for predicted frames, which the decoder is not tuned on.

**Using the results.** `worldgan/world_gan.pt` holds the tuned decoder (key `decoder`). `WorldGANSystem`
(generation and the final evaluation) decodes with it, and the SR stage's VAE round trip (`sr_mapped_prob`, the
`*_mapped` validation) uses it when `world_gan.pt` exists before the SR stage runs (in a full run it does). A
world-GAN checkpoint saved before this change is resumed with the fine-tuning starting from that step.

**Cost** (estimates, `postmortem/bench/task5_cost.py`). Each step gains an anchor batch (an encoder pass, a
decoder pass with gradients, LPIPS at 256 px) and the decoder's weight gradients, and drops the two decodes of real
frames: ~1,735 GFLOPs per clip against ~1,340 (1.29x), so about 22% fewer steps in the same `GAN_HOURS`. The
anchor's activations (~9.6 GiB at batch 32) come after the generator's backward has freed its own, so the peak
memory should not rise. GPU time and memory are not measured.

**Turning it off.** `OVERRIDE = '{"img_real": "decoded", "dec_ft": false}'` runs the frozen-decoder stage as
before.
