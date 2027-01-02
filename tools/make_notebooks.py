"""Generate the Colab notebooks in ``notebooks/`` from a single template.

Every notebook shares the same header (mount Drive, clone/update the repo branch,
install extras) and then runs one ``python -m cocogoat.tasks.<task>`` command whose
outputs (checkpoints, metrics, samples, logs, errors) go to Google Drive, so runs
resume automatically after a Colab disconnect.

Run:  python tools/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = "https://github.com/Martyn0324/Cocogoat.git"
BRANCH = "claude/cocogoat-revival-glfnmz"
ROOT = Path(__file__).resolve().parents[1]

HEADER_MD = """# Cocogoat 2026 - {title}

{description}

**How to run:** `Runtime -> Change runtime type -> G4 (RTX PRO 6000)`, set the budgets in the settings cell (5),
then `Runtime -> Run all`.
Keep this tab open (Colab Pro stops idle/closed sessions). Everything is written to
`MyDrive/Cocogoat/runs/...`; if Colab disconnects, just *Run all* again - training resumes from the last checkpoint.
You do not need to inspect results: metrics, sample grids and logs are saved to Drive for analysis."""

SETUP_CELLS = [
    """# 1) Mount Google Drive (outputs + datasets live there)
from google.colab import drive
drive.mount('/content/drive')""",
    f"""# 2) Get / update the code (public repo, branch {BRANCH})
import os, subprocess
REPO, BRANCH = "{REPO}", "{BRANCH}"
if not os.path.exists('/content/Cocogoat/.git'):
    subprocess.run(['git', 'clone', '-b', BRANCH, '--depth', '1', REPO, '/content/Cocogoat'], check=True)
else:
    subprocess.run(['git', '-C', '/content/Cocogoat', 'fetch', '--depth', '1', 'origin', BRANCH], check=True)
    subprocess.run(['git', '-C', '/content/Cocogoat', 'reset', '--hard', 'FETCH_HEAD'], check=True)
print(subprocess.run(['git', '-C', '/content/Cocogoat', 'log', '-1', '--oneline'], capture_output=True, text=True).stdout)
os.chdir('/content/Cocogoat')""",
    """# 3) Extra packages (torch/torchvision/transformers come with Colab)
!pip -q install -r /content/Cocogoat/requirements-colab.txt
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Colab Secrets are only readable from the notebook kernel: export HF_TOKEN for the training subprocesses
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    print('HF_TOKEN exported')
except Exception as exc:
    print('No HF_TOKEN secret (only needed for gated Hugging Face datasets):', type(exc).__name__)
os.environ['PYTHONUNBUFFERED'] = '1'""",
]


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def notebook(title: str, description: str, run_cells: list[str]) -> dict:
    cells = [md_cell(HEADER_MD.format(title=title, description=description))]
    cells += [code_cell(c) for c in SETUP_CELLS]
    cells += [code_cell(c) for c in run_cells]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "G4", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


NOTEBOOKS = {
    "00_probe.ipynb": notebook(
        "Probe (environment, data, datasets, pretrained weights)",
        "Short run (~15-25 min). Checks the GPU, benchmarks a few kernels, inspects your datasets in `MyDrive/Python/Projects/GANs/` (and `MyDrive/Cocogoat/data/` if present), "
        "lists candidate Hugging Face datasets and tests every pretrained-weight download the project needs. "
        "Writes `MyDrive/Cocogoat/runs/probe/report.md` (+ preview images).",
        [
            """# 4) Optional: a Hugging Face token (Colab 'Secrets' panel, name HF_TOKEN) is only needed for gated datasets.
!python -m cocogoat.tasks.probe --data_dir /content/drive/MyDrive/Python/Projects/GANs /content/drive/MyDrive/Cocogoat/data --out /content/drive/MyDrive/Cocogoat/runs/probe""",
            """# 5) Show the report
from IPython.display import Markdown, display
display(Markdown(open('/content/drive/MyDrive/Cocogoat/runs/probe/report.md').read()))""",
        ],
    ),

    "01_task1_gan64.ipynb": notebook(
        "Task 1: modern GAN at 64x64",
        "R3GAN objective (RpGAN + R1 + R2) with normalization-free depthwise-separable blocks and self-attention, "
        "trained on your Genshin fan-art set (`Complete_dataset.npy`, 45,935 images) with CLIP k-means pseudo-classes "
        "(cluster-conditioned GAN) against mode collapse. Budget: ~3.5 h of training + ~10 min data prep + final eval. "
        "Outputs: the settings cell's `RUN_DIR` (default `MyDrive/Cocogoat/runs/task1_v3/`).",
        [
            """# 4) GPU smoke test (tiny model, ~10 steps, always from scratch). The first run also converts the 11 GB
#    float64 file into a 1.4 GB uint8 cache (MyDrive/Cocogoat/cache) - a few minutes, reused by every later run.
!python -m cocogoat.tasks.task1_gan64 --smoke --dataset genshin --run_dir /content/drive/MyDrive/Cocogoat/runs/task1_smoke --force""",
            """# 5) Settings - edit freely. HOURS = training time budget (evaluation/data time not included).
#    Raising HOURS later on the same RUN_DIR continues training from the last checkpoint.
#    The first 3.5 h run (runs/task1) diverged after ~2.4 h; the fixed recipe (gamma floor 1.0, divergence guard,
#    evaluation every 20 min) should start in a NEW folder, otherwise it would resume from the diverged weights.
HOURS = 3.5
# Post-mortem rerun (fp32 critic head; logs logit_mean / pair_std): a NEW folder. runs/task1_v2 holds the run
# that collapsed after ~9k steps: on that folder this run would be skipped or continue from collapsed weights.
RUN_DIR = '/content/drive/MyDrive/Cocogoat/runs/task1_v3'
# Transitional conditioning (Shahbazi et al. 2022, against within-class collapse): the class input is phased in
# between 10% and 30% of HOURS; the critic scores images with and without the class, with separate losses.
# 32 px bench, one seed: FD 466 with it vs 609 without at the end, no collapse in either arm. '{}' turns it off
# (then this run tests the fp32 critic head alone). If this run collapses again, rerun in a new RUN_DIR with
# '{"cond_transition": [0.1, 0.3], "mbstd_same_class": true}': each group of the critic's minibatch statistic then
# holds one class, so the critic can see a class collapsing to one image (postmortem, Task 1, candidate 2).
OVERRIDE = '{"cond_transition": [0.1, 0.3]}'""",
            """# 6) Training (resumes automatically after a disconnect). At the end both the final model and the best
#    checkpoint seen during training are evaluated on 50k samples (G_ema_final.pt / G_ema_best.pt).
!python -m cocogoat.tasks.task1_gan64 --dataset genshin --hours {HOURS} --run_dir {RUN_DIR} --override '{OVERRIDE}'""",
            """# 6b) Optional, no training: evaluate the best checkpoint of an OLD run on 50k samples
#     (writes G_ema_best.pt, samples/best.png, samples/best_per_class.png and best_metrics.json there).
OLD_RUN = '/content/drive/MyDrive/Cocogoat/runs/task1'
EVAL_OLD_BEST = False
if EVAL_OLD_BEST:
    !python -m cocogoat.tasks.task1_gan64 --dataset genshin --eval_best --run_dir {OLD_RUN}""",
            """# 7) Results
import json
from IPython.display import Image, Markdown, display
run = RUN_DIR
display(Markdown(open(f'{run}/report.md').read()))
for name in ['final.png', 'final_per_class.png', 'best.png', 'best_per_class.png']:
    try:
        display(Markdown(f'**{name}**'), Image(f'{run}/samples/{name}'))
    except FileNotFoundError:
        pass""",
        ],
    ),

    "02_task2_vae_world_model.ipynb": notebook(
        "Task 2: VAE + latent world model (64x64 video)",
        "Per-frame beta-VAE (ConvNeXt depthwise blocks, PixelUnshuffle with DC-AE shortcuts, bottleneck attention, "
        "EQ-VAE regulariser, adversarial fine-tuning) + a space-time transformer world model with EMA memory that "
        "predicts the next frame's latent. Two datasets: Colored Moving MNIST (controlled dynamics, the first rung of "
        "your ViVAE curriculum) and your `Shelterdataset.npz`. Budget: ~1.5 h per dataset. "
        "Outputs: `MyDrive/Cocogoat/runs/task2/<dataset>/{vae,wm}/`.",
        [
            """# 4) GPU smoke test (tiny models, a few steps, always from scratch)
!python -m cocogoat.tasks.task2_world --smoke --dataset mmnist --run_root /content/drive/MyDrive/Cocogoat/runs/task2_smoke --force""",
            """# 5) Settings - edit freely. Training time budgets in hours, per dataset (evaluation/data time not included).
#    Quick test: small budgets AND a separate folder (e.g. '.../runs/task2_test'): a finished Task 2 stage is not
#    extended later, so a test inside runs/task2 would block the full run there.
VAE_HOURS, WM_HOURS = 0.75, 0.75
RUN_ROOT = '/content/drive/MyDrive/Cocogoat/runs/task2'
# Re-running after the post-mortem fixes: in Drive, rename '<RUN_ROOT>/shelter/wm' (e.g. to 'wm_run1') first.
# The trained VAE is kept (its stage is already done) and the world model trains from scratch with the fixes:
# the model only sees temporal positions that training supervised, and the best checkpoint is chosen on a
# validation block cut from the end of the training frames (report_best_val.md).
# World-model size/regularisation as JSON overrides of WorldModelConfig ('' = defaults: dim 384, depth 8,
# 19M parameters, no dropout). The post-mortem proxy: dropout 0.1 lowered the held-out minimum and the late rise when the model memorises (postmortem/postmortem.md, Task 2).
WM_OVERRIDE = '{"wm": {"dropout": 0.1}}'
# World-model evaluation: EVAL_CONTEXT real frames are shown, then EVAL_HORIZON frames are generated (any length;
# clips are rolled out in batches). A Shelter clip must have CONTEXT + HORIZON frames without a scene cut.
EVAL_CONTEXT, EVAL_HORIZON = 64, 64
# Shelter: drop the black intro (the anime starts around frame 500); 0 keeps every frame.
SHELTER_START_FRAME = 500
# Rollouts are also saved as animated GIFs (samples/rollout_*.gif): GIF_CLIPS clips side by side, 0 = no GIF.
GIF_CLIPS, GIF_FPS = 4, 8
EVAL = f'--eval_context {EVAL_CONTEXT} --eval_horizon {EVAL_HORIZON} --gif_clips {GIF_CLIPS} --gif_fps {GIF_FPS}'""",
            """# 6) Colored Moving MNIST: VAE, then world model (resumes automatically after a disconnect)
!python -m cocogoat.tasks.task2_world --dataset mmnist --vae_hours {VAE_HOURS} --wm_hours {WM_HOURS} --run_root {RUN_ROOT} {EVAL} --override '{WM_OVERRIDE}'""",
            """# 7) Shelter (your anime music-video frames): VAE, then world model
!python -m cocogoat.tasks.task2_world --dataset shelter --vae_hours {VAE_HOURS} --wm_hours {WM_HOURS} --run_root {RUN_ROOT} {EVAL} --override '{WM_OVERRIDE}' --start_frame {SHELTER_START_FRAME}""",
            """# 8) Results
import os
from IPython.display import Image, Markdown, display
for ds in ['mmnist', 'shelter']:
    run = f'{RUN_ROOT}/{ds}'
    try:
        rep = f'{run}/wm/report_best_val.md'  # checkpoint chosen on validation, scored on test
        if not os.path.exists(rep):
            rep = f'{run}/wm/report.md'
        display(Markdown(f'## {ds}\\n' + open(rep).read()))
        display(Image(f'{run}/vae/samples/recon_final.png'))
        display(Image(f'{run}/wm/samples/rollout_final.png'))
    except FileNotFoundError as exc:
        print(ds, 'not finished:', exc)""",
        ],
    ),

    "02b_task2_1_ltm.ipynb": notebook(
        "Task 2.1: surprise-gated long-term memory for the world model (A/B test)",
        "Two world models on the frozen Task 2 VAE, identical except for one thing: `ltm` adds a bank of past frame "
        "latents chosen by surprise (prediction error), read by cross-attention - the long-term memory of your "
        "ViVAE notes. `base` is the Task 2 model (EMA memory) trained the same way: 64-frame clips, chunks of 16 "
        "frames, rotary time positions. Moving MNIST is the smoke test; Shelter is the main experiment (clips cross "
        "scene cuts there). Needs the Task 2 VAEs (`runs/task2/<dataset>/vae/vae.pt`), otherwise one is trained "
        "first. Outputs: `MyDrive/Cocogoat/runs/task2_1/<dataset>/` (`compare.md`, `compare.png`, `<arm>/samples/`).",
        [
            """# 4) Smoke test (tiny models, a few steps, both arms, always from scratch)
!python -m cocogoat.tasks.task2_1_ltm --smoke --dataset mmnist --run_root /content/drive/MyDrive/Cocogoat/runs/task2_1_smoke""",
            """# 5) Settings - edit freely. WM_HOURS = training budget PER ARM (two arms per dataset).
WM_HOURS = 0.75
RUN_ROOT = '/content/drive/MyDrive/Cocogoat/runs/task2_1'
TASK2_ROOT = '/content/drive/MyDrive/Cocogoat/runs/task2'   # frozen VAEs are taken from here
LTM_SLOTS = 8                       # frames kept in the long-term memory
EVAL_CONTEXT, EVAL_HORIZON = 64, 64  # real frames shown, then frames generated
SHELTER_START_FRAME = 500           # must match the Task 2 run whose VAE is reused
GIF_CLIPS, GIF_FPS = 4, 8
COMMON = (f'--wm_hours {WM_HOURS} --run_root {RUN_ROOT} --ltm_slots {LTM_SLOTS} --eval_context {EVAL_CONTEXT} '
          f'--eval_horizon {EVAL_HORIZON} --gif_clips {GIF_CLIPS} --gif_fps {GIF_FPS}')""",
            """# 6) Moving MNIST (smoke-test dataset): base arm, then ltm arm, then the comparison
!python -m cocogoat.tasks.task2_1_ltm --dataset mmnist {COMMON} --vae_from {TASK2_ROOT}/mmnist/vae/vae.pt""",
            """# 7) Shelter (main experiment)
!python -m cocogoat.tasks.task2_1_ltm --dataset shelter {COMMON} --vae_from {TASK2_ROOT}/shelter/vae/vae.pt --start_frame {SHELTER_START_FRAME}""",
            """# 8) Results: table, PSNR/LPIPS-vs-horizon chart, rollout GIFs of both arms
from IPython.display import Image, Markdown, display
for ds in ['mmnist', 'shelter']:
    run = f'{RUN_ROOT}/{ds}'
    try:
        display(Markdown(open(f'{run}/compare.md').read()))
        display(Image(f'{run}/compare.png'))
        for arm in ['base', 'ltm']:
            display(Markdown(f'**{ds} / {arm}**'), Image(f'{run}/{arm}/samples/rollout_final.gif'))
    except FileNotFoundError as exc:
        print(ds, 'not finished:', exc)""",
        ],
    ),

    "03_task3_latent_gan.ipynb": notebook(
        "Task 3: class-conditional latent GAN (z -> G -> z' -> Decoder -> D)",
        "Stage A trains a beta-VAE on the Genshin set (1 h); its encoder stays frozen. Stage B trains a generator "
        "that works entirely in latent space (noise with the latent's shape -> displacement z' = z + G(z, class)), "
        "decoded by the decoder and judged by two critics: an image critic on decoded fakes vs the real images and a "
        "latent critic on z' vs posterior samples (keeps z' on the decoder's manifold). The decoder trains with the "
        "generator, anchored to its reconstructions (decoder fine-tuning, on by default since 2 January 2027). Same "
        "CLIP pseudo-classes and metrics as Task 1, so the two are directly comparable. Budget: ~4 h. Outputs: the "
        "settings cell's `RUN_DIR` (default `MyDrive/Cocogoat/runs/task3_v2/`).",
        [
            """# 4) GPU smoke test (tiny models, a few steps, always from scratch)
!python -m cocogoat.tasks.task3_latent_gan --smoke --dataset genshin --run_dir /content/drive/MyDrive/Cocogoat/runs/task3_smoke --force""",
            """# 5) Settings - edit freely. Training time budgets in hours: stage A = VAE, stage B = latent GAN.
#    Quick test: small budgets AND a separate folder (e.g. '.../runs/task3_test'): the finished VAE stage is not
#    extended later. (Raising GAN_HOURS on the same RUN_DIR does continue the GAN's training.)
VAE_HOURS, GAN_HOURS = 1.0, 3.0
# Post-mortem rerun (R1/R2 weights held at 2.0 / 1.0): a NEW folder, so the VAE trains again with VAE_HOURS
# (its LPIPS was still falling after 2 h: the post-mortem suggests the longest VAE budget you can afford).
RUN_DIR = '/content/drive/MyDrive/Cocogoat/runs/task3_v2'
# The VAE now trains on 32 px crops of the 64 px images (~3x fewer FLOPs per step; evaluated on whole images);
# OVERRIDE = '{"vae_stage": {"vae_crop": 0}}' trains it on whole images as before.
# The GAN stage fine-tunes the decoder against an image critic that sees the real images (default since
# 2 January 2027). Watch rec_fid / rec_psnr in the report: the tuned decoder's reconstructions of the VAE's
# held-out images, beside rec_fid_start / rec_psnr_start (the VAE's own decoder). And dec0_fid beside fid: the
# same generated samples decoded by the VAE's own decoder (fid above dec0_fid: the tuned decoder renders them
# worse, as on the CPU bench). gan/G_ema_best.pt and gan/G_ema_final.pt carry the tuned decoder ('decoder').
# OVERRIDE = '{"img_real": "decoded", "dec_ft": false}' keeps the decoder frozen, as before.
OVERRIDE = '{}'""",
            """# 6) VAE, then latent GAN (resumes automatically after a disconnect)
!python -m cocogoat.tasks.task3_latent_gan --dataset genshin --vae_hours {VAE_HOURS} --hours {GAN_HOURS} --run_dir {RUN_DIR} --override '{OVERRIDE}'""",
            """# 7) Results
from IPython.display import Image, Markdown, display
run = RUN_DIR
display(Markdown(open(f'{run}/gan/report.md').read()))
display(Image(f'{run}/vae/samples/recon_final.png'))
for name in ['final.png', 'final_per_class.png', 'best.png', 'best_per_class.png']:  # best*: best periodic checkpoint
    try:
        display(Markdown(f'**{name}**'), Image(f'{run}/gan/samples/{name}'))
    except FileNotFoundError:
        pass""",
        ],
    ),

    "04_task4_hires_1024.ipynb": notebook(
        "Task 4: prompt-conditional 1024x1024 GAN (~10.5 h)",
        "FFHQ-1024 (70k faces) downloaded from the Hugging Face mirror on Colab. Base GAN at 256x256 conditioned on "
        "CLIP ViT-L/14 embeddings (language-free LAFITE training: image embeddings + noise while training, text "
        "prompts at inference), with a pixel critic and a projected critic on frozen DINOv2-S features "
        "(~7 h). Then a x4 super-resolution GAN trained from scratch on real 1024 crops (~2.5 h). Final evaluation at "
        "1024: KID/FID, FD in CLIP space (a check on FID), patch-KID on native-resolution crops, precision/recall, "
        "CLIP score for text prompts. "
        "Outputs: `MyDrive/Cocogoat/runs/task4/`. Needs ~130 GB of the Colab disk (dataset + decoded arrays).",
        [
            """# 4) GPU smoke test (tiny models on synthetic shards, a few steps, always from scratch)
!python -m cocogoat.tasks.task4_hires --smoke --run_dir /content/drive/MyDrive/Cocogoat/runs/task4_smoke --force""",
            """# 5) Settings - edit freely. Training time budgets in hours (data/evaluation time not included).
#    MAX_SHARDS: FFHQ shards of ~1,000 faces each; 0 = all 70 (~64 GB download, ~20-30 min with decoding).
#    Quick test: e.g. MAX_SHARDS = 5 with small budgets, in a separate folder (e.g. '.../runs/task4_test').
#    Raising BASE_HOURS / SR_HOURS later on the same RUN_DIR continues training from the checkpoints.
MAX_SHARDS, BASE_HOURS, SR_HOURS = 0, 7.0, 2.5
RUN_DIR = '/content/drive/MyDrive/Cocogoat/runs/task4'""",
            """# 6) Data (download + decode + CLIP embeddings), base GAN, SR, 1024 evaluation. Everything resumes: if Colab
#    disconnects, Run all again (the data step re-downloads on a fresh VM).
!python -m cocogoat.tasks.task4_hires --max_shards {MAX_SHARDS} --base_hours {BASE_HOURS} --sr_hours {SR_HOURS} --run_dir {RUN_DIR}""",
            """# 7) Results
from IPython.display import Image, Markdown, display
run = RUN_DIR
display(Markdown(open(f'{run}/eval/report.md').read()))
display(Image(f'{run}/eval/samples/prompts_grid.png'))
display(Image(f'{run}/sr/samples/sr_final.png'))""",
        ],
    ),

    "05_task5_world_gan_1024.ipynb": notebook(
        "Task 5: latent world-GAN - images and videos at 1024x1024 (~10 h)",
        "Inter4K (1,000 real 4K clips, 15 fps) downloaded on Colab. Per-frame beta-VAE at 256 px (1.5 h), then a "
        "latent image generator + an adversarial world model trained jointly (5.5 h) with three critics (latent "
        "frame, image frame: real frames vs decoded fakes, temporal window) and the VAE decoder, which trains with "
        "them, anchored to its reconstructions (decoder fine-tuning, on by default since 2 January 2027), then a x4 "
        "SR GAN on native 1024 crops (2 h). One system, two modes: world model OFF -> 1024 px images, ON -> 1024 px "
        "videos (mp4 + GIF). Text prompts work through CLIP. "
        "Outputs: the settings cell's `RUN_DIR` (default `MyDrive/Cocogoat/runs/task5_v2/`).",
        [
            """# 4) GPU smoke test (tiny models on synthetic clips, always from scratch)
!python -m cocogoat.tasks.task5_world_gan --smoke --run_dir /content/drive/MyDrive/Cocogoat/runs/task5_smoke --force""",
            """# 5) Settings - edit freely. Training time budgets in hours (data/evaluation time not included).
#    MAX_CLIPS: Inter4K clips to use; 0 = all 1,000 (~15-25 min to download and decode).
#    Quick test: e.g. MAX_CLIPS = 100 with small budgets, in a separate folder (e.g. '.../runs/task5_test'):
#    the finished VAE stage is not extended later. (Raising GAN_HOURS / SR_HOURS on the same RUN_DIR continues them.)
MAX_CLIPS, VAE_HOURS, GAN_HOURS, SR_HOURS = 0, 1.5, 5.5, 2.0
# Post-mortem rerun: a NEW folder, so the VAE trains again with VAE_HOURS (1.5 h gave 7,500 steps; its blur and
# seams cap every frame: give it much longer) and the world GAN trains on the new VAE's latents. The VAE now
# trains on 128 px crops of the 256 px frames (3.5x fewer FLOPs per step; evaluated on whole frames);
# OVERRIDE = '{"vae_stage": {"vae_crop": 0}}' trains it on whole frames as before.
RUN_DIR = '/content/drive/MyDrive/Cocogoat/runs/task5_v2'
# Frames generated by the world model: EVAL_HORIZON in periodic evaluations (after 4 real context frames),
# VIDEO_FRAMES in the final videos.
EVAL_HORIZON, VIDEO_FRAMES = 8, 24
# Config overrides as JSON ('{}' = defaults), e.g. '{"sr_mapped_prob": 0.5}' (see cell 8).
# '{"vae_stage": {"vae_profile_steps": 20}}' also writes profile_critic_off.txt and profile_critic_on.txt (GPU time
# per op over 20 steps each) in the VAE folder: they would show why the VAE's steps with the critic are slow.
# '{"wm_score": "haar"}' trains the world model on a Haar CRPS over 2 rollouts per context instead of the
# MSE (on the post-mortem's CPU bench the MSE world model faded and this one did not; "mscrps" did nearly as
# well; untested with the critics). Its generator step runs the world model on 2x the contexts: if memory runs
# out, add "batch": 16.
# '{"wm_lr_mult": 5.0}' trains the world model at 5x the stage's learning rate (image generator and critics
# keep theirs). On the CPU bench (no critics) it fitted 16 clips only at 5x, and at 5x it generalised with 1440
# training clips (it memorised 360; the default rate on 1440 clips: ~1.6x the held-out error); untested with the
# critics: an A/B against '{}' in a second RUN_DIR.
# Set it when a run starts (another value on a resumed run starts the world-GAN stage afresh).
# The world-GAN stage fine-tunes the decoder against an image critic that sees the real frames (default since
# 2 January 2027; the encoder stays frozen). Watch rec_fid / rec_psnr in worldgan/metrics.jsonl: the tuned
# decoder's reconstructions of held-out frames, beside rec_fid_start / rec_psnr_start (the VAE's own decoder),
# and dec0_image_fid_256 beside image_fid_256: the same generated frames decoded by the VAE's own decoder.
# worldgan/world_gan.pt carries the tuned decoder (key 'decoder'); the SR stage and the final evaluation use it.
# It costs ~1.3x the FLOPs per step (estimate; GPU time not measured).
# '{"img_real": "decoded", "dec_ft": false}' keeps the decoder frozen, as before.
OVERRIDE = '{}'""",
            """# 6) Data, VAE, world-GAN, SR, evaluation + videos (resumes automatically after a disconnect)
!python -m cocogoat.tasks.task5_world_gan --max_clips {MAX_CLIPS} --vae_hours {VAE_HOURS} --gan_hours {GAN_HOURS} --sr_hours {SR_HOURS} --run_dir {RUN_DIR} --eval_horizon {EVAL_HORIZON} --video_frames {VIDEO_FRAMES} --override '{OVERRIDE}'""",
            """# 7) Results
from IPython.display import Image, Markdown, Video, display
run = RUN_DIR
display(Markdown(open(f'{run}/eval/report.md').read()))
display(Image(f'{run}/eval/samples/prompts_images.png'))
display(Image(f'{run}/eval/videos/prompt0.gif'))""",
            """# 8) Optional A/B of the SR stage's inputs (experimental, costs ~SR_HOURS more): after cell 6 has finished with
#    OVERRIDE = '{}', set RUN_SR_AB = True and run this cell. A second SR stage in the same RUN_DIR trains half
#    of each batch on the VAE's round trips of the frames (what the SR meets at generation) in sr_mapped/, then
#    runs its own final evaluation in eval_mapped/; the VAE and world GAN are reused. Compare sr/ with
#    sr_mapped/ (metrics.jsonl, kind sr_val: lpips_sr_mapped, lower is better) and eval/ with eval_mapped/
#    (final_metrics.json: image_fid_1024).
from IPython.display import Markdown, display
RUN_SR_AB = False
SR_ARM = '{"sr_mapped_prob": 0.5, "sr_tag": "mapped"}'
if RUN_SR_AB:
    base = f"python -m cocogoat.tasks.task5_world_gan --max_clips {MAX_CLIPS} --run_dir {RUN_DIR} --override '{SR_ARM}'"
    get_ipython().system(f'{base} --stage sr --sr_hours {SR_HOURS}')
    get_ipython().system(f'{base} --stage eval --eval_horizon {EVAL_HORIZON} --video_frames {VIDEO_FRAMES}')
    display(Markdown(open(f'{RUN_DIR}/eval_mapped/report.md').read()))""",
        ],
    ),
}


WM_AB_MD = """# Cocogoat 2026 - Task 5 world model: which loss keeps the predicted frames sharp? (T4 GPU)

The post-mortem's A/B of the world model's loss (`postmortem/evidence.md`, sections "E5", "E5b" and "E5c"), moved
from the CPU to a Colab GPU so it can train longer. Trained with MSE, the world model predicts the average of the
futures it cannot tell apart, and its predicted digits fade to near black within 4 frames. A proper scoring rule
over 2 rollouts per context trains the model's noise to carry that uncertainty instead. Arms:
- **TW**: MSE (the reference);
- **ES**: the energy score over 2 rollouts per context;
- **HA**: the Haar CRPS over 2 rollouts: the CRPS of every cell average of the latents at scales 1, 2, 4 and 8,
  plus the three differences between half-size sub-cells at each scale (edges and orientation). It is the setting
  suggested for Task 5 (`wm_score="haar"`); on the CPU it kept 88% of the real frames' brightness at t8;
- MS (optional, one line in cell 4): the multi-scale CRPS (the cell averages alone).

Same bench (`postmortem/bench/t5_mse_only.py`), data (coloured Moving MNIST at 64 px: 360 training clips, 40
held-out clips drawn with MNIST-test digits), world model (4.6 M parameters, 8x8x16 latents) and settings as the
CPU runs. Each arm runs at the CPU's schedule (6,000 steps) and 5x longer (30,000 steps).

**How to run**
1. `Runtime -> Change runtime type -> T4 GPU`.
2. Optional: upload `wm_bench_vae.pt` (sent with this notebook: the VAE of the CPU runs) to `MyDrive/Cocogoat/`.
   With it, the 6,000-step runs are also checked against the CPU runs. Without it, cell 5 first trains a VAE here
   (~30 min) and that check is skipped; the comparison between the arms is unaffected.
3. `Runtime -> Run all`, and allow Google Drive access when cell 1 asks.

Nothing else needs doing: cell 6 times a 300-step test of each arm and prints how long the runs will take, cell 7
trains, and cell 8 prints a summary in plain words (verdicts and key numbers), shows the figures and downloads a
zip of the results. Keep the tab open. After a disconnect, *Run all* again: finished runs are skipped and an
interrupted one resumes from its last checkpoint (every 1,000 steps).

**Time** (cell 6 measures it). My estimate, unverified (no GPU where I wrote this): 50 GFLOP per TW step and about
100 per ES or HA step (2 rollouts; on the CPU an HA step took as long as an ES step). A model this small keeps a
T4 far from its peak, so roughly 1.5-5 h for the six runs; MS adds as much as ES.

**Readings** (fixed before any GPU run; the docstring of `postmortem/bench/wm_ab_report.py`), from each finished
run's final evaluation on the 40 held-out clips, against TW at the same schedule:
- C1 distribution: the energy score is lower than TW's at every horizon (t1-t8);
- C2 digits in place: stroke F1 at t4 (decoded strokes within 1 px of the real ones), the arm minus TW:
  >= +0.05 favours the arm, <= -0.05 favours TW;
- C3 mean kept: the arm's 4-sample mean, corrected for ensemble size, within 1.15x TW's at t1 and t4;
- C4 no fading (each arm): decoded brightness >= 0.7 of the real frames' at t1, t4 and t8;
- C5 no memorisation (each arm): training / held-out latent MSE at t1 >= 0.8.
- Verdict: the arm is better if C1 holds, C2 favours it and C3 holds; TW is better if C2 favours TW or C3 fails;
  otherwise no clear winner.

Between two arms other than TW (ES, HA, MS): E1, stroke F1 at t4, a difference of >= 0.05 favours the higher; E2,
an arm's energy score is "not worse" if it is <= 1.05x the other's at every horizon. An arm is better if E1
favours it and its energy score is not worse; on an E1 tie, the one that holds C4 while the other fails it is
better; otherwise no clear winner. Longer training helps an arm if 30,000 steps bring its single-sample latent MSE
to <= 0.8x the 6,000-step run's at t1 and t4."""

WM_AB_CELLS = [
    SETUP_CELLS[0],
    SETUP_CELLS[1],
    """# 3) Extra packages (torch / torchvision come with Colab) and the GPU
!pip -q install -r /content/Cocogoat/requirements-colab.txt
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'no GPU: Runtime -> Change runtime type -> T4 GPU, then Run all again'
GPU = torch.cuda.get_device_name(0)
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTHONPATH'] = '/content/Cocogoat'  # the bench scripts import cocogoat""",
    """# 4) Settings. The defaults run the whole A/B: nothing needs editing.
RUN_DIR = '/content/drive/MyDrive/Cocogoat/runs/wm_loss_ab'  # logs, grids, checkpoints, the report and the zip
# The VAE: if VAE_FILE exists (wm_bench_vae.pt, sent with this notebook, uploaded to Drive), the runs use it and the
# 6,000-step runs are also checked against the CPU runs. If not, cell 5 trains the rehearsal VAE here first
# (VAE_MINUTES on the GPU) and that check is skipped; the comparison between the arms is unaffected.
VAE_FILE = '/content/drive/MyDrive/Cocogoat/wm_bench_vae.pt'
VAE_MINUTES = 30
CPU_VAE_MD5 = 'd5dfdbe52ed852b6f3b80f91fb28cd3d'  # fingerprint of the CPU runs' VAE file
# Steps per run (multiples of 500); each run's learning-rate and beta2 schedules span all of its steps.
SCHEDULES = [6000, 30000]
# Arms: name -> options of postmortem/bench/t5_mse_only.py. TW (MSE) is the reference the others are read against.
ARMS = {'TW': '--loss mse', 'ES': '--loss energy', 'HA': '--loss haar'}
# Optional fourth arm, the multi-scale CRPS (postmortem/evidence.md "E5b"): uncomment to add it. Each MS run takes
# about as long as the ES run of the same schedule.
# ARMS['MS'] = '--loss mscrps'
SMOKE_TEST = True  # cell 6: 300 steps per arm first (checks the GPU path, measures the time); not repeated on a rerun
MNIST = '/content/data/mnist'  # torchvision downloads MNIST here (local disk)
assert all(s % 500 == 0 for s in SCHEDULES), 'every schedule must be a multiple of 500 steps'
assert 'TW' in ARMS, 'the readings compare every arm with TW (MSE)'""",
    r"""# 5) Helpers, the VAE, and the scale of errors on this data (copy last frame; true frames shifted by 1 and 2 px)
import glob, hashlib, json, re, shlex, shutil

def sh(cmd, log=None, every=0):
    # Runs cmd; prints its other lines and, every `every` steps, one line per bench evaluation; raises on failure.
    f = open(log, 'a') if log else None
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if f:
            f.write(line)
            f.flush()
        if line.startswith('{"step"'):
            r = json.loads(line)
            if every and r['step'] % every == 0:
                ink = r.get('ink_f1', {}).get('t4', float('nan'))
                print(f"  step {r['step']:>6}: latent MSE t1 {r['hold_wm'][0]:.3f}, t4 {r['hold_wm'][3]:.3f} | "
                      f"brightness t4 {r['fade']['t4']:.2f} | stroke F1 t4 {ink:.2f} | {r['sec'] / 60:.1f} min",
                      flush=True)
        else:
            print(line, end='', flush=True)
    if f:
        f.close()
    if p.wait():
        raise RuntimeError(f'exit code {p.returncode}' + (f'; full log: {log}' if log else ''))

def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()

def run_logs():  # the runs' logs in RUN_DIR: <arm>_<steps>.json
    return [f for f in glob.glob(f'{RUN_DIR}/*.json') if re.fullmatch(r'[A-Za-z0-9]+_\d+\.json', os.path.basename(f))]

REH = f'{RUN_DIR}/rehearsal'  # the bench reads {REH}/vae/vae.pt
vae_path = f'{REH}/vae/vae.pt'
os.makedirs(f'{REH}/vae', exist_ok=True)
if VAE_FILE and os.path.exists(VAE_FILE):
    if not os.path.exists(vae_path) or md5(vae_path) != md5(VAE_FILE):
        if os.path.exists(vae_path) and run_logs():
            raise RuntimeError(f'{RUN_DIR} holds runs made with another VAE: set RUN_DIR to a new folder')
        shutil.copy(VAE_FILE, vae_path)
elif os.path.exists(vae_path):
    print('Using the VAE already in', vae_path)
else:
    print(f'{VAE_FILE} not found: training the rehearsal VAE on this GPU first (~{VAE_MINUTES} min)', flush=True)
    sh(f'python postmortem/bench/t5_rehearsal.py --mnist {MNIST} --out {REH} --stages vae '
       f'--vae_hours {VAE_MINUTES / 60}', log=f'{RUN_DIR}/vae_training.txt')
SAME_VAE = md5(vae_path) == CPU_VAE_MD5
print('VAE:', vae_path, '| the CPU runs\' VAE:', SAME_VAE)
sh(f'python postmortem/bench/shift_ref.py --run {REH} --mnist {MNIST} --json {RUN_DIR}/shift_ref.json')""",
    """# 6) GPU smoke test: 300 steps per arm in a scratch folder (checks the GPU path), then the time of each run.
#    The times are saved in RUN_DIR/timing.json, so a rerun after a disconnect skips this.
BENCH = (f'python postmortem/bench/t5_mse_only.py --run {REH} --mnist {MNIST} --device cuda '
         f'--horizon 8 --ens 4 --train_eval 40 --beta1 0')
TIMING = f'{RUN_DIR}/timing.json'
sec_per_step = json.load(open(TIMING)) if os.path.exists(TIMING) else {}
todo = [arm for arm in ARMS if arm not in sec_per_step]
if SMOKE_TEST and todo:
    SMOKE = '/content/smoke'
    shutil.rmtree(SMOKE, ignore_errors=True)
    os.makedirs(SMOKE)
    for arm in todo:
        sh(f'{BENCH} {ARMS[arm]} --steps 300 --pace {1 / 6000} --out {SMOKE}/{arm}.json', log=f'{SMOKE}/{arm}.txt')
        rows = {r['step']: r for r in json.load(open(f'{SMOKE}/{arm}.json'))}
        sec_per_step[arm] = (rows[300]['sec'] - rows[100]['sec']) / 200  # evaluations every 100 steps included
        print(f"{arm}: {sec_per_step[arm] * 1000:.0f} ms per step; latent MSE t1 at step 300 "
              f"{rows[300]['hold_wm'][0]:.3f} (copy last frame {rows[300]['hold_copy'][0]:.3f})")
    json.dump(sec_per_step, open(TIMING, 'w'))
if all(arm in sec_per_step for arm in ARMS):
    total = 0.0
    for s in SCHEDULES:
        for arm in ARMS:
            minutes = s * sec_per_step[arm] / 60
            total += minutes
            print(f'{arm}_{s}: ~{minutes:.0f} min')
    print(f'all runs: ~{total / 60:.1f} h (plus ensemble evaluations every 500 steps and checkpoint writes to Drive)')
else:
    print('No time estimate (SMOKE_TEST = False)')""",
    """# 7) The runs, shortest schedule first. One line per 1,000 steps; full logs in RUN_DIR/<run>.txt. A run
#    that fails is reported and the others go on, so cell 8 still reports them; Run all again retries it from its
#    checkpoint.
def finished(name, steps):
    f = f'{RUN_DIR}/{name}.json'
    return os.path.exists(f'{RUN_DIR}/{name}.pt') and os.path.exists(f) and json.load(open(f))[-1]['step'] == steps

def grid_every(steps):  # about 6 rollout grids per run, one at the last step
    return max(g for g in range(100, steps + 1, 100) if steps % g == 0 and g <= max(steps // 6, 100))

failed = {}
for steps in SCHEDULES:
    for arm, opts in ARMS.items():
        name = f'{arm}_{steps}'
        if finished(name, steps):
            print(name, 'finished')
            continue
        print(f'{name}: {steps} steps', flush=True)
        try:
            sh(f'{BENCH} {opts} --steps {steps} --pace {1 / steps} --grid_every {grid_every(steps)} --ckpt_every 1000 '
               f'--out {RUN_DIR}/{name}.json --save {RUN_DIR}/{name}.pt', log=f'{RUN_DIR}/{name}.txt', every=1000)
        except RuntimeError as exc:
            failed[name] = str(exc)
            print(f'{name} FAILED ({exc}); going on with the other runs', flush=True)
            continue
        if finished(name, steps) and os.path.exists(f'{RUN_DIR}/{name}.resume.pt'):
            os.remove(f'{RUN_DIR}/{name}.resume.pt')  # the final model is {name}.pt
print('Failed runs:', failed if failed else 'none')""",
    r"""# 8) Results: the summary in plain words (printed first; also RUN_DIR/summary.txt), the figures, the full report
#    (RUN_DIR/report.md), and a zip of it all (RUN_DIR/wm_loss_ab_results.zip), downloaded to your computer.
import zipfile
from IPython.display import Image, Markdown, display
commit = subprocess.run(['git', '-C', '/content/Cocogoat', 'log', '-1', '--format=%h'], capture_output=True,
                        text=True).stdout.strip()
note = f'code {commit}, {GPU}, ' + ("the CPU runs' VAE" if SAME_VAE else 'a VAE trained on this GPU')
names = ' '.join(f'{a}_{s}' for s in SCHEDULES for a in ARMS)
cpu = '--cpu_ref' if SAME_VAE else ''
sh(f'python postmortem/bench/wm_ab_report.py --dir {RUN_DIR} --runs {names} --shift {RUN_DIR}/shift_ref.json {cpu} '
   f'--note {shlex.quote(note)} > /dev/null')
print(open(f'{RUN_DIR}/summary.txt').read())
text = open(f'{RUN_DIR}/report.md').read().splitlines()
figs = [l[l.index('(') + 1:-1] for l in text if l.startswith('![')]
for f in figs:
    display(Image(f'{RUN_DIR}/{f}'))
display(Markdown('\n'.join(l for l in text if not l.startswith('!['))))
ZIP = f'{RUN_DIR}/wm_loss_ab_results.zip'
keep = ['report.md', 'summary.txt', 'shift_ref.json', 'timing.json', 'vae_training.txt', *figs]
keep += [os.path.basename(f) for f in run_logs()]
keep += [os.path.basename(f) for f in glob.glob(f'{RUN_DIR}/*_rollout_*.png')]
keep += [os.path.basename(f)[:-5] + '.txt' for f in run_logs()]
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(set(keep)):
        if os.path.exists(f'{RUN_DIR}/{f}'):
            z.write(f'{RUN_DIR}/{f}', f)
print(f'{ZIP}: {os.path.getsize(ZIP) / 1e6:.1f} MB')
try:
    from google.colab import files
    files.download(ZIP)
except Exception as exc:
    print(f'The download did not start ({type(exc).__name__}); the zip is on Drive: {ZIP}')""",
]

WM_AB_END_MD = """**Reading the results.** The summary at the top of cell 8's output gives each verdict with the
numbers it rests on. Latent MSE is on the VAE's normalised latents (lower is better; "copy last frame" and "true,
shifted 2 px" give the scale: a prediction whose digits are 2 px off scores about 0.21). A single ES or HA sample
scores about 2x its mean's MSE by construction (a calibrated sample carries the spread), so the corrected 4-sample
mean is the fair comparison of means. The energy score (lower is better) rewards a forecast distribution that is
both close to the truth and as spread as the truth's uncertainty. Stroke F1 asks whether the decoded digits are
where the real ones are (1 = every stroke within 1 px; a faded frame scores 0). The figures show the first 4 held-
out clips: decoded real frames, then each run's rollout, and the t4 frames zoomed (raw and x3 brightness).

**What to send back.** Either paste the summary block (the top of cell 8's output, also `RUN_DIR/summary.txt`) with
your conclusions, or, to go through it together, send the zip that cell 8 downloaded
(`RUN_DIR/wm_loss_ab_results.zip`: the report, figures, rollout grids and logs; the `.pt` models are not in it)."""


def t4_notebook(md: str, cells: list[str], end_md: str) -> dict:
    return {
        "cells": [md_cell(md)] + [code_cell(c) for c in cells] + [md_cell(end_md)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


NOTEBOOKS["06_world_model_loss_ab.ipynb"] = t4_notebook(WM_AB_MD, WM_AB_CELLS, WM_AB_END_MD)


def main() -> None:
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        (out / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print("wrote", out / name)


if __name__ == "__main__":
    main()
