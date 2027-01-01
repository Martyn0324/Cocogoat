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
        "Stage A trains a beta-VAE on the Genshin set (1 h) and freezes it. Stage B trains a generator that works "
        "entirely in latent space (noise with the latent's shape -> displacement z' = z + G(z, class)), decoded by "
        "the frozen decoder and judged by two critics: an image critic on decoded fakes vs *decoded reals* and a "
        "latent critic on z' vs posterior samples (keeps z' on the decoder's manifold). Same CLIP pseudo-classes and "
        "metrics as Task 1, so the two are directly comparable. Budget: ~4 h. Outputs: the settings cell's `RUN_DIR` (default "
        "`MyDrive/Cocogoat/runs/task3_v2/`).",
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
        "frame, decoded frame, temporal window), then a x4 SR GAN on native 1024 crops (2 h). One system, two "
        "modes: world model OFF -> 1024 px images, ON -> 1024 px videos (mp4 + GIF). Text prompts work through CLIP. "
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


def main() -> None:
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        (out / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
        print("wrote", out / name)


if __name__ == "__main__":
    main()
