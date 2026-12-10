# Laundering AI-Generated Images

**Stress-testing heterogeneous detectors against modern generators and low-effort attackers**

Manjunadh Abbanaboina and Subarna Maharjan, Texas A&M University

This repository holds the code, the per-image detector scores and every result table behind our
course project report.

## The study in one paragraph

AI-image detectors are usually evaluated on clean images, often with real photos stored as JPEG and
fakes as PNG, so a detector can win by reading the file format. We took 1,000 COCO photos, asked six
recent open-weight generators (SDXL, FLUX.1 [schnell], FLUX.2 [klein], Qwen-Image-2.1, GLM-Image and
Janus-Pro-7B) to draw 500 of their captions, and cut every real and fake image to the same 384 px crop
and JPEG quality. We then ran six released detectors (NPR, UnivFD, AIDE, AEROBLADE, B-Free and
Community Forensics) on the clean images, on real photos passed through each generator's decoder
alone, and on the same images after a ladder of laundering edits applied equally to real and fake
images: platform compression (L1), everyday edits (L2), AI regeneration and decoder swaps (L3) and a
white-box gradient attack (L4). In total, 124,200 images were scored by every detector. The
headline: once format is aligned only Community Forensics (AUC 0.991) and B-Free (0.906) remain
dependable, both largely recognise decoder fingerprints, and both flag 92-100% of real photos that
were lightly edited with AI.

## How the repository is organised

```
laundering-ai-generated-images/
├── README.md
├── requirements.txt          pinned Python packages (Python 3.11)
├── env.sh                    activates the environment and sets cache folders
├── setup/
│   ├── download_data.sh      COCO 2017 caption annotations
│   ├── download_models.sh    the six generators from Hugging Face
│   └── install_detectors.sh  the six detector repositories at pinned commits, plus their weights
├── scripts/                  the pipeline, numbered in the order it runs
│   ├── common.py             paths, alignment, image archives, autoencoder re-encoding, manifest
│   ├── detectors.py          one wrapper per detector, each using the released preprocessing
│   ├── 01_select_coco.py ... 13_double_jpeg.py
├── slurm/                    job files for a Slurm GPU cluster and the chained pipeline runner
├── data/
│   ├── coco/captions_1000.csv      the 1,000 chosen photos, their captions, seeds and splits
│   ├── coco/selection_order.csv    the full seeded order of eligible COCO images
│   └── genimage/anchors.csv        which GenImage files were used as anchors
├── results/
│   ├── manifest.csv          one row per scored image (124,200 rows)
│   ├── scores/<detector>.csv one score per image per detector
│   ├── tables/               every number in the report
│   └── figures/              every figure in the report (PNG and PDF)
```

Large inputs are deliberately not in the repository. The generator and detector weights belong to
their authors and are downloaded from the official sources by the setup scripts, and the 19 GB of
images are rebuilt by the pipeline. What is included is everything needed to check our numbers
without a GPU: the selection of photos, the split, and every detector score.

## Two ways to reproduce the results

There are two routes, depending on how much you want to rerun.

**Route A** recomputes every table and figure in the report from the saved detector scores. It needs
only a CPU and takes a few minutes. This is the route to use if you want to verify the analysis.

**Route B** rebuilds everything from scratch: downloading COCO, generating the 3,000 fake images,
building the probes and edits, and scoring 124,200 images with six detectors. It needs a GPU with at
least 24 GB of memory and roughly two to three GPU-days in total.

Both routes start with the same environment.

## Setting up the environment

We used Python 3.11 with PyTorch 2.14.1 built for CUDA 13.0. Create a fresh environment and install
the pinned packages:

```bash
git clone https://github.com/subarna-maharjan/laundering-ai-generated-images.git
cd laundering-ai-generated-images
conda create -n aigi python=3.11 -y
conda activate aigi
pip install -r requirements.txt
```

From now on, start every session with

```bash
source env.sh
```

which activates the `aigi` environment (set `AIGI_ENV` to use a different name), keeps the Hugging
Face and PyTorch caches inside the project folder, creates `logs/` and moves you to the project root.

## Route A: the report's numbers from the saved scores

Every detector score we computed is stored in `results/scores/`, and `results/manifest.csv` says what
each scored image is: its level, edit, real or fake, generator and split. The analysis script reads
only these two inputs.

```bash
source env.sh
python scripts/08_analyze.py
python scripts/10_figures.py
```

`08_analyze.py` fits each detector's threshold and Platt calibration on the 20% calibration split,
then writes every table to `results/tables/`: AUC with 1,000-sample bootstrap intervals, catch rate
and false-positive rate at the 5%-FPR threshold, DeLong tests with Holm correction, the decoder-probe
correlations, the attack results, Cohen's kappa between detectors and the ensembles. `10_figures.py`
redraws figures 1 to 9 from those tables. The tables you get should be identical to the ones already
in the repository, because the bootstrap is seeded.

Three tables come from GPU steps and are already provided rather than recomputed here:
`quality.csv` (PSNR and LPIPS, from `08b_quality.py`), `rq4_retrain.csv` (from `09_retrain.py`)
and `limit_double_jpeg.csv` (from `13_double_jpeg.py`).

## Route B: the full pipeline, step by step

The steps below follow the order of the scripts. Each step is resumable: if a job stops, run it
again and it skips the images it has already written. On a Slurm cluster, submit the GPU steps with
`sbatch slurm/gpu.slurm scripts/<script>.py [arguments]` and the CPU steps with
`sbatch slurm/cpu.slurm scripts/<script>.py [arguments]`. Without Slurm, run the same scripts directly
with `python scripts/<script>.py`. The partition names and GPU types in `slurm/*.slurm` match the TAMU
HPRC FASTER cluster we used; adjust them for your cluster.

### 1. Real photos

```bash
bash setup/download_data.sh
python scripts/01_select_coco.py
```

The first command fetches the COCO 2017 caption annotations. The second shuffles every eligible
validation image (RGB, both sides at least 384 px, with a caption) using seed 2026, keeps the first
1,000 and downloads them to `data/coco/real_1000/`. The first 500 lend one caption each to the
generators; the other 500 are extra real photos for thresholds and false-positive rates. The split is
20% calibration and 80% test, made by caption, so a real photo, its six fakes and its six probes always
fall on the same side. The result is `data/coco/captions_1000.csv`, which is already in the
repository, so you can check that your selection matches ours.

### 2. Generator weights

FLUX.1 [schnell] and FLUX.2 [klein] are gated on Hugging Face. Accept their licences on the model
pages, then log in once and download all six generators (about 150 GB):

```bash
hf auth login
bash setup/download_models.sh
```

You can also pass a subset, for example `bash setup/download_models.sh sdxl janus_pro_7b`.

### 3. Detectors

```bash
bash setup/install_detectors.sh
```

This clones the six detector repositories into `detectors/` at the exact commits we used, downloads
the CLIP ViT-L/14 weights for UnivFD and the B-Free weights (and checks the B-Free file's MD5), and
uses the NPR and UnivFD heads that ship inside their repositories. Community Forensics and the
AEROBLADE autoencoders are fetched from Hugging Face on first use. AIDE's checkpoint is hosted on
Google Drive and has to be downloaded by hand: the script prints the link and where to put
`sd14_train.pth`.

Once `sd14_train.pth` is in place, download the remaining detector weights while you still have
internet access (on HPRC, on the login node):

```bash
python setup/prefetch_weights.py
```

This loads every detector once on the CPU, which stores the Community Forensics model and its ViT
backbone, AIDE's ConvNeXt backbone, the three AEROBLADE autoencoders and the LPIPS networks in the
project's `hf_home/` and `torch_home/` caches. It ends with "all detector weights are cached" or names
the detector that is still missing. This step is needed because the Slurm job files run in offline
mode (`HF_HUB_OFFLINE=1`), as cluster compute nodes usually have no internet.

Every detector is used exactly as released. Only small changes were needed to run all six in one
pipeline: UnivFD upscales inputs smaller than 224 px instead of zero-padding them, AEROBLADE splits
batches to fit in memory, NPR and AEROBLADE trim up to 7 px from raw COCO files so the size divides
evenly, and AIDE reproduces the non-antialiased resize of torchvision 0.15, the version it was
released with.

### 4. Generating the fake images

Each generator renders the 500 prompt captions at its recommended settings, with seed = COCO image id,
into `outputs/generated/<generator>/`:

```bash
for g in sdxl flux1_schnell flux2_klein_9b qwen_image_2.1 glm_image janus_pro_7b; do
    sbatch -J gen_$g slurm/gen.slurm $g
done
```

The slowest generator, GLM-Image, takes about 132 s per image on an A40, so we split it across three
jobs with `--shard 0/3`, `--shard 1/3` and `--shard 2/3`. `--limit 5` makes a quick smoke test.

### 5. Making real and fake images comparable

```bash
python scripts/04_align.py
python scripts/04b_genimage_anchors.py
python scripts/04c_genimage_raw.py
```

`04_align.py` cuts every real and fake image to a 384 x 384 centre crop without resizing, strips all
metadata and saves it as JPEG quality 95. This is the step that removes the file-format shortcut.
`04b` and `04c` fetch the 500 BigGAN, 500 ADM and 500 ImageNet anchor images from GenImage, aligned
and as original files, which we use to check our detector installs against published numbers.

### 6. Decoder-only probes

```bash
sbatch -J probes slurm/gpu.slurm scripts/05_probes.py
```

Each of the 500 prompt photos is encoded and decoded once by each generator's own autoencoder. A
probe keeps the real photo's content and adds only the decoder's traces, so it shows whether a
detector is reacting to the decoder rather than to generation (research question 2).

### 7. Laundering edits

```bash
python scripts/06_attacks.py --levels L1 L2
sbatch -J l3 --gres=gpu:a40:1 slurm/gpu.slurm scripts/06_attacks.py --levels L3
```

L1 is JPEG at quality 90, 75 and 50, downscaling to 75% and 50%, and a share chain (downscale, then
JPEG 75). L2 is a simulated screenshot, a colour filter, light noise, light blur and 2x upscaling. L3
is SDXL image-to-image regeneration at strength 0.2 and 0.4, and a decoder swap through the SDXL or
FLUX.2 autoencoder. Every edit is applied in the same way to real and fake images, with a seed per edit
and image, so false alarms on edited real photos can be measured.

### 8. White-box attack (L4)

```bash
sbatch -J pgd --gres=gpu:a30:1 --time=08:00:00 slurm/gpu.slurm scripts/11_pgd.py --targets npr univfd commfor
sbatch -J pgd_bfree --gres=gpu:a30:1 --time=08:00:00 slurm/gpu.slurm scripts/11_pgd.py --targets bfree
sbatch -J pgd_e2s50 --gres=gpu:a30:1 slurm/gpu.slurm scripts/11_pgd.py --targets npr univfd --eps 2 --steps 50 --tag _e2s50
sbatch -J pgd_e4s50 --gres=gpu:a30:1 slurm/gpu.slurm scripts/11_pgd.py --targets npr univfd --eps 4 --steps 50 --tag _e4s50
```

L4 is projected gradient descent (PGD) with an L-infinity budget. The attacker is assumed to have one
detector's weights and pushes each test-split fake towards "real" while changing no pixel by more than
epsilon. The main setting is epsilon 4/255 with 10 steps against NPR, UnivFD, B-Free and CommFor;
the two extra runs repeat NPR and UnivFD with 50 steps at epsilon 2/255 and 4/255. AIDE and AEROBLADE
are not targeted, because their scoring is not differentiable end to end, but they score every
attacked image, which measures how well the attack transfers.

Each run writes the attacked fakes as PNG and again as JPEG at quality 95, to test whether a single
re-save undoes the attack. The test reals are copied unchanged into the same two formats, so real and
fake images differ only by the attack. Gradients pass through a differentiable copy of each detector's
preprocessing, while scoring in step 9 uses the released pipeline, so any mismatch can only weaken the
attack. B-Free is the slowest target, about 4 s per image on an A30; to split it across GPUs, run
`--gens` with two generators per job and add `--skip_reals` to all but one job. `--limit 4` gives a
quick smoke test.

### 9. Scoring

```bash
sbatch -J score --gres=gpu:a40:1 --time=24:00:00 slurm/gpu.slurm scripts/07_score.py
```

Every image in the manifest is scored by every detector, and the scores are appended to
`results/scores/<detector>.csv`. Use `--dets`, `--levels`, `--ops` or `--groups` to score a subset.

### 10. Image quality, retraining and analysis

```bash
sbatch -J quality slurm/gpu.slurm scripts/08b_quality.py
sbatch -J retrain slurm/gpu.slurm scripts/09_retrain.py
python scripts/08_analyze.py
python scripts/10_figures.py
python scripts/12_examples.py
python scripts/13_double_jpeg.py
```

`08b_quality.py` measures PSNR and LPIPS between each edited image and its clean version.
`09_retrain.py` trains a logistic-regression head on frozen CLIP features from three generators and
six edits, and tests it on the other three generators and nine held-out edits. `12_examples.py` draws
the example-image figures and `13_double_jpeg.py` checks whether COCO's earlier JPEG compression
affects the detectors.

### Running steps 5 to 10 in one go

Once all six generators have 500 images, one command submits alignment, L1 to L3, scoring, quality,
retraining and analysis as a chain of dependent Slurm jobs. The L4 attacks run in parallel with the
L1 to L3 edits, and B-Free's attack is split over three GPUs:

```bash
bash slurm/run_pipeline.sh
```

Add `--skip-l3` or `--skip-l4` to leave out the slow regeneration edits or the white-box attacks.

Follow progress with `squeue -u $USER` and the files in `logs/`.

## Where each result in the report comes from

| Report item | File in `results/` |
| --- | --- |
| Fig. 2, example images per generator | `figures/fig10_examples_generators.*` |
| Fig. 3, example edits | `figures/fig12_examples_attacks.*` |
| Table VI, install check against published GenImage numbers | `tables/rq1_genimage_sanity.csv` |
| Table VII, clean AUC and catch rate per generator | `tables/rq1_clean.csv`, `tables/calibration.csv` |
| Pairwise DeLong tests | `tables/rq1_delong.csv` |
| Fig. 4, format reliance | `tables/rq1_format.csv`, `figures/fig2_format_reliance.*` |
| Table VIII and Fig. 5, decoder probes | `tables/rq2_probes.csv`, `tables/rq2_spearman.csv`, `figures/fig5_probes_vs_generators.*` |
| Table IX and Fig. 6, L1 to L3 edits | `tables/rq3_attacks.csv`, `figures/fig3_attacks_by_detector.*` |
| Table X and Fig. 7, L3 controls and AI-edited real photos | `tables/rq3_l3_controls.csv`, `tables/rq3_ai_edited.csv`, `figures/fig4_ai_edited_reals.*` |
| Table XI and Fig. 8, targeted attack and transfer | `tables/rq3_l4_pgd.csv`, `tables/rq3_l4_family.csv`, `figures/fig8_pgd_transfer.*` |
| Fig. 9, detector pairs | `tables/rq4_pairs.csv`, `figures/fig6_pairs_kappa_vs_gain.*` |
| Table XII, ensembles | `tables/rq4_ensembles.csv` |
| Table XIII, retrained CLIP head | `tables/rq4_retrain.csv` |
| Image quality of every edit | `tables/quality.csv`, `quality_per_image.csv` |
| Double-JPEG limitation | `tables/limit_double_jpeg.csv` |

## Hardware and run time

All experiments ran on the TAMU HPRC FASTER cluster, one NVIDIA A30 (24 GB) or A40 (48 GB) per job,
with 8 CPU cores and 96 GB of memory. Generation took about 7 s per image for SDXL, 19 to 20 s for
FLUX.1 and FLUX.2, 43 s for Qwen-Image and 132 s for GLM-Image. Scoring all 124,200 images takes
roughly a day of GPU time across the six detectors. Everything after scoring runs on a CPU.

## Practical notes

Images are stored as one uncompressed zip archive per level, edit and group, for example
`data/images/L1/jpeg75/real.zip`, because the cluster limits the number of files per user. The bytes
inside are the JPEG or PNG files themselves, and `common.open_image(path)` reads any path in the
manifest, such as `data/images/L1/jpeg75/real.zip/000000378284.jpg`.

Results are deterministic up to GPU numerics: COCO selection uses seed 2026, generation uses the COCO
image id as the seed, every edit is seeded per image, and the bootstrap is seeded.

Score on a GPU, as we did. GPU scoring is repeatable: the same image scored in different jobs gets the
same score. On a CPU, five detectors agree with our scores to within 1%, but AIDE's scores can differ
noticeably, because its very large ConvNeXt backbone is sensitive to the small arithmetic differences
between CPU and GPU.

AEROBLADE runs out of memory on 161 very large raw GenImage files on a 24 GB GPU. This affects only
the raw anchor check, not any result in the main tables.

## Responsible release

Several of our experiments are evasion techniques. The code for every level, including the white-box
attack (L4), is included so that each result in the report can be checked and rerun. L4 is the
standard PGD attack of Madry et al. and needs the target detector's weights, so it measures how
robust published detectors are rather than giving a new way around them. We do not publish any
attacked, laundered or decoder-swapped images; they can only be rebuilt by running the pipeline. All real photos come from the public COCO validation set and all
prompts are COCO captions of everyday scenes.
