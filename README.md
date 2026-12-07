# ViT-S video model, no teacher

A small video transformer (VideoMAE V2 ViT-S, 21.9 M parameters) fine-tuned end to end on 16 RGB frames at 8 fps to predict an imminent collision, with only Nexar's own yes/no labels and no teacher model. On the official Nexar test it scores AP 0.857 / AUC 0.867. It is the control for [vits-badas-distilled-student](../vits-badas-distilled-student/): the same network and recipe with BADAS-Open's soft labels reaches 0.891 / 0.903. Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/9279be5e-d53f-4f18-8ae9-71e73ec5cd7d


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.201) and danger level (red line, 0.927), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 1.87 s | 0.98 |
| 01333 | normal driving | no collision | 2.20 s | 0.74 |
| 00546 | collision | collision marked at 8.0 s | 0.27 s | 0.97 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| **5** | **ViT-S, no teacher (ours)** | **21.9 M** | **0.848** | **0.855** | **0.857** | **0.867** | **23.5%** |
| 6 | Two-frame features + GRU (ours) | 23.6 M | 0.823 | 0.853 | 0.844 | 0.863 | 22.5% |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).

## What worked / what failed

- Without a teacher: AP 0.857 / AUC 0.867 and 23.5% false alarms at 80% recall [1]. That is above the GRU (0.844), RiskProp (0.819), X3D-S (0.771) and naive (0.740) models and below the two-frame models with yes/no labels (0.868) and horizons (0.882).
- 'No teacher' means no BADAS-Open soft labels. The backbone starts from VideoMAE V2's ViT-S distilled from ViT-g (Kinetics K710 weights), which `Student` loads if you supply the file.
- In the demo it warns on collision clip 00665 at 1.9 s (6.1 s before the marked collision) and on 00546 at 0.27 s, and also on the normal clip 01333 at 2.2 s (peak 0.74). Three clips are an illustration, not a measurement.
- Distillation then added 0.034 AP (sibling repo).

## How it works

```mermaid
flowchart LR
    V[16 frames at 8 fps, 224x224] --> A[flip + photometric augmentation]
    A --> N["VideoMAE V2 ViT-S, tubelet 2, mean pooling"]
    N --> H[linear head, 1 logit]
    H --> R[collision risk]
    Y["labels: yes if the window ends within 1.5 s before the collision; no if 2.5 s or more before, or normal driving"] --> H
```

- `fcw_student.Student`: VideoMAE V2 `vit_small_patch16_224` (16 frames, tubelet size 2, drop-path 0.1, mean pooling) with one output. The network definition is **not included** (licence unverified here): fetch `modeling_finetune.py` from the VideoMAE V2 repository into `third_party/`, and pass `weights=` pointing to the K710-distilled ViT-S checkpoint.
- Frame cache (`build_cache`): 224x224 frames at 8 fps, 40 frames per training clip and 24 per test clip; the whole picture is squashed to 224x224 (deviation from BADAS's centre crop).
- Training (`train_student`): AdamW, layer-wise learning-rate decay 0.75, 2 warm-up epochs, cosine schedule, gradient clip 5, positives drawn twice, flip + photometric augmentation; best validation epoch kept. Original run: 20 epochs, batch 8 with gradient checkpointing (batch 16 ran out of memory on an L4).
- Scoring (`score_test`, `official`): risk of the window ending at the last frame of each official clip; Nexar's grouping and `solution.csv` give public/private mAP, AP, AUC and the false-alarm rate at 80% recall.

## How to train

Needs the Nexar data (train videos about 25 GB plus the two official test sets, about 6 GB), a GPU with about 24 GB, `third_party/modeling_finetune.py` and the ViT-S weights.
```python
import sys; sys.path.insert(0, "src/fcw")
import fcw_student as S, torch
rows = S.train_rows(DATA, split); S.build_cache(rows, CACHE); S.build_cache(S.test_rows(DATA), CACHE)
clips = {p: S.load_cache(CACHE, p) for p in ("train", "val", "test-public", "test-private")}
device = torch.device("cuda"); student = S.Student("vit_s_k710_dl_from_giant.pth").to(device); student.net.with_cp = True
S.train_student(student, clips["train"], clips["val"], device, "work", "student_vits", epochs=20, batch=8)
scores = S.score_test(student, clips["test-public"] + clips["test-private"], device)
print(S.official(scores, DATA + "/solution.csv"))
```
Originally run in Colab (section 3.4 of the zoo notebook); not re-run end to end after the copy (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
curl -L https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py -o third_party/modeling_finetune.py   # URL path unverified
python scripts/smoke.py                              # builds the ViT-S, runs a synthetic 16-frame window and one training step (reads third_party/, or pass --code-dir DIR)
python scripts/render_demo.py --out media/demo.mp4
```
`scripts/smoke.py` exits with a message if `modeling_finetune.py` is missing.

## Checkpoints

No PyTorch weights of this model were found on the machine used to prepare this repo, and none appears in the cloud-drive checkpoint listing (searched by name). See `release/CHECKPOINTS.md` and `release/DRIVE_CHECKPOINTS_WANTED.txt`.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- Single run, single seed; gaps below about 0.01 AP are not meaningful.
- Scored at the last frame of each clip; the benchmark does not measure false alarms per hour of driving.
- Phone latency of this exact model was not measured here.
- The weights are not published here: no local checkpoint of this run was found on the machine used to prepare the repo.

## Citation of work built on

- VideoMAE V2, Wang et al., CVPR 2023, arXiv 2303.16727.
- BADAS (Nexar), arXiv 2510.14876: the recipe followed, scaled down.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
