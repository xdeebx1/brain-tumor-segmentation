# Brain tumour segmentation — BraTS 2021

Segmenting brain tumours on MRI (locating the tumour and drawing its boundary) with a
**ready-trained model, no training of our own**: the official nnU-Net model from MIC-DKFZ,
trained on the BraTS 2021 training set.

* Model: `MIC-DKFZ/nnUNet_brats2021` → `Dataset137_BraTS2021`, `nnUNetTrainer__nnUNetPlans__3d_fullres`
* Weights: https://huggingface.co/MIC-DKFZ/nnUNet_brats2021 (downloaded automatically)
* Licence: **CC BY-NC-4.0 — non-commercial**. The BraTS 2021 data has its own terms: cite the challenge
  papers and acknowledge Synapse ID `syn25829067`.
* Trained on: the 1,251 BraTS 2021 training cases (4 MRI channels each).

## Measured results (not the author's numbers — measured here)

20 real BraTS 2021 patients that the model's fold never saw in training (fold 0's 250-case
validation split, 20 cases picked evenly across it), Dice and IoU against the expert masks:

| Region | Dice | IoU |
| --- | --- | --- |
| Whole tumour (WT) | **0.951** | 0.909 |
| Tumour core (TC) | **0.897** | 0.854 |
| Enhancing tumour (ET) | **0.821** | 0.762 |

Per class:

| Class | Dice | IoU |
| --- | --- | --- |
| ED — edema | 0.897 | 0.822 |
| NCR — necrotic core | 0.757 | 0.688 |
| ET — enhancing | 0.821 | 0.762 |

Mean Dice over the three regions: 0.889.

**Where it fails:** 2 of the 20 cases scored 0 on core and enhancing (`BraTS2021_00597`,
`BraTS2021_01496`) — small or absent enhancing tumour, the model misses it completely.
Those two drag the core and enhancing averages down.

For reference, the model's own 250-case fold-0 cross-validation: WT Dice 0.936 / IoU 0.887,
TC 0.919 / 0.875, ET 0.864 / 0.802. The 20-case sample above sits in the same range.

Per-case numbers: [`metrics.json`](metrics.json).

Example outputs (expert mask | model | outlines, on the axial FLAIR slice):

| Case | What it shows |
| --- | --- |
| ![00211](example-BraTS2021_00211.png) | a clean case, Dice WT 0.991 / TC 0.991 / ET 0.974 |
| ![00000](example-BraTS2021_00000.png) | Dice WT 0.959 / TC 0.981 / ET 0.962 |
| ![01237](example-BraTS2021_01237.png) | a harder case, Dice WT 0.886 / TC 0.870 / ET 0.806 |
| ![00597](example-BraTS2021_00597.png) | the failure case: whole tumour found, core and enhancing missed |

## How to run it

### On Kaggle (free GPU, what we used)

1. Create a notebook, **turn the GPU on** (Settings → Accelerator → GPU T4).
2. Attach a BraTS 2021 dataset (we used `dschettler8845/brats-2021-task1`).
3. Run `brats_nnunet_inference.ipynb` — it installs nnU-Net, downloads the weights, segments the
   cases you list and prints Dice/IoU.

### Anywhere else

```bash
pip install nnunetv2==2.9.2 nibabel matplotlib
python nnunet_brats.py --data-dir ./cases --out-dir ./run
```

`./cases` holds one folder per patient:

```
cases/BraTS2021_00000/BraTS2021_00000_t1.nii.gz     # T1
cases/BraTS2021_00000/BraTS2021_00000_t1ce.nii.gz   # T1 with contrast
cases/BraTS2021_00000/BraTS2021_00000_t2.nii.gz     # T2
cases/BraTS2021_00000/BraTS2021_00000_flair.nii.gz  # FLAIR
cases/BraTS2021_00000/BraTS2021_00000_seg.nii.gz    # optional: expert mask, only to score the result
```

The simplest single command (one case, no code):

```bash
nnUNetv2_hub predict brats2021 -i t1.nii.gz t1ce.nii.gz t2.nii.gz flair.nii.gz -o seg.nii.gz
```

In Python:

```python
from nnunetv2.hub import load
model = load("brats2021")                      # downloads the weights once
seg = model.predict(["t1.nii.gz", "t1ce.nii.gz", "t2.nii.gz", "flair.nii.gz"])
```

**Input:** the four MRI channels of one patient, in that order (T1, T1ce, T2, FLAIR), `.nii.gz`.
**Output:** a mask in the same geometry as the input, where

| Value | Meaning |
| --- | --- |
| 0 | background |
| 1 | whole tumour (edema region) |
| 2 | tumour core (necrotic) |
| 3 | enhancing tumour |

Note the label order is the model's own (BraTS raw labels 1/2/4 = NCR/ED/ET are remapped to
2/1/3 inside the model). `nnunet_brats.py` handles that mapping when it scores a case.

## What is in this repo

| File | What it is |
| --- | --- |
| `nnunet_brats.py` | the whole pipeline: segment a folder of cases, score against expert masks, draw overlays |
| `brats_nnunet_inference.ipynb` | the same thing as a Kaggle notebook |
| `metrics.json` | Dice and IoU for the 20 validation cases, per case and averaged |
| `example-*.png` | overlays: expert mask, model mask, and the two outlines on the MRI |

Weights are **not** in this repo (they are 63 MB per fold and licensed separately) — they are
downloaded from Hugging Face by the code.

## Costs and limits seen so far

* Scoring 20 cases (no GPU needed, masks only) took about 3 minutes on a Kaggle CPU.
* Segmenting a new case on Kaggle's free GPU (Tesla T4): the model loads in ~13 s, then a case takes
  ~1.5 s (first case ~13 s while the GPU warms up). No test-time mirroring; `--tta` makes it up to 8x slower.
* Kaggle's free GPU has a weekly hour cap, which is why nothing here trains a model.

## Credits

* nnU-Net: Isensee F. et al., *Nature Methods* 18(2), 203–211 (2021).
* BraTS 2021: Baid U. et al., arXiv:2107.02314; Menze B. et al., *IEEE TMI* 34(10), 1993–2024 (2015);
  Bakas S. et al., *Scientific Data* 4, 170117 (2017).
