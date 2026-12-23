#!/usr/bin/env python3
"""
Brain tumour segmentation on BraTS 2021 with the pretrained nnU-Net v2 model.

Model  : MIC-DKFZ/nnUNet_brats2021 (Hugging Face) - nnU-Net, Dataset137_BraTS2021,
         trained on the 1,251 BraTS 2021 training cases.
Licence: weights and training data CC BY-NC-4.0 (non-commercial). BraTS 2021 terms also require
         citing the challenge papers and acknowledging Synapse ID syn25829067.

Input : one folder per case, BraTS2021_XXXXX_t1 / _t1ce / _t2 / _flair .nii.gz (+ optional _seg.nii.gz)
Output: a mask with 1 = whole tumour, 2 = tumour core, 3 = enhancing tumour,
        Dice and IoU per region if a ground-truth mask is present, and a PNG overlay per case.

Usage
  pip install nnunetv2==2.9.2 nibabel matplotlib
  python nnunet_brats.py --data-dir ./cases --out-dir ./run
"""
import argparse, glob, json, os, time
import numpy as np
import nibabel as nib

MODALITIES = ["t1", "t1ce", "t2", "flair"]      # channel order the model expects: 0,1,2,3
REGIONS = {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)}
CLASSES = {"ED": (1,), "NCR": (2,), "ET": (3,)}
# BraTS raw labels are 1 = NCR, 2 = ED, 4 = ET; the model's labels are
# 1 = whole tumour (edema), 2 = core (necrotic), 3 = enhancing.
RAW_TO_MODEL = {1: 2, 2: 1, 4: 3}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find_cases(data_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(data_dir, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        if all(os.path.exists(os.path.join(d, f"{name}_{m}.nii.gz")) for m in MODALITIES):
            out.append(name)
    return out


def dice_iou(pred, gt):
    inter = float((pred & gt).sum())
    p, g = float(pred.sum()), float(gt.sum())
    dice = 1.0 if (p + g) == 0 else 2 * inter / (p + g)
    union = p + g - inter
    return dice, (1.0 if union == 0 else inter / union)


def draw_overlay(flair, gt, pred, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    k = int(np.argmax((gt > 0).sum(axis=(0, 1))))
    cmap = ListedColormap(["none", "#2ecc71", "#e74c3c", "#f1c40f"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for a, mask, t in [(ax[0], gt, "Ground truth (expert mask)"), (ax[1], pred, "nnU-Net prediction")]:
        a.imshow(flair[:, :, k].T, cmap="gray")
        a.imshow(np.ma.masked_where(mask[:, :, k].T == 0, mask[:, :, k].T), cmap=cmap, vmin=0, vmax=3, alpha=.55)
        a.set_title(t); a.axis("off")
    ax[2].imshow(flair[:, :, k].T, cmap="gray")
    ax[2].contour(gt[:, :, k].T > 0, levels=[.5], colors="#2ecc71", linewidths=1.6)
    ax[2].contour(pred[:, :, k].T > 0, levels=[.5], colors="#e74c3c", linewidths=1.6)
    ax[2].set_title("green = ground truth, red = prediction"); ax[2].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder holding the BraTS case folders")
    ap.add_argument("--out-dir", default="run", help="where masks, metrics and overlays go")
    ap.add_argument("--cases", nargs="*", help="only these case ids")
    ap.add_argument("--hub-name", default="brats2021", help="'brats2021' or 'MIC-DKFZ/nnUNet_brats2021'")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    os.makedirs(os.path.join(out, "masks"), exist_ok=True)
    os.makedirs(os.path.join(out, "overlays"), exist_ok=True)

    cases = args.cases or find_cases(args.data_dir)
    if not cases:
        raise SystemExit(f"no BraTS cases found in {args.data_dir}")
    log(len(cases), "cases")

    from nnunetv2.hub import load
    t0 = time.time()
    model = load(args.hub_name)
    log("model loaded in %.1fs" % (time.time() - t0))

    rows = []
    for c in cases:
        d = os.path.join(args.data_dir, c)
        paths = [os.path.join(d, f"{c}_{m}.nii.gz") for m in MODALITIES]
        ref = nib.load(paths[3])
        t0 = time.time()
        seg = np.asarray(model.predict(paths)).astype(np.uint8)
        secs = round(time.time() - t0, 1)
        nib.save(nib.Nifti1Image(seg, ref.affine, ref.header),
                 os.path.join(out, "masks", f"{c}.nii.gz"))
        row = {"case": c, "seconds": secs}
        gt_path = os.path.join(d, f"{c}_seg.nii.gz")
        if os.path.exists(gt_path):
            raw = np.asarray(nib.load(gt_path).dataobj).astype(np.uint8)
            gt = np.zeros_like(raw)
            for k, v in RAW_TO_MODEL.items():
                gt[raw == k] = v
            for name, labels in {**REGIONS, **CLASSES}.items():
                dsc, iou = dice_iou(np.isin(seg, labels), np.isin(gt, labels))
                row[f"Dice_{name}"], row[f"IoU_{name}"] = round(dsc, 4), round(iou, 4)
            if not args.no_overlays:
                flair = np.asarray(nib.load(os.path.join(d, f"{c}_flair.nii.gz")).dataobj).astype(np.float32)
                title = (f"{c} - Dice: WT {row['Dice_WT']:.3f}  TC {row['Dice_TC']:.3f}  "
                         f"ET {row['Dice_ET']:.3f}")
                draw_overlay(flair, gt, seg, os.path.join(out, "overlays", f"{c}.png"), title)
        rows.append(row)
        log(row)

    if rows and "Dice_WT" in rows[0]:
        keys = [k for k in rows[0] if k.startswith(("Dice_", "IoU_"))]
        mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
        json.dump({"n_cases": len(rows), "per_case": rows, "mean": mean},
                  open(os.path.join(out, "metrics.json"), "w"), indent=2)
        log("MEAN", json.dumps(mean))


if __name__ == "__main__":
    main()
