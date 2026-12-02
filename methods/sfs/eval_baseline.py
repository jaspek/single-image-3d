
"""Compare SfS against a constant-depth baseline on NYU."""

import numpy as np

from si3d import io
from si3d.datasets import NYUDepthV2
from si3d.datasets.nyu import EIGEN_CROP, MIN_DEPTH, MAX_DEPTH
from si3d.eval import align_pred, depth_metrics, eval_mask
from si3d.eval.depth import METRIC_NAMES


def main():
    # Load the dataset and shared subset.
    ds = NYUDepthV2("data/nyu")
    ids = io.read_subset("configs/subset_nyu.txt")

    baseline_rows = []
    sfs_rows = []
    scales = []

    for i in ids:

        # Load ground truth and select valid evaluation pixels.
        gt = ds.depth(i)
        mask = eval_mask(
            gt, MIN_DEPTH, MAX_DEPTH, EIGEN_CROP
        )

        # Load the saved SfS prediction.
        pred = io.load_depth("sfs", i)

        if pred is None:
            continue

        # Create an oracle baseline using the mean valid ground truth depth.
        constant = np.mean(gt[mask])
        baseline = np.full(
            gt.shape, constant, dtype=np.float64
        )

        # Evaluate the constant-depth baseline.
        baseline_rows.append(
            depth_metrics(
                baseline, gt, mask, MIN_DEPTH, MAX_DEPTH
            )
        )

        # Align relative SfS depth to ground truth using scale and offset.
        pred_a = align_pred(
            pred, gt, mask, "affine", "depth"
        )

        # Evaluate SfS using the same metrics and valid pixels.
        sfs_rows.append(
            depth_metrics(
                pred_a, gt, mask, MIN_DEPTH, MAX_DEPTH
            )
        )

        # Inspect the affine scale to detect reversed depth ordering.
        A = np.column_stack([
            pred[mask],
            np.ones(mask.sum())
        ])

        scale, offset = np.linalg.lstsq(
            A, gt[mask], rcond=None
        )[0]

        scales.append(scale)

    print("NYU constant baseline comparison")
    print("Frames:", len(sfs_rows))

    print(f"{'Metric':12s} {'Baseline':>12s} {'SfS':>12s}")

    # Compare average evaluation metrics across all processed images.
    for m in METRIC_NAMES:
        b = np.mean([r[m] for r in baseline_rows])
        s = np.mean([r[m] for r in sfs_rows])

        print(f"{m:12s} {b:12.4f} {s:12.4f}")

    # Calculate the percentage reduction in RMSE.
    b_rmse = np.mean([r["rmse"] for r in baseline_rows])
    s_rmse = np.mean([r["rmse"] for r in sfs_rows])

    print("RMSE improvement (%):",
          100 * (1 - s_rmse / b_rmse))

    # Count images with a negative scale during affine alignment.
    print("Negative affine scales:",
          np.sum(np.array(scales) < 0),
          "/", len(scales))


if __name__ == "__main__":
    main()
