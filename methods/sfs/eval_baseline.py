
"""Compare SfS against a constant-depth baseline on NYU."""

import numpy as np

from si3d import io
from si3d.datasets import NYUDepthV2
from si3d.datasets.nyu import EIGEN_CROP, MIN_DEPTH, MAX_DEPTH
from si3d.eval import align_pred, depth_metrics, eval_mask
from si3d.eval.depth import METRIC_NAMES


def main():
    ds = NYUDepthV2("data/nyu")
    ids = io.read_subset("configs/subset_nyu.txt")

    baseline_rows = []
    sfs_rows = []
    scales = []

    for i in ids:
        gt = ds.depth(i)
        mask = eval_mask(
            gt, MIN_DEPTH, MAX_DEPTH, EIGEN_CROP
        )

        pred = io.load_depth("sfs", i)

        if pred is None:
            continue

        # Constant-depth oracle baseline
        constant = np.mean(gt[mask])
        baseline = np.full(
            gt.shape, constant, dtype=np.float64
        )

        baseline_rows.append(
            depth_metrics(
                baseline, gt, mask, MIN_DEPTH, MAX_DEPTH
            )
        )

        # SfS with the shared affine alignment
        pred_a = align_pred(
            pred, gt, mask, "affine", "depth"
        )

        sfs_rows.append(
            depth_metrics(
                pred_a, gt, mask, MIN_DEPTH, MAX_DEPTH
            )
        )

        # Inspect affine scale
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

    for m in METRIC_NAMES:
        b = np.mean([r[m] for r in baseline_rows])
        s = np.mean([r[m] for r in sfs_rows])

        print(f"{m:12s} {b:12.4f} {s:12.4f}")

    b_rmse = np.mean([r["rmse"] for r in baseline_rows])
    s_rmse = np.mean([r["rmse"] for r in sfs_rows])

    print("RMSE improvement (%):",
          100 * (1 - s_rmse / b_rmse))

    print("Negative affine scales:",
          np.sum(np.array(scales) < 0),
          "/", len(scales))


if __name__ == "__main__":
    main()
