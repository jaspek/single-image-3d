
"""Compare direct SfS normals and aligned-depth normals."""

import numpy as np

from si3d import io
from si3d.datasets import NYUDepthV2
from si3d.datasets.nyu import (
    K, EIGEN_CROP, MIN_DEPTH, MAX_DEPTH
)
from si3d.eval import (
    align_pred, eval_mask,
    normals_from_depth, normal_metrics
)


def main():
    # Load the dataset and shared subset.
    ds = NYUDepthV2("data/nyu")
    ids = io.read_subset("configs/subset_nyu.txt")

    direct_rows = []
    perspective_rows = []

    for i in ids:

        # Load ground truth, predicted depth and direct SfS normals.
        gt = ds.depth(i)
        pred = io.load_depth("sfs", i)
        direct_n = io.load_normals("sfs", i)

        if pred is None or direct_n is None:
            continue

        # Select valid pixels within the standard NYU evaluation crop.
        mask = eval_mask(
            gt, MIN_DEPTH, MAX_DEPTH, EIGEN_CROP
        )

        # Align relative depth to ground truth using scale and offset.
        pred_a = align_pred(
            pred, gt, mask, "affine", "depth"
        )

        # Restrict aligned depth to the valid NYU depth range.
        pred_a = np.clip(
            pred_a, MIN_DEPTH, MAX_DEPTH
        )

        # Calculate perspective normals using camera intrinsics.
        gt_n = normals_from_depth(gt, K)
        perspective_n = normals_from_depth(pred_a, K)

        # Use the same valid pixels for a fair comparison.
        common_mask = (
            mask
            & np.isfinite(direct_n).all(axis=-1)
            & np.isfinite(perspective_n).all(axis=-1)
            & np.isfinite(gt_n).all(axis=-1)
        )

        # Evaluate normals calculated directly from SfS gradients.
        direct_rows.append(
            normal_metrics(direct_n, gt_n, common_mask)
        )

        # Evaluate perspective normals from the aligned depth map.
        perspective_rows.append(
            normal_metrics(
                perspective_n, gt_n, common_mask
            )
        )

    print("Surface normal comparison")
    print("Frames:", len(direct_rows))

    print(
        f"{'Metric':15s} "
        f"{'Direct SfS':>12s} "
        f"{'Perspective':>12s}"
    )

    # Compare average angular errors and accuracy thresholds.
    for m in [
        "mean_deg", "median_deg",
        "rmse_deg", "p11", "p22", "p30"
    ]:
        d = np.mean([r[m] for r in direct_rows])
        p = np.mean([r[m] for r in perspective_rows])

        print(f"{m:15s} {d:12.4f} {p:12.4f}")


if __name__ == "__main__":
    main()
