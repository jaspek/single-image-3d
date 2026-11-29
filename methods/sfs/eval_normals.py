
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
    ds = NYUDepthV2("data/nyu")
    ids = io.read_subset("configs/subset_nyu.txt")

    direct_rows = []
    perspective_rows = []

    for i in ids:
        gt = ds.depth(i)
        pred = io.load_depth("sfs", i)
        direct_n = io.load_normals("sfs", i)

        if pred is None or direct_n is None:
            continue

        mask = eval_mask(
            gt, MIN_DEPTH, MAX_DEPTH, EIGEN_CROP
        )

        pred_a = align_pred(
            pred, gt, mask, "affine", "depth"
        )

        pred_a = np.clip(
            pred_a, MIN_DEPTH, MAX_DEPTH
        )

        gt_n = normals_from_depth(gt, K)
        perspective_n = normals_from_depth(pred_a, K)

        # Use the same valid pixels for both methods
        common_mask = (
            mask
            & np.isfinite(direct_n).all(axis=-1)
            & np.isfinite(perspective_n).all(axis=-1)
            & np.isfinite(gt_n).all(axis=-1)
        )

        direct_rows.append(
            normal_metrics(direct_n, gt_n, common_mask)
        )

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

    for m in [
        "mean_deg", "median_deg",
        "rmse_deg", "p11", "p22", "p30"
    ]:
        d = np.mean([r[m] for r in direct_rows])
        p = np.mean([r[m] for r in perspective_rows])

        print(f"{m:15s} {d:12.4f} {p:12.4f}")


if __name__ == "__main__":
    main()
