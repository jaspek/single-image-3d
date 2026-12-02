
"""Shape from Shading on the NYU subset.

Estimates relative depth and surface normals using a Tsai-Shah-style approach.

Usage:
    python methods/sfs/run.py --subset configs/subset_nyu.txt
"""

from __future__ import annotations

import argparse

import numpy as np
from tqdm import tqdm

from si3d import io
from si3d.datasets import NYUDepthV2


def tsai_shah(
    gray: np.ndarray,
    tilt_deg: float,
    slant_deg: float,
    iters: int = 200
) -> np.ndarray:
    """Estimate relative depth using linear approximation and Jacobi iteration."""

    gray = np.asarray(gray, dtype=np.float64)

    # Convert light angles to radians.
    tilt = np.deg2rad(tilt_deg)
    slant = np.deg2rad(slant_deg)

    # Calculate the 3D light direction from tilt and slant.
    lx = np.sin(slant) * np.cos(tilt)
    ly = np.sin(slant) * np.sin(tilt)
    lz = np.cos(slant)

    # Initialize the depth map as a flat surface.
    z = np.zeros_like(gray)

    # Avoid near-zero division and reduce unstable updates.
    eps = 1e-6
    damping = 0.5

    # Iteratively refine the depth estimate.
    for _ in range(iters):

        # Keep the first row and column fixed as boundary conditions.
        center = z[1:, 1:]

        # Calculate horizontal and vertical surface slopes.
        p = center - z[1:, :-1]
        q = center - z[:-1, 1:]

        # Predict surface brightness using Lambertian reflectance.
        denominator = np.sqrt(1.0 + p**2 + q**2)
        numerator = lx * p + ly * q + lz

        reflectance = numerator / denominator

        # Difference between observed and predicted brightness.
        residual = gray[1:, 1:] - reflectance

        # Calculate how reflectance changes with the current depth.
        derivative = (
            (lx + ly) / denominator
            - numerator * (p + q) / denominator**3
        )

        # Estimate depth correction and avoid near-zero derivatives.
        delta = np.divide(
            residual,
            derivative,
            out=np.zeros_like(residual),
            where=np.abs(derivative) > eps
        )

        # Limit large corrections for numerical stability.
        delta = np.clip(delta, -1.0, 1.0)

        # Jacobi update: use the previous depth map for all corrections.
        z_new = z.copy()
        z_new[1:, 1:] = center + damping * delta
        z = z_new

    return z.astype(np.float32)


def normals_from_z(z: np.ndarray) -> np.ndarray:
    """Calculate unit surface normals from relative depth."""

    # Compute horizontal and vertical depth gradients.
    p = np.gradient(z, axis=1)
    q = np.gradient(z, axis=0)

    # Construct camera-facing normals and normalize them.
    n = np.stack([p, q, -np.ones_like(z)], axis=-1)

    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def main() -> None:

    # Configure dataset, lighting and iteration parameters.
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="configs/subset_nyu.txt")
    ap.add_argument("--data-root", default="data/nyu")
    ap.add_argument("--light-tilt", type=float, default=0.0)
    ap.add_argument("--light-slant", type=float, default=30.0)
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()

    # Load the dataset and process the selected images.
    ds = NYUDepthV2(a.data_root)
    for i in tqdm(io.read_subset(a.subset)):

        # Convert RGB to grayscale and normalize to [0, 1].
        gray = ds.image(i).astype(np.float32).mean(axis=-1) / 255.0

        # Reconstruct relative depth.
        z = tsai_shah(gray, a.light_tilt, a.light_slant, a.iters)

        # Save depth and surface normals for evaluation.
        io.save_depth("sfs", i, z, normals_from_z(z))


if __name__ == "__main__":
    main()
