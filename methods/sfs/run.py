"""Shape from shading on the NYU subset. Writes outputs/sfs/nyu/<id>.npy (relative depth)
and <id>_normals.npy.

    python methods/sfs/run.py --subset configs/subset_nyu.txt [--light-tilt 0 --light-slant 30]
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
    """Estimate relative depth using Tsai-Shah-style
    linear approximation and Jacobi iteration.
    """
    gray = np.asarray(gray, dtype=np.float64)

    # 1. Convert light angles to radians
    tilt = np.deg2rad(tilt_deg)
    slant = np.deg2rad(slant_deg)

    # 2. Light source direction
    lx = np.sin(slant) * np.cos(tilt)
    ly = np.sin(slant) * np.sin(tilt)
    lz = np.cos(slant)

    # 3. Initialize depth map
    z = np.zeros_like(gray)

    # Numerical stability parameters
    eps = 1e-6
    damping = 0.5

    # 4. Iterative depth reconstruction
    for _ in range(iters):

        center = z[1:, 1:]

        # Backward finite differences
        p = center - z[1:, :-1]
        q = center - z[:-1, 1:]

        # Lambertian reflectance
        denominator = np.sqrt(1.0 + p**2 + q**2)
        numerator = lx * p + ly * q + lz

        reflectance = numerator / denominator

        # Brightness residual
        residual = gray[1:, 1:] - reflectance

        # Derivative of reflectance with respect to Z
        derivative = (
            (lx + ly) / denominator
            - numerator * (p + q) / denominator**3
        )

        # Stable depth update
        delta = np.divide(
            residual,
            derivative,
            out=np.zeros_like(residual),
            where=np.abs(derivative) > eps
        )

        delta = np.clip(delta, -1.0, 1.0)

        # Jacobi update
        z_new = z.copy()
        z_new[1:, 1:] = center + damping * delta
        z = z_new

    return z.astype(np.float32)


def normals_from_z(z: np.ndarray) -> np.ndarray:
    p = np.gradient(z, axis=1)
    q = np.gradient(z, axis=0)

    n = np.stack([p, q, -np.ones_like(z)], axis=-1)

    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="configs/subset_nyu.txt")
    ap.add_argument("--data-root", default="data/nyu")
    ap.add_argument("--light-tilt", type=float, default=0.0)
    ap.add_argument("--light-slant", type=float, default=30.0)
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()

    ds = NYUDepthV2(a.data_root)
    for i in tqdm(io.read_subset(a.subset)):
        gray = ds.image(i).astype(np.float32).mean(axis=-1) / 255.0
        z = tsai_shah(gray, a.light_tilt, a.light_slant, a.iters)
        io.save_depth("sfs", i, z, normals_from_z(z))


if __name__ == "__main__":
    main()
