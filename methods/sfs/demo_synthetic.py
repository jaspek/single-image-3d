
"""Controlled synthetic experiment for Shape from Shading.

Tests the reconstruction on a known surface using the same
reflectance model as the solver.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from run import tsai_shah


# 1. Create a Gaussian surface with known ground truth depth.
size = 128

y, x = np.mgrid[0:size, 0:size]

x = (x - size / 2) / 25
y = (y - size / 2) / 25

z_true = 5 * np.exp(-(x**2 + y**2) / 2)

# Match the zero boundary conditions of the solver.
window = np.sin(np.linspace(0, np.pi, size))
z_true *= np.outer(window, window)


# 2. Calculate surface gradients using backward differences.
p = np.zeros_like(z_true)
q = np.zeros_like(z_true)

p[:, 1:] = z_true[:, 1:] - z_true[:, :-1]
q[1:, :] = z_true[1:, :] - z_true[:-1, :]


# 3. Define a known light direction for the controlled experiment.
tilt = 0
slant = 30

lx = np.sin(np.deg2rad(slant))
ly = 0.0
lz = np.cos(np.deg2rad(slant))


# 4. Generate a grayscale image using Lambertian reflectance.
gray = (lx * p + ly * q + lz) / np.sqrt(
    1 + p**2 + q**2
)

# Keep image intensities within the valid range [0, 1].
gray = np.clip(gray, 0, 1)


# 5. Reconstruct relative depth using the known lighting direction.
z_pred = tsai_shah(
    gray,
    tilt_deg=tilt,
    slant_deg=slant,
    iters=500
)


# 6. Align predicted depth to ground truth using scale and offset.
A = np.column_stack([
    z_pred.ravel(),
    np.ones(z_pred.size)
])

scale, offset = np.linalg.lstsq(
    A, z_true.ravel(), rcond=None
)[0]

z_aligned = scale * z_pred + offset


# 7. Measure reconstruction error after affine alignment.
rmse = np.sqrt(
    np.mean((z_aligned - z_true)**2)
)

print("Synthetic experiment")
print("RMSE:", rmse)
print("Scale:", scale)
print("Offset:", offset)
print("Finite:", np.isfinite(z_pred).all())

# Compare against a constant surface at the mean ground truth depth.
baseline_rmse = np.std(z_true)

print("Constant baseline RMSE:", baseline_rmse)
print("Improvement (%):",
      100 * (1 - rmse / baseline_rmse))

# Normalize the error by the ground truth depth range.
nrmse = rmse / np.ptp(z_true)
print("Normalized RMSE:", nrmse)


# 8. Visualize the input, ground truth, prediction and error.
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

axes[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Input image")

axes[1].imshow(z_true, cmap="viridis")
axes[1].set_title("Ground truth depth")

# Use the ground truth color range for a fair visual comparison.
axes[2].imshow(
    z_aligned,
    cmap="viridis",
    vmin=z_true.min(),
    vmax=z_true.max()
)
axes[2].set_title("SfS prediction (aligned)")

axes[3].imshow(
    np.abs(z_aligned - z_true),
    cmap="inferno"
)
axes[3].set_title("Absolute error")

for ax in axes:
    ax.axis("off")

fig.suptitle(f"Tsai-Shah SfS | RMSE: {rmse:.3e}")

fig.colorbar(
    axes[3].images[0],
    ax=axes[3],
    fraction=0.046,
    pad=0.04
)
plt.tight_layout()


# Save the visualization for documentation and presentation.
out = Path("outputs/sfs/synthetic")
out.mkdir(parents=True, exist_ok=True)

plt.savefig(out / "synthetic_result.png", dpi=150)
plt.show()
