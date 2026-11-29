# Shape from Shading (Classical)

## Method

This implementation follows the linear approximation approach of Tsai and Shah (1994), *Shape from Shading Using Linear Approximation*.

The method assumes:

- Lambertian surface reflectance.
- A single distant light source with known direction.
- Constant surface albedo.
- Orthographic projection.

The reflectance equation is linearized around the current depth estimate and solved using a Jacobi-style iterative update implemented in NumPy.

The current implementation includes numerical stabilization through derivative thresholding, damping, and update clipping. It is a preliminary Tsai–Shah-style implementation rather than a verified exact reproduction of the original paper.

## Implementation

- Input: grayscale image and light direction.
- Output: relative depth map and orthographic surface normals.
- Initial depth: zero.
- Boundary conditions: fixed zero values on the first row and column.
- Default light tilt: 0°.
- Default light slant: 30°.
- Default iterations: 200.
- Damping factor: 0.5.
- Derivative threshold: 1e-6.
- Update clipping range: [-1, 1].

## Files

| File | Description |
|---|---|
| `run.py` | SfS reconstruction and NYU dataset integration |
| `demo_synthetic.py` | Controlled synthetic reconstruction experiment |
| `eval_baseline.py` | Constant-depth baseline comparison |
| `eval_normals.py` | Direct and perspective normal comparison |

## Usage

Run the following commands from the repository root.

### Synthetic experiment

```bash
python methods/sfs/demo_synthetic.py
```

### NYU reconstruction

```bash
python methods/sfs/run.py --subset configs/subset_nyu.txt --iters 200
```

### Depth evaluation

```bash
python scripts/eval_depth.py --method sfs --align affine --normals
```

### Additional evaluations

```bash
python methods/sfs/eval_baseline.py
python methods/sfs/eval_normals.py
```

## Controlled Synthetic Experiment

A Gaussian surface with zero boundary conditions is generated and rendered using the Lambertian reflectance equation with a known light direction.

The reconstruction uses 500 iterations.

| Metric | Result |
|---|---:|
| Reconstruction RMSE | 0.00001997 |
| Normalized RMSE | 0.000003995 |
| Constant baseline RMSE | 1.201620 |
| RMSE improvement | 99.9983% |
| Affine scale | 1.000000008 |
| Affine offset | -0.000000022 |

The reconstructed surface closely matches the synthetic ground truth.

However, the image generation and reconstruction use matching reflectance models, discretization, and boundary conditions. Therefore, this experiment serves as an implementation sanity check rather than independent validation.

The visualization is saved to:

`outputs/sfs/synthetic/synthetic_result.png`

## NYU Depth V2 Evaluation

The method was evaluated on the shared subset of 50 NYU Depth V2 images using 200 iterations per image.

All 50 images were successfully reconstructed and evaluated.

Evaluation uses the Eigen crop, valid ground truth depths between 0.001 and 10 metres, and per-image affine alignment in depth space.

### Depth Results

| Metric | Constant baseline | SfS |
|---|---:|---:|
| AbsRel | 0.3769 | 0.3451 |
| SqRel | 0.5514 | 0.5043 |
| RMSE (m) | 1.0824 | 1.0137 |
| RMSE log | 0.3835 | 0.3576 |
| Log10 | 0.1372 | 0.1262 |
| Delta 1 | 0.4718 | 0.5108 |
| Delta 2 | 0.7468 | 0.7840 |
| Delta 3 | 0.8810 | 0.9024 |

The constant baseline uses the mean valid ground truth depth of each image. It is an oracle reference rather than a deployable prediction method.

SfS reduces the mean per-image RMSE by approximately 6.34% compared with this baseline.

Negative affine scales were observed in 23 out of 50 images (46%), indicating inconsistent relative depth orientation across the evaluated scenes.

### Surface Normal Results

| Metric | Direct SfS | Perspective |
|---|---:|---:|
| Mean angular error (deg) | 66.8181 | 62.4106 |
| Median angular error (deg) | 64.6422 | 61.1946 |
| Angular RMSE (deg) | 75.3551 | 70.3894 |
| Accuracy below 11.25 deg | 0.0416 | 0.0580 |
| Accuracy below 22.5 deg | 0.1052 | 0.1340 |
| Accuracy below 30 deg | 0.1573 | 0.1915 |

Direct normals are calculated from the relative SfS depth gradients under an orthographic assumption.

Perspective normals are calculated from affine-aligned and clipped depth using the NYU camera intrinsics. Both approaches are evaluated on the same valid pixels.

The perspective results are an additional diagnostic experiment, not an independent normal prediction. The difference cannot be attributed exclusively to the camera model because alignment and clipping are also applied.

### Runtime

- Total reconstruction time: approximately 4 minutes.
- Average reconstruction time: approximately 4.82 seconds per image.
- Implementation: NumPy on CPU.

These timings are specific to the experimental machine.

## Limitations

The assumptions of classical SfS are generally violated in real indoor scenes:

- Unknown and multiple light sources.
- Spatially varying surface albedo.
- Shadows, textures, and non-Lambertian materials.
- Perspective camera projection.
- Depth orientation and convex–concave ambiguities.
- Sensitivity to boundary conditions and numerical convergence.

Affine alignment uses ground truth depth and may reverse the predicted depth ordering. Therefore, the reported results do not represent absolute metric depth estimation.

Although the controlled synthetic experiment produces accurate reconstruction, the NYU results show limited performance under realistic imaging conditions.

## Future Work

- Validate the implementation against the original Tsai–Shah formulation.
- Perform independent Blender experiments using Lambertian objects, controlled lighting, and known ground truth depth.
- Investigate sensitivity to lighting direction and iteration count.
- Investigate the effect of boundary conditions.
- Compare with Depth Anything V2 on the same NYU subset.

Blender renders will be stored under `data/renders/`, with the experimental setup documented here.

## Reference

Tsai, P.-S., and Shah, M. (1994). Shape from Shading Using Linear Approximation. *Image and Vision Computing*, 12(8), 487–498.