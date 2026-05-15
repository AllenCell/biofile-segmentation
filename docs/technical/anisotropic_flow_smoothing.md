# Anisotropic Flow Smoothing: Mathematical Foundation

This document explains the mathematical basis for anisotropic Gaussian smoothing in Cellpose 3D segmentation, which fixes ring artifacts that occur with highly anisotropic microscopy data.

## Problem Summary

**Ring artifacts** appear in 3D nuclei segmentation masks when using Cellpose 4's `do_3D=True` mode with anisotropic voxels (e.g., Z spacing 6x larger than XY). The artifact manifests as hollow donut-shaped masks instead of solid nuclei.

**Root Cause**: The Euler integration in `dynamics.py:steps_interp()` follows flow vectors to converge pixels to cell centers. When Z flows are noisy/inconsistent (common with high anisotropy), pixels form circular orbits instead of converging to a single point.

**Current Workaround**: `flow3D_smooth` applies isotropic Gaussian smoothing:
```python
dP = gaussian_filter(dP, (0, flow3D_smooth, flow3D_smooth, flow3D_smooth))
```
Same sigma for Z, Y, X - but with 6:1 anisotropy, Z needs MORE smoothing than XY.

**Side Effect**: High isotropic smoothing (e.g., sigma=3) fixes rings but blurs XY boundaries by 2-3 pixels.

---

## Mathematical Foundation

### 1. Gradient Flow Fields and Differentiability Requirements

Cellpose uses a **gradient flow field** approach where each pixel is assigned a vector pointing toward the cell center. The neural network learns to predict these flow vectors:

$$\mathbf{F}(\mathbf{x}) = \nabla \phi(\mathbf{x})$$

where $\phi(\mathbf{x})$ is a potential field with minima at cell centers, and $\mathbf{F} = (F_z, F_y, F_x)$ is the 3D flow field.

For gradient-based optimization and Euler integration to converge, the flow field must satisfy **Lipschitz continuity**:

$$\|\mathbf{F}(\mathbf{x}_1) - \mathbf{F}(\mathbf{x}_2)\| \leq L \|\mathbf{x}_1 - \mathbf{x}_2\|$$

where $L$ is the Lipschitz constant. This ensures the vector field doesn't change "too fast" between adjacent points.

### 2. The Anisotropic Sampling Problem

In microscopy with anisotropic voxels (e.g., $\Delta z = 2\mu m$, $\Delta_{xy} = 0.325\mu m$, giving ratio $r = \Delta z / \Delta_{xy} \approx 6$), the **effective sampling rate** differs dramatically between axes:

$$f_z = \frac{1}{\Delta z}, \quad f_{xy} = \frac{1}{\Delta_{xy}}, \quad \frac{f_{xy}}{f_z} = r \approx 6$$

By the **Nyquist-Shannon theorem**, the maximum frequency that can be faithfully represented is:

$$f_{max} = \frac{f_s}{2}$$

This means the Z-axis can only represent frequencies up to $\frac{1}{2\Delta z}$, while XY can represent frequencies up to $\frac{1}{2\Delta_{xy}}$.

### 3. Discrete Gradients and Step Function Discontinuities

The neural network predicts flows on a discrete grid. The discrete gradient in Z is computed as:

$$\frac{\partial \phi}{\partial z}\bigg|_i \approx \frac{\phi_{i+1} - \phi_{i-1}}{2\Delta z}$$

With coarse Z sampling, this approximation has **truncation error** proportional to:

$$\epsilon_z \propto \frac{(\Delta z)^2}{6} \frac{\partial^3 \phi}{\partial z^3}$$

For the same underlying physical gradient, the **relative error** scales as:

$$\frac{\epsilon_z}{\epsilon_{xy}} \propto \left(\frac{\Delta z}{\Delta_{xy}}\right)^2 = r^2$$

With $r = 6$, the Z gradient error is **36x larger** than XY gradient error.

### 4. Critical Anisotropy Threshold: Why r > 3 Causes Instability

The Euler integration update rule is:

$$\mathbf{x}^{(t+1)} = \mathbf{x}^{(t)} + \eta \cdot \mathbf{F}(\mathbf{x}^{(t)})$$

where $\eta$ is the step size. For convergence, we require:

$$\eta < \frac{2}{L}$$

where $L$ is the Lipschitz constant of $\mathbf{F}$.

In the anisotropic case, the effective Lipschitz constants differ by axis:

$$L_z \approx \frac{\max|\nabla F_z|}{\Delta z}, \quad L_{xy} \approx \frac{\max|\nabla F_{xy}|}{\Delta_{xy}}$$

The ratio of Lipschitz constants is:

$$\frac{L_z}{L_{xy}} \propto \frac{\Delta_{xy}}{\Delta z} \cdot \frac{\text{noise}_z}{\text{noise}_{xy}}$$

When the sampling is coarse in Z, the discrete gradients exhibit **step-function behavior** between slices. A step function has **unbounded derivative** at discontinuities:

$$\frac{d}{dz}[\text{step}(z)] = \delta(z) \rightarrow \infty$$

This effectively makes $L_z \rightarrow \infty$ at slice boundaries, violating the convergence condition.

**Empirically, instability manifests when $r > 3$** because:
- At $r = 3$: Z sampling is 3x coarser, gradient error is 9x larger
- At $r = 6$: Z sampling is 6x coarser, gradient error is 36x larger
- The discrete Z flow becomes effectively **piecewise constant**, creating non-differentiable transitions

### 5. Ring Artifact Formation: Orbital Dynamics

When Z flows are inconsistent between slices, consider a pixel at position $(z_0, y_0, x_0)$ near a cell boundary. The flow field locally becomes:

$$\mathbf{F} = \begin{pmatrix} F_z + \epsilon_z(z) \\ F_y \\ F_x \end{pmatrix}$$

where $\epsilon_z(z)$ is a high-frequency noise term from the discrete Z sampling.

If $\epsilon_z$ has **opposite sign** on adjacent slices (common with step-function artifacts), the Euler integration creates an **oscillatory trajectory**:

$$z^{(t+2)} \approx z^{(t)} + \eta(F_z + \epsilon_z) + \eta(F_z - \epsilon_z) = z^{(t)} + 2\eta F_z$$

while the XY components converge normally. The result is that pixels spiral around the true convergence point in the XY plane while oscillating in Z, forming **ring/donut artifacts**.

### 6. Gaussian Smoothing as Lipschitz Regularization

Gaussian smoothing with kernel $G_\sigma$ acts as a **low-pass filter** that bounds the Lipschitz constant:

$$\mathbf{F}_{smooth} = G_\sigma * \mathbf{F}$$

The smoothed field has bounded derivatives:

$$\|\nabla \mathbf{F}_{smooth}\| \leq \frac{\|\mathbf{F}\|_{L^2}}{\sigma \sqrt{2\pi}}$$

The key insight is that the **required smoothing scales with sampling coarseness**:

$$\sigma_z \propto \Delta z, \quad \sigma_{xy} \propto \Delta_{xy}$$

Therefore, for anisotropic data:

$$\frac{\sigma_z}{\sigma_{xy}} = \frac{\Delta z}{\Delta_{xy}} = r$$

### 7. The Anisotropic Smoothing Solution

Instead of isotropic smoothing $G_{(\sigma, \sigma, \sigma)}$, we apply **anisotropic** smoothing:

$$G_{(\sigma_z, \sigma_y, \sigma_x)} \text{ where } \sigma_z = r \cdot \sigma_{xy}$$

This achieves:
1. **Sufficient Z regularization**: $\sigma_z$ is large enough to smooth step-function discontinuities
2. **Preserved XY resolution**: $\sigma_{xy}$ remains small, preserving boundary precision
3. **Matched Lipschitz constants**: After smoothing, $L_z \approx L_{xy}$, enabling stable Euler integration

### 8. Practical Parameter Selection

For anisotropy ratio $r$ and base smoothing $\sigma_0$:

$$\sigma_z = \sigma_0 \cdot r, \quad \sigma_{xy} = \sigma_0$$

**Recommended defaults:**
- For $r \approx 3$: $(\sigma_z, \sigma_{xy}) = (3.0, 1.0)$
- For $r \approx 6$: $(\sigma_z, \sigma_{xy}) = (3.0, 0.0)$ or $(6.0, 1.0)$

Setting $\sigma_{xy} = 0$ means no XY smoothing, maximally preserving lateral resolution while still regularizing Z.

---

## Summary Table

| Issue | Cause | Solution |
|-------|-------|----------|
| Non-differentiable Z gradients | Coarse Z sampling creates step functions | Gaussian smoothing restores continuity |
| Lipschitz violation | $L_z \gg L_{xy}$ causes Euler divergence | Anisotropic smoothing equalizes $L_z \approx L_{xy}$ |
| Ring artifacts | Oscillatory Z trajectories | Damped Z dynamics via increased $\sigma_z$ |
| XY boundary blur | Isotropic smoothing over-smooths XY | Anisotropic: large $\sigma_z$, small $\sigma_{xy}$ |

The anisotropic Gaussian smoothing is not merely a heuristic fix—it is the **mathematically correct regularization** for gradient flow fields on anisotropically-sampled grids, ensuring the Lipschitz continuity required for Euler integration convergence.

---

## Implementation

### Cellpose Requirement

**Important:** Anisotropic flow smoothing requires Cellpose ≥ 4.1.0.

Cellpose 4.1.0 (released March 18, 2026) added native support for tuple input on
`flow3D_smooth` via [PR #1408](https://github.com/MouseLand/cellpose/pull/1408),
enabling independent Z and XY smoothing. Earlier 4.x releases only accept scalar
values and require a local patch.

Upgrade your installation:

```bash
pip install --upgrade "cellpose>=4.1.0"
```

The original feature request lives at
[issue #1398](https://github.com/MouseLand/cellpose/issues/1398).

#### Fallback: Local Patching (older Cellpose only)

If your environment cannot be upgraded to 4.1.0+, modify `cellpose/models.py` in
your Cellpose installation. Find the `flow3D_smooth` handling code (around line
167) and replace:

```python
# Original (scalar only)
if flow3D_smooth > 0:
    models_logger.info(f"smoothing flows with sigma={flow3D_smooth}")
    dP = gaussian_filter(dP, (0, flow3D_smooth, flow3D_smooth, flow3D_smooth))
```

With:

```python
# Patched (scalar or tuple)
if flow3D_smooth:
    # Support both scalar (isotropic) and tuple (anisotropic) smoothing
    if isinstance(flow3D_smooth, (list, tuple)):
        # Anisotropic: (z_sigma, y_sigma, x_sigma)
        z_sigma, y_sigma, x_sigma = flow3D_smooth
        sigma = (0, z_sigma, y_sigma, x_sigma)
        models_logger.info(f"smoothing flows with anisotropic sigma=({z_sigma}, {y_sigma}, {x_sigma})")
    else:
        # Isotropic: single value (backwards compatible)
        sigma = (0, flow3D_smooth, flow3D_smooth, flow3D_smooth)
        models_logger.info(f"smoothing flows with sigma={flow3D_smooth}")
    dP = gaussian_filter(dP, sigma)
```

#### Compatibility Check

BFS automatically detects whether your Cellpose installation supports tuple input.
If you try to use anisotropic smoothing (different Z and XY values) without the
patch, BFS will raise a clear error message with instructions.

To check your installation:

```python
from bfs2.segmentation.cellpose_wrapper import check_cellpose_anisotropic_flow3d_support
print(f"Anisotropic support: {check_cellpose_anisotropic_flow3d_support()}")
```

### BFS Integration

BFS exposes separate Z and XY smoothing parameters in the UI:
- `seg_nuclei_flow3d_smooth_z` (default: 3.0)
- `seg_nuclei_flow3d_smooth_xy` (default: 0.0)
- `seg_cell_flow3d_smooth_z` (default: 3.0)
- `seg_cell_flow3d_smooth_xy` (default: 0.0)

These are combined into a tuple `(z, xy, xy)` and passed to Cellpose.

---

## References

- Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods*, 18(1), 100-106.
- Cellpose 4.0 documentation: https://cellpose.readthedocs.io/
- Euler method stability analysis: Butcher, J. C. (2016). *Numerical Methods for Ordinary Differential Equations*. Wiley.
