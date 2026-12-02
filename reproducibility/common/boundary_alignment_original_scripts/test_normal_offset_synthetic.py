import importlib.util, sys, numpy as np
from scipy import ndimage
spec = importlib.util.spec_from_file_location("bam_new", __import__("os").path.join(__import__("os").path.dirname(__file__), "boundary_alignment_metric.py")); bam = importlib.util.module_from_spec(spec); spec.loader.exec_module(bam)
sp = (0.5, 0.1625, 0.1625); R = 4.0
shape = (40, 120, 120); c = np.array(shape) / 2
zz, yy, xx = np.indices(shape).astype(float)
r = np.sqrt(((zz - c[0]) * sp[0])**2 + ((yy - c[1]) * sp[1])**2 + ((xx - c[2]) * sp[2])**2)
truth = (r < R).astype(float)
# PSF-like blur: 0.25 um lateral, 0.6 um axial (sigma in voxels)
img0 = ndimage.gaussian_filter(truth, sigma=(0.6/sp[0], 0.25/sp[1], 0.25/sp[2])) * 1000 + 100
print("delta_um  median_offset  |off|median  resolvable  ridge  iou_ceiling  true_IoU")
for delta in (-0.5, -0.25, 0.0, 0.25, 0.5):
    mask = (r < R + delta).astype(np.int32)
    g = bam.compute_3d_gradient_magnitude(img0, sp, "sobel")
    df = bam.compute_normal_offset_metrics(g, mask, sp, noise_sigma_z=np.full(shape[0], 1.0))
    row = df.iloc[0]
    true_iou = ((r < R) & (r < R + delta)).sum() / ((r < R) | (r < R + delta)).sum()
    print(f"{delta:+.2f}     {row.no_offset_median_um:+.3f}        {row.no_abs_offset_median_um:.3f}      {row.no_resolvable_fraction:.2f}     {row.no_ridge_fraction_median:.2f}   {row.no_iou_ceiling:.3f}      {true_iou:.3f}")
print("\nnoise test (mask exact): noise_sd  CNR  resolvable  |off|median")
rng = np.random.default_rng(0)
mask = (r < R).astype(np.int32)
for sd in (5, 50, 150, 300, 600, 1000):
    img = img0 + rng.normal(0, sd, shape)
    g = bam.compute_3d_gradient_magnitude(img, sp, "sobel")
    bg = np.zeros(shape, np.int32); bg[r < R + 3] = 1   # noise from far background
    sig = bam.estimate_gradient_noise_per_z(g, bg, sp)
    df = bam.compute_normal_offset_metrics(g, mask, sp, noise_sigma_z=sig)
    row = df.iloc[0]
    print(f"   {sd:5d}   {1000/sd:6.1f}     {row.no_resolvable_fraction:.2f}       {row.no_abs_offset_median_um:.3f}")
