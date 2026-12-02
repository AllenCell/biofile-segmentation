"""Nearest-significant-edge rule: insensitive to the search window, not captured by neighbours."""
import importlib.util, json, sys, numpy as np, tifffile
from scipy import ndimage
sys.path.insert(0, ".")
import boundary_alignment_metric as new
spec = importlib.util.spec_from_file_location("old", "boundary_alignment_metric_v2_strongest_peak.py.bak",
                                              loader=importlib.machinery.SourceFileLoader("old", "boundary_alignment_metric_v2_strongest_peak.py.bak"))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)

# 1. synthetic: a brighter neighbour sphere 1.2 um beyond the edge
sp = (0.5, 0.1625, 0.1625); shape = (40, 140, 160); zz, yy, xx = np.indices(shape).astype(float)
def sphere(c, R): return np.sqrt(((zz-c[0])*sp[0])**2+((yy-c[1])*sp[1])**2+((xx-c[2])*sp[2])**2) < R
a = sphere((20, 70, 55), 4.0); b = sphere((20, 70, 55 + (8.0 + 1.2) / sp[2]), 4.0)
img = ndimage.gaussian_filter(a * 1000.0 + b * 3000.0, sigma=(0.6/sp[0], 0.25/sp[1], 0.25/sp[2])) + 100
g = new.compute_3d_gradient_magnitude(img, sp, "sobel"); m = a.astype(np.int32)
for w in (1.0, 1.5, 2.0):
    o = old.compute_normal_offset_metrics(g, m, sp, noise_sigma_z=np.ones(shape[0]), search_um=w).iloc[0]
    n = new.compute_normal_offset_metrics(g, m, sp, noise_sigma_z=np.ones(shape[0]), search_um=w).iloc[0]
    print(f"synthetic neighbour, window ±{w}: strongest-peak p90 |off| {o.no_abs_offset_p90_um:.2f} | nearest-edge p90 {n.no_abs_offset_p90_um:.2f} (median {n.no_abs_offset_median_um:.2f})")

# 2. real data: window invariance
new.set_gpu_mode(True)
man = {e["stack"]: e for e in json.load(open("manifest.json"))}
for st, method, key in (("F2-L-S05", "sobel", "cpsam_restored"), ("F3-H-S07", "meijering", "cpsam_restored")):
    e = man[st]; spc = (0.5, 0.1625, 0.1625) if "-L-" in st else (0.5, 0.161888, 0.161888)
    grad = new.to_cpu(new.compute_3d_gradient_magnitude(tifffile.imread(e["restored"]), spc, method, use_gpu=True, dtype=np.float32)); new.free_gpu_memory()
    sig = new.estimate_gradient_noise_per_z(grad, tifffile.imread(e["reference"]), spc)
    mask = tifffile.imread(e["predictions"][key]).astype(np.int32)
    objs = dict(list(sorted(new.object_slices(mask).items()))[:120])
    for w in (1.0, 1.5, 2.0):
        r = []
        for mod in (old, new):
            t = mod.compute_normal_offset_metrics(grad, mask, spc, noise_sigma_z=sig, search_um=w, objects=objs)
            r.append(f"lat {t.no_abs_offset_lateral_median_um.median():.3f} ax {t.no_abs_offset_axial_median_um.median():.3f} res {t.no_resolvable_fraction.median():.2f}")
        print(f"{st} {key} ±{w} um | strongest: {r[0]} | nearest: {r[1]}")
