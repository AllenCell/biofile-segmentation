# "Denoise from CSV with constant input scaling"
"""
Denoise TIFF images with constant input scaling (from CSV) and configurable
Cellpose normalization.

Overview
--------
This script denoises images using the Cellpose denoise model. Input images are
assumed to be black-reference subtracted already. To make intensities
comparable over time and positions, each image is first rescaled to a fixed
range using a per-image `Raw Max` read from `input_scale_values.csv` in the
output directory. Optionally, Cellpose's internal percentile-based
normalization can be applied, and its upper bound can be taken from the CSV's
`Percentile 99` column.

Input CSV schema (placed at: <output_path>/input_scale_values.csv)
-----------------------------------------------------------------
- "Image Name": filename stem (without extension) to match input files
- "Raw Max": upper bound used to rescale input to [0, 1]
- "Percentile 99" (optional): if used, sets Cellpose `lowhigh=[0, p99]`
- "Denoised Min", "Denoised Max": used to map denoised float output to uint16

Processing steps
----------------
1. Load the per-image attributes from the CSV.
2. Read the TIFF image and convert to float; no fixed camera offset is removed.
3. Rescale to [0, 1] using `Raw Max` (ensures constant input scaling).
4. Denoise with Cellpose:
   - If `--use_cellpose_norm` is True, Cellpose normalization is enabled.
   - If additionally `--use_p99_from_csv` is True and CSV has P99, pass
     `lowhigh=[0, P99]` to Cellpose; otherwise, use Cellpose defaults.
5. Convert denoised float output to uint16 using `Denoised Min/Max` from CSV.
6. Save the result and write `output_intensity_metrics.csv` with summary stats.

CLI options
-----------
- `--use_cellpose_norm` (bool, default True): enable Cellpose internal
  normalization.
- `--use_p99_from_csv` (bool, default True): if normalization is enabled and
  CSV has `Percentile 99`, use it for `lowhigh=[0, p99]`.
- `--norm3D` (bool, default True): pass-through to Cellpose for 3D normalization.
- `--max_workers` (int): thread pool size for processing multiple files.

Example usage
-------------
1) Constant scaling + Cellpose normalization using CSV p99:
   python denoise_ScaleValuesFromCSV_ConstantDenoiseMinMaxScalingOutput_final.py \
       --input_path "F:\\H2B\\Raw_BRsubtracted\\F6_1" \
       --output_path "F:\\H2B\\Denoised_Max150" \
       --use_cellpose_norm True --use_p99_from_csv True --norm3D True --max_workers 4

2) Constant scaling + Cellpose normalization with defaults (ignore CSV p99):
   python denoise_ScaleValuesFromCSV_ConstantDenoiseMinMaxScalingOutput_final.py \
       --input_path "F:\\H2B\\Raw_BRsubtracted\\F6_1" \
       --output_path "F:\\H2B\\Denoised_Max150_NoCSVp99" \
       --use_cellpose_norm True --use_p99_from_csv False --norm3D True

3) Strictly constant scaling (disable Cellpose normalization entirely):
   python denoise_ScaleValuesFromCSV_ConstantDenoiseMinMaxScalingOutput_final.py \
       --input_path "F:\\H2B\\Raw_BRsubtracted\\F6_1" \
       --output_path "F:\\H2B\\Denoised_Max150_NoCellposeNorm" \
       --use_cellpose_norm False --norm3D True

 python denoise_ScaleValuesFromCSV_ConstantDenoiseMinMaxScalingOutput_final.py --input_path="D:\\CAAX_488_H2B_640_BF_1HrTimelapse\\CAAX_BlackRefSubtracted_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --output_path="D:\\CAAX_488_H2B_640_BF_1HrTimelapse\\CAAX_BlackRefSubtracted_IntNormalized_Boostonly_cursor_v7.2_AutoTimeFit_v2_Max_200_P99_20000DenoiseMax_2_SeqentialRescale" --max_workers=2

 python Denoise_ScaleValuesFromCSV_ConstantDenoiseMinMaxScalingOutput_BlackReferenceSubtracted.py --input_path="F:\\H2B_488_model_2D_3D_Training\\Raw_BRsubtracted\3500007809_20250926_40x_timelapse_F6_1" --output_path="F:\\H2B_488_model_2D_3D_Training\\H2B_SequentialRescaleDenoised_Max_150_P99_20000_DenoiseMax_3.5" --use_cellpose_norm True --use_p99_from_csv True --norm3D True --max_workers=2

"""

import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path

import fire
import numpy as np
from cellpose.denoise import DenoiseModel
from tifffile import imread, imwrite
from tqdm import tqdm


def load_image(image_path):
    print(f"Loading image: {image_path}")
    return imread(image_path)


def save_image(image, output_path, denoised_min, denoised_max):
    image = np.squeeze(image)
    image_uint16 = ConvertFloatToUint16(image, denoised_min, denoised_max)
    print(f"Saving image to: {output_path}")
    imwrite(output_path, image_uint16, photometric="minisblack", compression="zlib", compressionargs={"level": 8})


def load_image_attributes(output_path):
    attributes_path = Path(output_path) / "input_scale_values.csv"
    print(f"Loading image attributes from: {attributes_path}")
    image_attributes = {}

    # Check if CSV file exists
    if not attributes_path.exists():
        print(f"Error: CSV file not found at {attributes_path}. Please check the file path.")
        return image_attributes

    with open(attributes_path, encoding="utf-8-sig") as infile:
        dict_reader = csv.DictReader(infile)
        for row in dict_reader:
            image_name = row["Image Name"].strip()
            raw_max = float(row["Raw Max"])
            # Percentile 99 is optional/ignored in this pipeline. Treat missing/blank as None.
            p99_str = row.get("Percentile 99", "").strip()
            try:
                p99 = float(p99_str) if p99_str != "" else None
            except Exception:
                p99 = None
            denoised_min = float(row["Denoised Min"])
            denoised_max = float(row["Denoised Max"])
            print(
                f"Loaded attributes for {image_name}: raw_max={raw_max}, p99={p99}, denoised_min={denoised_min}, denoised_max={denoised_max}"
            )
            image_attributes[image_name] = (raw_max, p99, denoised_min, denoised_max)
    return image_attributes


def ConvertFloatToUint16(denoised_image, denoised_min, denoised_max):
    """Convert denoised float image to uint16, adjusting scale based on denoised min and max values from csv."""
    if denoised_min < 0:
        offset = -denoised_min
    else:
        offset = 0

    # Adjust minimum and maximum values based on the offset
    adjusted_denoised_min = denoised_min + offset
    adjusted_denoised_max = denoised_max + offset

    # Calculate scale and apply to denoised_image (avoid division by zero)
    range_val = adjusted_denoised_max - adjusted_denoised_min
    if range_val <= 0:
        range_val = 1.0  # Fallback for constant images
    scale = 65535.0 / range_val
    denoised_image_scaled = (denoised_image + offset) * scale

    # Ensure values are within uint16 range
    denoised_image_scaled = np.clip(denoised_image_scaled, 0, 65535)
    return denoised_image_scaled.astype(np.uint16)


def rescale_input_image(image_float, raw_max, p99=None):
    # Use Raw Max as the constant upper bound; map to [0, 1] float for the model
    maximum_val = float(raw_max)
    if maximum_val <= 0:
        # Fallback: avoid divide-by-zero by using actual image max (or 1 if all zero)
        img_max = float(np.max(image_float))
        maximum_val = img_max if img_max > 0 else 1.0
    scale = 1.0 / maximum_val
    image_rescaled = image_float * scale
    image_rescaled = np.clip(image_rescaled, 0.0, 1.0)
    return image_rescaled.astype(np.float32), scale


def process_image(image_path, output_path, denoise_model, eval_params, image_attributes, scale_log):
    base_name = os.path.basename(image_path)
    image_name = os.path.splitext(base_name)[0]  # Strip extension
    print(f"Processing {image_name}")

    if image_name not in image_attributes:
        print(f"Warning: {image_name} does not have attributes specified in 'input_scale_values.csv'. Skipping.")
        return

    raw_max, p99, denoised_min, denoised_max = image_attributes[image_name]
    image = load_image(image_path)
    # Images are already black-reference subtracted; do not subtract a fixed camera offset again
    image_float = image.astype(np.float32)

    image_rescaled, scale = rescale_input_image(image_float, raw_max, p99)

    # Debug: print stats after Raw Max rescaling (input to denoiser)
    pre_min = float(image_rescaled.min())
    pre_median = float(np.median(image_rescaled))
    pre_mean = float(np.mean(image_rescaled))
    pre_max = float(image_rescaled.max())
    print(
        f"Pre-denoise (after Raw Max scaling) [{image_name}] "
        f"dtype={image_rescaled.dtype}, scale_factor={scale:.6g}, "
        f"min={pre_min:.6g}, median={pre_median:.6g}, mean={pre_mean:.6g}, max={pre_max:.6g}"
    )

    # Configure Cellpose normalization based on CLI options
    local_eval_params = {
        "normalize": eval_params.get("normalize", True),
        "norm3D": eval_params.get("norm3D", True),
    }
    if local_eval_params["normalize"] and eval_params.get("use_p99_from_csv", False) and p99 is not None:
        # Adjust CSV p99 (raw intensity units) to the [0,1] domain used by the model input
        if raw_max and raw_max > 0:
            p99_scaled = float(p99) / float(raw_max)
            # Clip to a sensible [epsilon, 1.0] range
            if not np.isfinite(p99_scaled):
                p99_scaled = 1.0
            p99_scaled = float(np.clip(p99_scaled, 1e-6, 1.0))
            local_eval_params["lowhigh"] = [0, p99_scaled]
            print(f"Using Cellpose lowhigh from CSV (scaled): [0, {p99_scaled:.6g}] for {image_name}")
        else:
            # Fallback if raw_max invalid
            local_eval_params["lowhigh"] = [0, 1.0]
            print(f"Warning: raw_max<=0 for {image_name}; using lowhigh=[0,1.0]")

    denoised_image = denoise_model.eval(
        x=image_rescaled, channels=[0, 0], tile=False, z_axis=0, normalize=local_eval_params
    )

    denoised_filename = Path(output_path) / f"{image_name}.tif"
    save_image(denoised_image, denoised_filename, denoised_min, denoised_max)

    # Calculate metrics directly from denoised_image to trend with seg accuracy
    min_intensity = denoised_image.min()
    median_intensity = np.median(denoised_image)
    mean_intensity = np.mean(denoised_image)
    max_intensity = denoised_image.max()
    max_intensity_count = np.sum(denoised_image == 65535)
    percentile_99 = np.percentile(denoised_image, 99)

    scale_log.append(
        {
            "Image Name": image_name,
            "Scale Factor": scale,
            "Raw Input Max": raw_max,
            "Percentile 99 Used": "ignored" if p99 is not None else "n/a",
            "Min Intensity": min_intensity,
            "Median Intensity": median_intensity,
            "Mean Intensity": mean_intensity,
            "Max Intensity": max_intensity,
            "Max Intensity Count": max_intensity_count,
            "Percentile 99": percentile_99,
        }
    )


def write_scale_log(output_path, scale_log):
    scale_log_path = Path(output_path) / "output_intensity_metrics.csv"
    print(f"Writing scale log to: {scale_log_path}")
    with open(scale_log_path, "w", newline="") as csvfile:
        fieldnames = [
            "Image Name",
            "Scale Factor",
            "Raw Input Max",
            "Percentile 99 Used",
            "Min Intensity",
            "Median Intensity",
            "Mean Intensity",
            "Max Intensity",
            "Max Intensity Count",
            "Percentile 99",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for entry in scale_log:
            writer.writerow(entry)


def denoise_directory(input_dir, output_path, model_params, eval_params, max_workers=4):
    Path(output_path).mkdir(parents=True, exist_ok=True)
    image_attributes = load_image_attributes(output_path)
    if not image_attributes:
        print("Error: No image attributes loaded. Exiting.")
        return

    model_params.pop("z_axis", None)
    denoise_model = DenoiseModel(**model_params)
    image_paths = glob(os.path.join(input_dir, "*.tif*"))
    scale_log = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_image, image_path, output_path, denoise_model, eval_params, image_attributes, scale_log
            )
            for image_path in image_paths
        ]
        for future in tqdm(as_completed(futures), total=len(image_paths)):
            _ = future.result()

    write_scale_log(output_path, scale_log)


def main(input_path, output_path, max_workers=4, use_cellpose_norm=True, use_p99_from_csv=True, norm3D=True, **kwargs):
    model_params = {
        "gpu": True,
        "model_type": "denoise_cyto",
        "nchan": 1,
        "chan2": False,
        "z_axis": 0,
    }

    eval_params = {
        "normalize": use_cellpose_norm,
        "norm3D": norm3D,
        "use_p99_from_csv": use_p99_from_csv,
    }

    denoise_directory(input_path, output_path, model_params, eval_params, max_workers)


if __name__ == "__main__":
    fire.Fire(main)
