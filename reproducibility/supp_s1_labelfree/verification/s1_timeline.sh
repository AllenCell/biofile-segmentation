#!/usr/bin/env bash
# Write times of every F:/Tom20_str file S1 reads, to place each in the run window that wrote it.
# Run windows (from the receipts): preprocess run 1 2026-09-22 15:15:50-15:31:29; preprocess run 3
# 15:59:09-16:05:00; MegaSeg 16:43:50-16:44:05 (UTC-7); label-free segmentation 2026-09-24 13:26:53-13:27:24.
set -euo pipefail
P=/mnt/f/Tom20_str; S=3500008832_20260623_F7_10_S0
D=$P/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/$S
stat -c '%y  %s  %n' \
  "$P/preprocessed/Raw_Crop/$S/${S}_C0_T0001.tif" \
  "$D/${S}_C1_T0001.tif" \
  "$D/nellie_output/nellie_necessities/${S}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0.ome.tif" \
  "$D/nellie_output/nellie_necessities/${S}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif" \
  "$P/preprocessed/LabelFree_Crop/$S/${S}_C2_T0001.tif" \
  "$P/preprocessed/LabelFree_Crop/$S/${S}_C3_T0001.tif" \
  "$P/segmented/structure_megaseg_denoised/$S/${S}_C1_T0001_megaseg_masks.tif" \
  "$P/segmented/LabelFree_Crop_3d_flows/$S/${S}_C2_T0001_cp_masks.tif" \
  "$P/segmented/LabelFree_Crop_3d_flows/$S/${S}_C3_T0001_cp_masks.tif" \
  "$P/configs/detected_crops.csv"
