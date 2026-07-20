# Training Recipe: p2_raw_l1gb_dice_mask

- Generated: set-at-run-time
- Base model: p2_raw_l1gb_dice_mask

## Configuration

| Parameter | Value |
| --- | --- |
| data source | project_dirs=/ABS/PATH/TO/single_plate_project |
| compartment | nuclei |
| fl_source | raw |
| init | epoch_590.ckpt |
| model_name | p2_raw_l1gb_dice_mask |
| roi_size (patch, from ckpt) | default |
| n_epochs | 20 |
| learning_rate | 0.0001 |
| weight_decay | 0.0001 |
| batch_size | 8 |
| patch_sampling | tile |
| tile_overlap (training) | 0.5 |
| overlap (sliding-window inference) | 0.25 |
| loss | l1grad_boundary (grad_weight=0.5, grad_z_weight=0.5) + tversky(dice_weight=0.3, alpha=0.5, beta=0.5, gate=mask) |
| deep_supervision | False (heads=2) |
| lr_schedule | cosine |
| test_split | 0.1 |
| seed | 0 |
| gpu | True (device 0) |

## Reproduce this run

```bash
bfs train_labelfree --project-dirs /ABS/PATH/TO/single_plate_project --init /ABS/PATH/TO/models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt --compartment nuclei --fl-source raw --input-suffix _input.tif --target-suffix _target.tif --output-dir /ABS/PATH/TO/lf_loss_experiment --model-name p2_raw_l1gb_dice_mask --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0.5 --gpu-resident-stacks True --prefetch True --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True --aug-noise-std 0.0 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 --exponential-gamma 0.995 --grad-accum-steps 1 --n-epochs 20 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 --dice-weight 0.3 --tversky-alpha 0.5 --tversky-beta 0.5 --dice-foreground-pctl 70.0 --tversky-gate mask --test-split 0.1 --recursive True --gpu True --gpu-device 0 --seed 0 --seg-eval True --gold-fl-source preprocessed --require-gold-masks True --seg-eval-out-max-percentile 99.5 --early-stop-patience 5
```

## Run outside Claude

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate bfs2
bfs train_labelfree --project-dirs /ABS/PATH/TO/single_plate_project --init /ABS/PATH/TO/models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt --compartment nuclei --fl-source raw --input-suffix _input.tif --target-suffix _target.tif --output-dir /ABS/PATH/TO/lf_loss_experiment --model-name p2_raw_l1gb_dice_mask --overlap 0.25 --sw-batch-size 4 --patch-sampling tile --tile-overlap 0.5 --gpu-resident-stacks True --prefetch True --augment True --aug-gamma 0.9,1.5 --aug-flip True --aug-rot90 True --aug-noise-std 0.0 --lr-schedule cosine --warmup-frac 0.04 --lr-peak 0.0002 --min-lr-ratio 0.005 --exponential-gamma 0.995 --grad-accum-steps 1 --n-epochs 20 --learning-rate 0.0001 --weight-decay 0.0001 --batch-size 8 --loss l1grad_boundary --grad-weight 0.5 --grad-z-weight 0.5 --boundary-weight-alpha 3.0 --boundary-weight-sigma 2.0 --dice-weight 0.3 --tversky-alpha 0.5 --tversky-beta 0.5 --dice-foreground-pctl 70.0 --tversky-gate mask --test-split 0.1 --recursive True --gpu True --gpu-device 0 --seed 0 --seg-eval True --gold-fl-source preprocessed --require-gold-masks True --seg-eval-out-max-percentile 99.5 --early-stop-patience 5
```
