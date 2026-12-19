# Retinal Blood-Vessel Segmentation using Attention U-Net

Retinal blood vessels in colour fundus photographs are segmented with two Attention U-Net models written from scratch in TensorFlow/Keras (no pretrained weights):

| Notebook | Model | Dataset | Input |
|---|---|---|---|
| [`Attention_UNet_FIVES_Residual.ipynb`](notebooks/Attention_UNet_FIVES_Residual.ipynb) | Residual Attention U-Net (main model, 8.56 M parameters) | FIVES | 512 x 512 patches from 1024 x 1024 images |
| [`Attention_UNet_DRIVE_Baseline.ipynb`](notebooks/Attention_UNet_DRIVE_Baseline.ipynb) | Plain Attention U-Net (baseline, 2.03 M parameters) | DRIVE | 256 x 256 resized images |

## Results (test set)

| Model | Dataset | Accuracy | Precision | Sensitivity | Specificity | F1 / Dice | IoU |
|---|---|---|---|---|---|---|---|
| Residual Attention U-Net | FIVES (200 test images) | 0.9823 | 0.9154 | 0.8950 | 0.9914 | 0.9051 | 0.8266 |
| Attention U-Net baseline | DRIVE (20 test images) | 0.9429 | 0.6542 | 0.7366 | 0.9627 | 0.6929 | 0.5302 |

The FIVES metrics are computed only inside the circular field of view (FOV), using a threshold of 0.3 picked on the validation set. The DRIVE baseline uses a fixed threshold of 0.5 and counts every pixel of the resized image. The two rows use different datasets, resolutions and evaluation rules, so they are not a like-for-like comparison.

Raw numbers: [`results/fives_test_metrics.txt`](results/fives_test_metrics.txt), [`results/drive_test_metrics.json`](results/drive_test_metrics.json).

![FIVES test predictions](results/figures/fives/06_test_predictions.png)

More figures (preprocessing, augmentation, confusion matrices, training curves) are in [`results/figures/`](results/figures/).

## Method in brief

**Residual Attention U-Net on FIVES**
- 800 fundus images (200 normal, 200 each for three eye diseases). Official split of 600 train / 200 test; the 600 are split 80/20 into 480 train / 120 validation, stratified by disease group (last letter of the file name), seed 42.
- Images are area-resized to 1024 x 1024. A circular FOV mask is built (inside the circle and red channel above 0.06). Uneven lighting is reduced by subtracting a 32 x 32 blurred background, with the black border ignored, then `image + 1.5 * (image - background)` is clipped to [0, 1].
- Training uses random 640 x 640 crops, flips, rotation (0.08), zoom (0.15), then crop/pad to 512 x 512, plus brightness and contrast changes on the image only. Validation uses the four 512 x 512 quarters of each image.
- Encoder filters 32, 64, 128, 256, bottleneck 512 with spatial dropout 0.2. Each block is a residual block (two 3x3 convs with batch norm and a 1x1 shortcut). Skip connections pass through additive attention gates. Decoder uses nearest-neighbour upsampling.
- Loss is BCE + Dice, both restricted to the FOV. Adam, learning rate 1e-3, batch size 2, up to 50 epochs, `ReduceLROnPlateau` (factor 0.5, patience 4) and `EarlyStopping` (patience 10) on validation Dice, best-model checkpointing, resume with `BackupAndRestore`.
- Prediction: overlapping 512 x 512 patches (stride 256) averaged over four flips, stitched back to 1024 x 1024.

**Attention U-Net baseline on DRIVE**
- Images and masks are matched by file name; unmatched files are ignored (80 valid pairs from 82 images). 64 train / 16 validation / 20 test.
- Bilinear resize to 256 x 256, synchronised flips and 90-degree rotations on image and mask.
- Encoder filters 16, 32, 64, 128, bottleneck 256, additive attention gates. BCE + Dice loss, Adam with learning rate 1e-4, batch size 4, 50 epochs.

