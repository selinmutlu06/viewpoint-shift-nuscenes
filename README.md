# Viewpoint shift in frozen vision features

How much does a frozen pretrained vision backbone lose when the camera moves, and what changes inside its features when it does?

When a perception model trained on one vehicle is deployed on another, the cameras sit at a different height and pitch, so the model sees the world from a new viewpoint. NVIDIA's DRIVE team has written about this for AV perception ([Using Synthetic Data to Address Novel Viewpoints for Autonomous Vehicle Perception](https://developer.nvidia.com/blog/using-synthetic-data-to-address-novel-viewpoints-for-autonomous-vehicle-perception/)). This repo runs a small version of the same question on nuScenes mini, using a frozen DINOv2 backbone and a light head, and then looks at the features with a sparse autoencoder.

## Status

Implemented: nuScenes mini loading, patch-level vehicle labels, cached frozen DINOv2 features, a linear head, baseline evaluation on the original view, simulated camera rotations (pitch and yaw) with labels recomputed under the same rotation, a viewpoint-augmentation fix, and a patch-grid visualization.

Next: train a sparse autoencoder on the backbone features to see which features move under the shift, and try a stronger fix than augmentation (distillation from the original view).

## Baseline result

Frozen `dinov2-small`, linear head, `CAM_FRONT` only, original viewpoint, 30 epochs. Patch-level vehicle detection.

| Split | Patches | Vehicle patches | AP | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Train (8 scenes) | 202,787 | 16,797 | 0.910 | 0.835 | 0.717 | 0.864 | 0.808 |
| Val (2 scenes) | 50,446 | 5,849 | 0.920 | 0.865 | 0.763 | 0.885 | 0.847 |

This is the number the viewpoint experiments will be measured against. Validation scores slightly higher than train. The split is by scene, so this is not leakage, and with two scenes and about 80 images the gap is best read as noise.

## Viewpoint shift result

The shift is a pure camera rotation, so it is an exact homography that does not depend on scene depth. The image is warped with `K R K^-1` and the 3D box corners are rotated by the same `R` and re-projected, so images and labels always agree (a test checks the two against each other). The head, its normalisation and its decision threshold are the baseline ones, fitted on the original view only. Positive pitch tilts the camera up and positive yaw turns it right.

Validation, `CAM_FRONT`, same 81 images in every row. "Augmented" is a second head trained on the original training features plus two randomly rotated copies of the training set (pitch up to 8 degrees, yaw up to 12), with its threshold picked on that augmented training data.

| Shift | Baseline AP | Baseline F1 | Augmented AP | Augmented F1 |
|---|---|---|---|---|
| none | 0.920 | 0.865 | 0.917 | 0.842 |
| pitch -8 | 0.897 | 0.848 | 0.905 | 0.840 |
| pitch -4 | 0.905 | 0.848 | 0.906 | 0.833 |
| pitch +4 | 0.918 | 0.865 | 0.917 | 0.847 |
| pitch +8 | 0.920 | 0.872 | 0.922 | 0.852 |
| yaw -12 | 0.792 | 0.756 | 0.819 | 0.745 |
| yaw -6 | 0.858 | 0.810 | 0.869 | 0.795 |
| yaw +6 | 0.851 | 0.811 | 0.875 | 0.799 |
| yaw +12 | 0.806 | 0.758 | 0.841 | 0.749 |

What this shows, and what it does not.

- Yaw hurts much more than pitch. At 12 degrees of yaw the baseline loses about 0.11 to 0.13 AP and 0.11 F1. Pitch within 8 degrees costs at most 0.023 AP, and tilting up did not hurt at all.
- Augmentation recovers part of the AP loss at large yaw (about 0.03 AP at yaw 12, and 0.027 at yaw -12) but not the F1 loss, and it costs about 0.02 F1 on the unshifted view. So it is a partial fix that moves the trade-off, not a clean win.
- Rotating the image leaves empty borders that are filled with a flat grey. Part of the drop at large angles may come from those borders and from vehicles moving partly out of frame, and not only from the features changing. Separating these effects is something this pilot does not do.
- 81 validation images from 2 scenes, one seed. Differences of a few hundredths, including the pitch rows and the gaps between baseline and augmented, are within what resampling could change.

![Patch predictions for the original view, a shifted view, and a shifted view with the augmented head](images/patches.png)

The figure shows three validation images (rows) at pitch +8, which is the mildest shift in the table. Each square is one 14 pixel patch. Green is a vehicle patch the head found, red one it missed, orange a false alarm, and grey is ignored. The figure contains no nuScenes imagery, only the patch labels. To render a stronger shift such as yaw 12, run `run_shift.py` with `--viz 0 12` and then `run_visualize.py`.

## Setup

```
pip install torch transformers scikit-learn pillow numpy pytest
pip install --no-deps nuscenes-devkit
pip install pyquaternion cachetools descartes fire shapely tqdm parameterized
```

The devkit is installed without its dependencies because it pins `numpy<2`, which forces a slow source build on recent Python versions. Nothing in this project needs the pinned packages.

Get nuScenes mini (`v1.0-mini`, about 4.2 GB). It is available from [nuscenes.org](https://www.nuscenes.org/nuscenes#download) with a free account, and also from the public S3 bucket listed in the [Registry of Open Data on AWS](https://registry.opendata.aws/motional-nuscenes/) at `https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/v1.0-mini.tgz`. Unpack it so that `maps/`, `samples/`, `sweeps/` and `v1.0-mini/` sit under one folder. That folder is the `--dataroot`. The data is released for non-commercial use under the terms at nuscenes.org.

## Run

```
python run_extract.py --dataroot /path/to/nuscenes
python run_train.py
pytest
```

`run_extract.py` computes DINOv2 patch features once and caches them in `features/`, so the backbone never runs again while you iterate on the head. `run_train.py` fits the head, picks a decision threshold on the training split, and writes `outputs/head.pt` and `outputs/metrics.json`. Extraction is the slow step and benefits from a GPU. Training the head on cached features is quick on a CPU.

```
python run_shift.py --dataroot /path/to/nuscenes --augment
python run_visualize.py --grids outputs/grids.json --out images/patches.png
```

`run_shift.py` extracts features for each rotated validation view, evaluates the baseline head (and an augmented head with `--augment`), and writes `outputs/shift.json` and `outputs/grids.json`. It takes roughly 20 minutes on a CPU. `run_visualize.py` turns the grids into the patch figure.

`colab_quickstart.ipynb` runs the extraction and baseline steps on a Colab GPU.

## How it works

**Backbone.** `facebook/dinov2-small` from Hugging Face, frozen. Images are resized to 476 x 266, which gives a 34 x 19 grid of 14 pixel patches, one 384 dimensional feature per patch.

**Labels.** Each vehicle annotation is projected into the camera and turned into the 2D box around its projected 3D corners. A patch counts as vehicle if at least half of it is covered by a box and as background if at most 5% is covered. Patches in between are ignored in training and evaluation. Bicycles and motorcycles are excluded.

**Head.** Standardised features into a linear layer, trained with a class-weighted binary cross entropy. The normalisation statistics and the threshold come from the training split and stay fixed for every later evaluation, including under viewpoint shift.

**Metrics.** Patch-level average precision, F1, IoU, precision and recall.

## Known limits

- nuScenes mini has 10 scenes, 8 for training and 2 for validation. Validation numbers come from about 80 images and will be noisy, so treat results as a pilot.
- Labels are the extent of projected 3D boxes. They are looser than a tight 2D box around the visible vehicle.
- Vehicles with any box corner closer than 0.1 m to the camera plane are skipped, which removes some vehicles passing very close to the car. The count is printed when the index is built.
- Annotations with visibility under 40% are dropped, so mostly hidden vehicles are neither positives nor negatives.
- Patch classification is a stand-in for detection. It is enough to measure how features degrade, and a detection head would be a natural extension.
