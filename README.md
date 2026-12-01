# Viewpoint shift in frozen vision features

How much does a frozen pretrained vision backbone lose when the camera moves, and what changes inside its features when it does?

When a perception model trained on one vehicle is deployed on another, the cameras sit at a different height and pitch, so the model sees the world from a new viewpoint. NVIDIA's DRIVE team has written about this for AV perception ([Using Synthetic Data to Address Novel Viewpoints for Autonomous Vehicle Perception](https://developer.nvidia.com/blog/using-synthetic-data-to-address-novel-viewpoints-for-autonomous-vehicle-perception/)). This repo runs a small version of the same question on nuScenes mini, using a frozen DINOv2 backbone and a light head, and then looks at the features with a sparse autoencoder.

## Status

Implemented: nuScenes mini loading, patch-level vehicle labels, cached frozen DINOv2 features, a linear head, and baseline evaluation on the original view.

Next: simulate viewpoint changes and measure the drop, try one fix (viewpoint augmentation or distillation), and train a sparse autoencoder on the backbone features to see which features move under the shift.

## Baseline result

Frozen `dinov2-small`, linear head, `CAM_FRONT` only, original viewpoint, 30 epochs. Patch-level vehicle detection.

| Split | Patches | Vehicle patches | AP | F1 | IoU | Precision | Recall |
|---|---|---|---|---|---|---|---|
| Train (8 scenes) | 202,787 | 16,797 | 0.910 | 0.835 | 0.717 | 0.864 | 0.808 |
| Val (2 scenes) | 50,446 | 5,849 | 0.920 | 0.865 | 0.763 | 0.885 | 0.847 |

This is the number the viewpoint experiments will be measured against. Validation scores slightly higher than train. The split is by scene, so this is not leakage, and with two scenes and about 80 images the gap is best read as noise.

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

`colab_quickstart.ipynb` runs the same steps on a Colab GPU.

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
