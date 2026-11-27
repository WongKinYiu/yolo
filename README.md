# MIT-YOLO

Training, evaluation, testing and deployment of YOLO models for several vision tasks: detection, instance
segmentation, pose, oriented boxes, semantic segmentation, classification and monocular depth, at five scales
(n / s / m / l / x).

## Performance

Deploy weights (o2o head, NMS-free), evaluated with `tools/val.py`.

#### MS COCO detection

| Model | Test Size | AP<sup>val</sup> ↑ | AP<sub>50</sub><sup>val</sup> ↑ | AP<sub>75</sub><sup>val</sup> ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_coco.pth) | 640 | 40.58 | 56.13 | 43.86 | 40.16 (+0.42) | 2.4M | 5.5G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_coco.pth) | 640 | 48.38 | 65.12 | 52.69 | 47.82 (+0.56) | 9.5M | 20.9G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_coco.pth) | 640 | 53.07 | 70.21 | 58.09 | 52.51 (+0.56) | 20.4M | 68.4G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_coco.pth) | 640 | 54.94 | 71.77 | 60.25 | 54.33 (+0.61) | 24.8M | 86.8G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_coco.pth) | 640 | 57.43 | 74.46 | 62.77 | 56.86 (+0.57) | 55.8M | 194.4G |

#### MS COCO instance segmentation

Official column: mask AP.

| Model | Test Size | AP<sup>box</sup> ↑ | AP<sup>mask</sup> ↑ | AP<sub>50</sub><sup>mask</sup> ↑ | AP<sub>75</sub><sup>mask</sup> ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_coco_seg.pth) | 640 | 39.84 | 33.84 | 52.97 | 35.88 | 33.88 (−0.04) | 2.7M | 9.3G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_coco_seg.pth) | 640 | 47.77 | 40.16 | 61.69 | 43.18 | 39.90 (+0.26) | 10.4M | 34.5G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_coco_seg.pth) | 640 | 52.73 | 44.03 | 66.92 | 47.48 | 43.91 (+0.12) | 23.6M | 121.7G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_coco_seg.pth) | 640 | 54.74 | 45.51 | 68.89 | 48.92 | 45.30 (+0.21) | 28.0M | 140.1G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_coco_seg.pth) | 640 | 56.82 | 46.98 | 71.00 | 50.56 | 46.83 (+0.15) | 62.9M | 314.0G |

#### MS COCO pose

Official column: pose (keypoint) AP.

| Model | Test Size | AP<sup>box</sup> ↑ | AP<sup>pose</sup> ↑ | AP<sub>50</sub><sup>pose</sup> ↑ | AP<sub>75</sub><sup>pose</sup> ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_coco_pose.pth) | 640 | 51.59 | 56.96 | 82.83 | 62.04 | 57.13 (−0.17) | 2.9M | 7.6G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_coco_pose.pth) | 640 | 55.56 | 63.00 | 86.21 | 68.99 | 63.00 (+0.00) | 10.4M | 24.1G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_coco_pose.pth) | 640 | 57.85 | 68.79 | 89.39 | 75.73 | 68.75 (+0.04) | 21.6M | 73.3G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_coco_pose.pth) | 640 | 58.72 | 69.99 | 90.53 | 76.52 | 70.35 (−0.36) | 26.0M | 91.7G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_coco_pose.pth) | 640 | 59.56 | 70.70 | 90.94 | 77.70 | 71.64 (−0.94) | 57.6M | 202.3G |

#### DOTA-v1.0 oriented boxes (val, 1024 tiles)

| Model | Test Size | mAP<sub>50-95</sub> ↑ | mAP<sub>50</sub> ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_dota_obb.pth) | 1024 | 60.29 | 76.38 | 62.28 (−1.99) | 2.5M | 14.8G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_dota_obb.pth) | 1024 | 64.07 | 80.22 | 63.98 (+0.09) | 9.8M | 56.7G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_dota_obb.pth) | 1024 | 65.71 | 81.48 | 65.37 (+0.34) | 21.2M | 184.9G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_dota_obb.pth) | 1024 | 66.23 | 81.74 | 65.63 (+0.60) | 25.6M | 232.4G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_dota_obb.pth) | 1024 | 66.51 | 82.07 | 66.20 (+0.31) | 57.6M | 520.1G |

#### ADE20K semantic segmentation

| Model | Test Size | mIoU ↑ | pixel acc. ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_ade20k.pth) | 640 | 39.93 | 78.14 | 38.79 (+1.14) | 1.6M | 4.5G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_ade20k.pth) | 640 | 45.51 | 80.27 | 45.60 (−0.09) | 6.2M | 17.5G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_ade20k.pth) | 640 | 48.35 | 81.33 | 47.41 (+0.94) | 13.2M | 59.6G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_ade20k.pth) | 640 | 49.93 | 82.15 | 49.67 (+0.26) | 16.7M | 75.2G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_ade20k.pth) | 640 | 51.44 | 82.64 | 51.45 (−0.01) | 37.5M | 168.4G |

#### ImageNet-1k classification

| Model | Test Size | top-1 ↑ | top-5 ↑ | Official ↑ (Δ) | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_imagenet_cls.pth) | 224 | 72.04 | 90.55 | 71.40 (+0.64) | 2.8M | 0.4G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_imagenet_cls.pth) | 224 | 76.69 | 93.37 | 75.99 (+0.70) | 6.7M | 1.5G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_imagenet_cls.pth) | 224 | 78.62 | 94.37 | 78.07 (+0.55) | 11.6M | 4.8G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_imagenet_cls.pth) | 224 | 79.60 | 94.76 | 79.04 (+0.56) | 14.1M | 6.0G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_imagenet_cls.pth) | 224 | 80.38 | 95.12 | 79.90 (+0.48) | 29.6M | 13.5G |

#### NYU Depth v2 monocular depth

No official comparison: the official depth weights were trained on different data.

| Model | Test Size | δ<sub>1</sub> ↑ | AbsRel ↓ | RMSE ↓ | Param. | FLOPs |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| [**YOLO26-N**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26n_nyu_depth.pth) | 640 | 0.8626 | 0.1184 | 0.4413 | 5.2M | 32.5G |
| [**YOLO26-S**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_nyu_depth.pth) | 640 | 0.8961 | 0.1023 | 0.3917 | 12.0M | 47.1G |
| [**YOLO26-M**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26m_nyu_depth.pth) | 640 | 0.9039 | 0.0974 | 0.3722 | 22.1M | 90.5G |
| [**YOLO26-L**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26l_nyu_depth.pth) | 640 | 0.9095 | 0.0938 | 0.3674 | 26.5M | 108.8G |
| [**YOLO26-X**](https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26x_nyu_depth.pth) | 640 | 0.9185 | 0.0886 | 0.3522 | 55.8M | 209.2G |

## Installation

``` shell
git clone https://github.com/WongKinYiu/yolo.git && cd yolo
pip install -r requirements.txt      # PyTorch >= 2.4 with CUDA
pip install onnx onnxruntime         # optional, for ONNX export
```

Datasets are expected next to the repository (`DATASETS.ROOT` in the configs, relative to the repository root):

``` text
../datasets/coco                     COCO 2017 images + YOLO-format labels (detection / instance segmentation)
../datasets/coco-pose                COCO 2017 person keypoints
../datasets/DOTAv1-split             DOTA-v1.0 cut into 1024 x 1024 tiles (see below)
../datasets/ADEChallengeData2016     ADE20K
../datasets/imagenet                 ImageNet-1k (train / val class folders)
../datasets/nyu-depth-png            NYU Depth v2
```

DOTA-v1.0 is used as 1024 × 1024 tiles with a 200-pixel overlap (single scale), the protocol of the official YOLO26
OBB models. Any DOTA splitting tool with these settings works, e.g. the DOTA devkit or ultralytics'
`split_trainval(src, dst, crop_size=1024, gap=200, rates=(1.0,))`. Then list the tiles:

``` shell
cd ../datasets/DOTAv1-split
for s in train val; do ls images/$s | sed "s#^#./images/$s/#" > $s.txt; done
```

## Evaluation

Download the weights from the table above ([release v1.0.0](https://github.com/WongKinYiu/yolo/releases/tag/v1.0.0))
into `weights/`, e.g.

``` shell
wget -P weights https://github.com/WongKinYiu/yolo/releases/download/v1.0.0/yolo26s_coco.pth
```

then

``` shell
# detection, COCO val2017
python tools/val.py --config-file configs/yolo26s_coco.yaml MODEL.WEIGHT weights/yolo26s_coco.pth

# any task / scale: configs/yolo26{n,s,m,l,x}_{coco,coco_seg,coco_pose,dota_obb,ade20k,imagenet_cls,nyu_depth}.yaml
python tools/val.py --config-file configs/yolo26m_coco_seg.yaml MODEL.WEIGHT weights/yolo26m_coco_seg.pth
```

## Inference

``` shell
python tools/predict.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth \
    --input path/to/images --output runs/predict

# COCO test-dev submission file
python tools/predict.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth \
    --input ../datasets/coco/test-dev2017.txt --json --no-vis --score-thresh 0.001
```

## Training

Initialization weights (official Objects365 checkpoints, converted):

``` shell
bash tools/prepare_init_weights.sh
```

Single GPU training

``` shell
python tools/train.py --config-file configs/yolo26s_coco.yaml
```

Multiple GPU training

``` shell
torchrun --nproc_per_node 4 tools/train.py --config-file configs/yolo26x_coco.yaml
```

Config values can be overridden on the command line (`SOLVER.IMS_PER_BATCH 64 OUTPUT_DIR runs/my_run`), and
`--resume` continues from the last checkpoint. The base configs train without a teacher. The released weights use
the two-stage recipes in `configs/recipes/`: first the teacher(s) named in the recipe header, then the recipe:

``` shell
python tools/train.py --config-file configs/recipes/teachers/yolo26m_coco.yaml
python tools/train.py --config-file configs/recipes/yolo26m_coco.yaml
```

## Deployment

Strip a trained model to its inference layers (no o2m branch, no auxiliary heads or loss modules):

``` shell
python tools/deploy.py --config-file configs/yolo26s_coco.yaml \
    --weights runs/recipes/yolo26s_coco/model_best.pth --output weights/yolo26s_coco.pth
```

ONNX export (NMS-free, with an onnxruntime vs. PyTorch check):

``` shell
python tools/export.py --config-file configs/yolo26s_coco.yaml --weights weights/yolo26s_coco.pth
```

The ONNX model takes `images` (B, 3, H, W), RGB in [0, 1], and returns `dets` (B, 300, 6) =
[x1, y1, x2, y2, score, class] sorted by score (segmentation: + 32 mask coefficients and `proto`; pose: + 17 × 3
keypoints; OBB: [x, y, w, h, score, class, θ]); semantic: `logits`, classification: `probs`, depth: `depth`.

## Tests

``` shell
python tests/test_extensions.py
```

## Citation

```
@misc{yolo,
  title={https://github.com/WongKinYiu/yolo},
  year={2026}
}
```

## Acknowledgements

<details><summary> <b>Expand</b> </summary>

* [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (YOLO26 reference results, training recipes and pretrained weights)
* [https://github.com/facebookresearch/maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark) (code structure)
* [https://github.com/WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) (README layout)

</details>

## License

The code is released under the [MIT License](LICENSE). The released weights are fine-tuned from the official
Ultralytics YOLO26 checkpoints, so the weights follow the original license.
