# Focus on Focus: Global and Local Attention based YOLOv13

PyTorch implementation of FoF (Focus on Focus), an attention module for YOLOv13.

FoF first estimates where objects are (global attention stage) and then extracts local patterns in those regions with input-conditioned depthwise kernels (local attention stage, DDCA). The output of the local stage is added to the input through a learnable gate. FoF is placed after the four DSC3k2 blocks of the YOLOv13 neck.

The code is based on [YOLOv13](https://github.com/iMoonLab/yolov13) and [Ultralytics](https://github.com/ultralytics/ultralytics).

## Environment

Tested with Python 3.10, PyTorch 2.4, CUDA 12 and 4 × NVIDIA RTX A6000.

## Installation

```bash
git clone https://github.com/<your-id>/<repo-name>.git
cd <repo-name>

conda create -n fof python=3.10 -y
conda activate fof

# FlashAttention (same as YOLOv13)
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install -r requirements.txt
pip install -e .
```

The first line of `requirements.txt` is the FlashAttention wheel downloaded above. If your CUDA / PyTorch / Python versions are different, download the matching wheel from the [FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases) and change that line. Without FlashAttention, YOLOv13 uses PyTorch's scaled dot-product attention instead.

## Datasets

Dataset files are in `ultralytics/cfg/datasets/`. PASCAL VOC, VisDrone2019 and SKU-110K are downloaded automatically the first time they are used. For MS COCO, see `coco.yaml`.

| Dataset | File | Image size |
|---|---|---|
| MS COCO | `coco.yaml` | 640 |
| PASCAL VOC | `VOC.yaml` | 640 |
| VisDrone2019-DET | `VisDrone.yaml` | 1280 |
| SKU-110K | `SKU-110K.yaml` | 1280 |

Set the `path` entry of each file to the location of the dataset on your machine.

## Models

Model files are in `ultralytics/cfg/models/v13/`. The scale (n, s, l, x) is given in the file name.

| File | Model |
|---|---|
| `yolov13n.yaml` ~ `yolov13x.yaml` | YOLOv13 + FoF |
| `yolov13n_basic.yaml` ~ `yolov13x_basic.yaml` | YOLOv13 (baseline) |

The FoF module is the `FoF` class in `ultralytics/nn/modules/block.py`.

## Training

Training is run with `yolov13.py`.

1. Set the model and the dataset at the top of the settings part.

   ```python
   model_cfg = "yolov13s.yaml"   # FoF model,  baseline: "yolov13s_basic.yaml"
   data_yaml = "coco.yaml"
   ```

2. Below them, one `train_args` block is written for each dataset group (MS COCO and VOC / VisDrone and SKU-110K) and each scale. Leave the block you need uncommented and keep the others inside `'''`.

3. Run

   ```bash
   python yolov13.py
   ```

Hyperparameters used in the paper (600 epochs, mosaic 1.0, 4 GPUs):

| | n | s | l | x |
|---|---|---|---|---|
| batch, MS COCO / VOC (640) | 256 | 256 | 128 | 64 |
| batch, VisDrone / SKU-110K (1280) | 64 | 32 | 16 | 8 |
| scale | 0.5 | 0.9 | 0.9 | 0.9 |
| mixup, MS COCO / VOC | 0.0 | 0.05 | 0.15 | 0.2 |
| copy_paste, MS COCO / VOC | 0.1 | 0.15 | 0.5 | 0.6 |

Mixup and copy-paste are set to 0 for VisDrone and SKU-110K.

Results are saved to `runs/detect/train*/`. Besides the Ultralytics outputs, `yolov13.py` saves `meta.json` (training time, parameters, GFLOPs), `model_info.txt`, `val_metrics.json`, `epoch_times.csv` and `experiment_summary.csv`.

To resume an interrupted run:

```bash
yolo train resume model=runs/detect/train/weights/last.pt
```

## Ablation and comparison

`block.py` also contains the modules used in the ablation study and the comparison with other attention modules. They all use the class name `FoF`, so only one of them is active at a time and the others are inside `'''`.

| Mark in `block.py` | Module |
|---|---|
| `#FoF` | FoF (proposed, active by default) |
| `#global only` | global attention stage only |
| `#local only` | local attention stage only |
| `#SE block` | SE |
| `#CBAM` | CBAM |
| `#ECA` | ECA |
| `#CA` | Coordinate Attention |

To train with another module, put the active `#FoF` class inside `'''`, remove the `'''` around the module you want, and train with `yolov13s.yaml` as above.

## Evaluation

```bash
yolo val model=runs/detect/train/weights/best.pt data=coco.yaml imgsz=640
```

mAP50, mAP75 and mAP50:95 are printed at the end. In Python they are `metrics.box.map50`, `metrics.box.map75` and `metrics.box.map`.

## Citation

```bibtex
@article{fof2027,
  title   = {Focus on Focus: Global and Local Attention based YOLOv13},
  author  = {Kim, Jin-Seong and Park, Sung-Wook and Jung, Se-Hoon and Sim, Chun-Bo},
  journal = {},
  year    = {2027}
}
```

## Acknowledgements

This code is built on [YOLOv13](https://github.com/iMoonLab/yolov13) and [Ultralytics](https://github.com/ultralytics/ultralytics).

## License

AGPL-3.0, following YOLOv13 and Ultralytics. See [LICENSE](LICENSE).
