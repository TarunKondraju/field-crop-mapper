# Field Crop Mapper

Mark crops on drone RGB orthomosaics, train a model from those marks, and estimate which crop is where and over how much area. It runs on your own computer, in the browser. Your images are not uploaded anywhere.

![Field Crop Mapper with a made-up demo field](docs/screenshot.jpg)

## What it does

- Opens every orthomosaic in a folder, dated and placed from the drone photos' metadata where available.
- Draw fields and plots (polygon, rectangle, or split a big block into rows and columns), edit them, and read or write shapefiles.
- One-click crop labels, plus any crop you type in.
- Copies your labels to other flights of the same field in the same season, for you to check.
- Trains a YOLO26 semantic segmentation model on your labels and tests it on seasons it never saw.
- Lets you pick the model: YOLO26, SegFormer, U-Net, DeepLabv3, DINOv2 or a random forest, each trained on your labels, or all of them together by majority vote.
- Reports crop and area for each field, with soil and plant masks from the RGB image (and DSM/DTM when present).

## Install

Python 3.10 or newer. For training, an NVIDIA GPU and a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) are strongly advised.

```bash
git clone https://github.com/TarunKondraju/field-crop-mapper.git
cd field-crop-mapper
pip install -e .
```

## Run

```bash
python make_demo.py                               # optional: two made-up field images
field-crop-mapper --data data --work workspace
```

The app opens at <http://localhost:8771>. Point `--data` at your own folder of GeoTIFF orthomosaics. They need a projected map coordinate system (for example UTM). The Pix4D folder layout is recognised, and DSM and DTM files are picked up from it.

## Train your own model

No trained model is included. Mark crops in the app, then:

```bash
export FCM_DATA=data FCM_WORK=workspace           # PowerShell: $env:FCM_DATA="data"; $env:FCM_WORK="workspace"
python -m field_crop_mapper.train_build           # tiles from your marks
python -m field_crop_mapper.train 30              # 30 epochs; saves workspace/models/crop.pt
python -m field_crop_mapper.test_model workspace/models/crop.pt 0 first
```

The first training run downloads the YOLO26 starting weights through Ultralytics.

Unmarked plants are ignored in training, because their crop is unknown. Only clear bare ground and water outside your marks are learnt as "not crop".

## Choose the model

The **Model** menu next to *Identify crop and area* lists the methods; those not yet trained are greyed out.
After `train_build`, train any of the others on the same tiles:

```bash
pip install -e ".[methods]"
python -m field_crop_mapper.train_methods unet deeplab segformer dinov2 rf
```

**All trained methods together** (at least three) gives each pixel the class most of them chose, and the results
table shows the share of each field on which they agree. Low agreement means the area should be checked on the ground.
`test_model` scores YOLO26 only. A progress bar under the button shows which model is running and how far it has got.

The first training of each network downloads its public starting weights (ImageNet ResNet, `nvidia/mit-b2`,
DINOv2 ViT-S/14). Check their licences before use; the SegFormer encoder weights are released by NVIDIA for
non-commercial use.

## Limits

- Images are processed at 10 cm per pixel, and one image may cover at most about 800 m.
- Season grouping follows north Indian cropping seasons (kharif, rabi). Change `season()` in `copymarks.py` and `RIPE_MONTHS` in `train_build.py` for other regions.
- The growth-stage note is a rough colour rule, not a validated estimate.
- A crop with only a few marked blocks will not be learnt well. Check the test results before trusting areas.

## Licence

AGPL-3.0, because the model code depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.

## Author

Dr. Tarun Teja Kondraju
