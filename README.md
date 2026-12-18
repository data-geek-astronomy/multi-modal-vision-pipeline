# Multimodal Vision Pipeline

Vision pipeline combining detection, segmentation, depth estimation, MoCo, and domain adaptation.

**Status:** Research code | **Stack:** Python, PyTorch, Torchvision | **Run:** `python scripts/demo_inference.py`

[Architecture](#system-architecture) · [Capabilities](#core-capabilities) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-evaluation)

## Core Capabilities

* **Object Detection**: DETR based detection
* **Semantic Segmentation**: DeepLabV3+ with 19 class Cityscapes support
* **Depth Estimation**: MiDaS/DPT models for monocular depth
* **Sensor Fusion**: Cross modal attention between RGB and depth features
* **Self Supervised Learning**: MoCo pre training for backbone initialization
* **Domain Adaptation**: DANN for cross device generalization
* **Multi Task Learning**: Uncertainty weighted loss balancing all tasks

## Quickstart

```bash
cd ~/multi-modal-vision-pipeline
pip install -r requirements.txt
```

## Project Structure

```
src/
├── models/              # Core model implementations
│   ├── moco.py         # MoCo self-supervised encoder
│   ├── dann.py         # Domain-adversarial components
│   ├── detr.py         # DETR object detection
│   ├── deeplab.py      # DeepLabV3+ segmentation
│   ├── depth_estimator.py  # Depth estimation
│   ├── sensor_fusion.py    # RGB-depth fusion
│   └── multitask.py    # Multi-task model
├── data/               # Dataset loaders
│   ├── coco_dataset.py
│   ├── cityscapes_dataset.py
│   ├── nyu_depth_dataset.py
│   └── augmentations.py
├── training/           # Training pipelines
│   ├── moco_trainer.py
│   ├── dann_trainer.py
│   ├── finetune_trainer.py
│   └── losses.py
├── inference/          # Inference pipeline
│   └── pipeline.py
└── utils/              # Utilities
    ├── checkpoint.py
    ├── metrics.py
    ├── device.py
    └── visualization.py

configs/                # Configuration files
├── base.yaml
├── moco.yaml
├── dann.yaml
└── finetune.yaml

scripts/                # Training entry points
├── train_moco.py
├── train_dann.py
└── finetune.py
```

## Usage Examples

### 1. Inference on Images

```python
from src.inference.pipeline import MultiModalPipeline, PipelineConfig
import numpy as np
from PIL import Image

# Load a pre-trained pipeline
config = PipelineConfig(
    detection_threshold=0.7,
    device="mps",  # or "cuda", "cpu"
)
pipeline = MultiModalPipeline(config)

# Run inference
image = np.array(Image.open("sample.jpg"))
result = pipeline.run_single(image)

print(f"Detections: {len(result['boxes'])}")
print(f"Segmentation shape: {result['segmentation'].shape}")
print(f"Depth shape: {result['depth'].shape}")
```

### 2. MoCo Pre Training

```bash
python scripts/train_moco.py \
    --config configs/moco.yaml \
    --data_root /path/to/images \
    --output checkpoints/moco
```

### 3. DANN Fine Tuning

```bash
python scripts/train_dann.py \
    --config configs/dann.yaml \
    --moco_ckpt checkpoints/moco/epoch_200.pt \
    --source_root /path/to/source \
    --target_root /path/to/target
```

### 4. Multi Task Fine Tuning

```bash
python scripts/finetune.py \
    --config configs/finetune.yaml \
    --backbone_ckpt checkpoints/dann/dann_best.pt \
    --coco_root /path/to/coco \
    --cityscapes_root /path/to/cityscapes \
    --nyu_root /path/to/nyu_depth
```

## System Architecture

### MoCo Self Supervised Learning
* **Backbone**: ResNet 50
* **Feature dimension**: 2048
* **Projection dimension**: 128
* **Queue size**: 65536
* **Momentum**: 0.999
* **Temperature**: 0.07

### DANN Domain Adaptation
* **Gradient Reversal**: `alpha = 2/(1+exp(-10p)) - 1`
* **Feature extractor**: ResNet 50 backbone (from MoCo)
* **Task head**: Classification for source domain
* **Domain classifier**: 2 class discriminator with ReLU + Dropout

### Multi Task Learning
* **Detection**: DETR with Hungarian matching
* **Segmentation**: DeepLabV3+ with 19 classes (Cityscapes)
* **Depth**: MiDaS/DPT monocular estimation
* **Loss weighting**: Uncertainty weighted (Kendall et al.)

## Benchmarks And Evaluation

No measured results are recorded in this repo yet. Detection, segmentation, depth, and domain adaptation metrics still need a recorded run on named datasets before any number is claimed here.

## Key Implementation Details

### MoCo Queue Management
* Queue stored as `register_buffer()` (critical for device movement)
* Circular buffer updated after each optimizer step
* Key encoder updated via EMA only (never by gradients)

### DANN Training
* **Interleaved batches**: Source and target mixed each iteration
* **Alpha schedule**: Starts near 0, ramps to 1.0 over training
* **Domain labels**: 0=source, 1=target

### Multi Task Loss
Uses Kendall et al. uncertainty weighting:
```
L_total = Σ exp(-s_i) * L_i + s_i
```
where s_i are learnable log variance parameters per task.

## Datasets

### Recommended Datasets
* **Detection/Segmentation**: COCO 2017 + Cityscapes
* **Depth**: NYU Depth v2
* **Pre training**: ImageNet or LAION (via MoCo)

### Dataset Preparation
```bash
# COCO
wget http://images.cocodataset.org/zips/train2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

# Cityscapes
# Download from: https://www.cityscapes-dataset.com/

# NYU Depth v2
# Download from: https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2_labeled.zip
```

## Device Support

* **CUDA**: Full GPU support (NVIDIA)
* **MPS**: Apple Silicon GPU support (M1/M2/M3)
* **CPU**: Fallback for inference only

## Configuration

Edit `configs/base.yaml` for global settings:
```yaml
device:
  prefer_mps: true        # Use Apple Silicon GPU
  mixed_precision: false  # Not fully supported on MPS yet

data:
  pin_memory: false       # Must be false for MPS
  num_workers: 4
```

## References

* **DETR**: [End to End Object Detection with Transformers](https://arxiv.org/abs/2005.12677)
* **DeepLabV3+**: [Encoder Decoder with Atrous Separable Convolution](https://arxiv.org/abs/1802.02611)
* **MoCo**: [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722)
* **DANN**: [Domain Adversarial Training of Neural Networks](https://arxiv.org/abs/1505.07818)

## License

MIT License

Built by Aravind Kumar. More systems at github.com/stack-overflow-survivor

Part of a public AI engineering portfolio covering serving, agents, retrieval, and evaluation.
