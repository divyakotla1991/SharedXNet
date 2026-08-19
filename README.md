[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22005992.svg)](https://doi.org/10.5281/zenodo.22005992) [![GitHub](https://img.shields.io/badge/GitHub-SharedXNet-black?logo=github)](https://github.com/divyakotla1991/SharedXNet)

# SharedXNet

## Shared Representation Learning for Simultaneous Disease Detection and Classification in Chest X-Rays



## Shared Representation Learning for Simultaneous Disease Detection and Classification in Chest X-Rays

## Overview

SharedXNet is a PyTorch-based multi-task deep learning framework for simultaneous multi-label thoracic disease classification and lesion-level bounding-box detection from chest X-ray images. The framework combines a shared ResNet-50 convolutional backbone with a Cross-Task Attention Fusion (CTAF) module that explicitly exchanges information between global disease-semantic features and local lesion-oriented spatial features. An adaptive gradient-based multi-task loss-balancing mechanism dynamically regulates the contributions of classification and detection objectives during joint optimization.

The implementation additionally supports Grad-CAM and CTAF attention visualization, staged NIH ChestXray14-to-VinDr-CXR training, repeated-run statistical evaluation, ablation experiments, cross-dataset analysis, and computational-performance profiling.

## Key Features

- Simultaneous multi-label disease classification and lesion detection
- ImageNet-pretrained ResNet-50 shared backbone
- Global semantic and local spatial feature projections
- Bidirectional Cross-Task Attention Fusion (CTAF)
- Eight-head Transformer-style cross-attention
- Residual cross-task feature fusion
- Multi-label classification head
- Anchor-free dense lesion-detection head
- Adaptive gradient-based multi-task loss weighting
- NIH ChestXray14 classification-oriented pretraining
- VinDr-CXR joint multi-task fine-tuning
- Validation-derived class-specific classification thresholds
- Confidence filtering and class-wise NMS
- Grad-CAM and CTAF attention visualization
- Five-run statistical evaluation and ablation support
- Cross-dataset classification evaluation
- Mixed-precision training, early stopping, checkpointing, and YAML configuration
- Synthetic smoke-test mode for installation verification

## Proposed Architecture

```text
Chest X-Ray
     |
     v
Preprocessing (512 x 512)
     |
     v
ResNet-50 Shared Backbone
     |
     v
Fconv: 2048 x 16 x 16
     |
     +----------------------+
     |                      |
     v                      v
Global Projection       Local Projection
2048 -> 512             2048 -> 512
     |                      |
     v                      v
Global Semantic         Local Spatial
Features                Features
     |                      |
     +----------+-----------+
                |
                v
Cross-Task Attention Fusion (CTAF)
Bidirectional Attention, 8 Heads
                |
                v
Residual Feature Fusion
                |
        +-------+-------+
        |               |
        v               v
Classification       Detection
Head                 Head
        |               |
        v               v
Multi-Label          Bounding Boxes
Probabilities        + Objectness + Class Scores
```

## Cross-Task Attention Fusion (CTAF)

CTAF is the principal feature-interaction component of SharedXNet. It uses two complementary directions of multi-head cross-attention.

### Global-to-Local Interaction

```text
Q = Global Features
K = Local Features
V = Local Features
```

This direction enables classification-oriented representations to retrieve localized lesion evidence.

### Local-to-Global Interaction

```text
Q = Local Features
K = Global Features
V = Global Features
```

This direction allows lesion-localization features to incorporate broader disease context.

### CTAF Parameters

| Parameter | Default |
|---|---:|
| Embedding dimension | 512 |
| Attention heads | 8 |
| Dimension per head | 64 |
| Spatial tokens | 256 |
| Attention dropout | 0.1 |

Outputs from both directions are concatenated, projected back to 2048 channels, and combined with the original ResNet-50 feature representation through residual addition.

## Adaptive Multi-Task Learning

SharedXNet jointly optimizes classification and detection using dynamically balanced task weights:

```text
L_total = alpha(t) * L_cls + beta(t) * L_det
```

The detection objective contains bounding-box, objectness, and detection-class terms:

```text
L_det = lambda_box * L_box
      + lambda_obj * L_obj
      + lambda_det_cls * L_det_cls
```

The framework uses:

- Binary Cross-Entropy for multi-label classification
- Smooth L1 loss for bounding-box regression
- Binary Cross-Entropy for objectness
- Binary Cross-Entropy for detection-class prediction

Adaptive weighting is intended to prevent one task from persistently dominating the optimization of the shared representation.

## Dataset Strategy

### NIH ChestXray14

NIH ChestXray14 is used for classification-oriented pretraining. It provides large-scale image-level multi-label thoracic disease annotations but not comprehensive lesion bounding boxes required for joint detection training.

```text
NIH ChestXray14
       |
       v
   ResNet-50
       |
       v
Classification Head
       |
       v
Multi-Label BCE Training
```

### VinDr-CXR

VinDr-CXR is used for joint multi-task training and evaluation because it provides both image-level and lesion-level information.

```text
NIH-pretrained weights
        |
        v
Complete SharedXNet
        |
        v
VinDr-CXR
        |
        +------ Classification
        |
        +------ Detection
```

## Detection Implementation

The methodology specifies prediction of bounding-box coordinates, objectness scores, and disease-class probabilities, but it does not prescribe a particular anchor design. This repository therefore uses a reproducible anchor-free dense prediction strategy operating on the 16 x 16 spatial feature grid.

Each prediction location estimates:

- Bounding-box parameters
- Objectness
- Disease-class logits

### Post-Processing Settings

| Setting | Value |
|---|---:|
| Detection confidence threshold | 0.25 |
| Class-wise NMS IoU | 0.50 |
| Maximum detections per image | 100 |

## Repository Structure

```text
SharedXNet/
|-- README.md
|-- requirements.txt
|-- config.yaml
|-- train_nih.py
|-- train_multitask.py
|-- evaluate.py
|-- inference.py
|-- statistics.py
|-- smoke_test.py
|
|-- configs/
|   |-- nih_pretrain.yaml
|   |-- vindr_multitask.yaml
|   `-- ablation.yaml
|
|-- datasets/
|-- models/
|-- losses/
|-- engine/
|-- metrics/
|-- explainability/
|-- postprocessing/
|-- experiments/
`-- outputs/
```

## Installation

```text
git clone https://github.com/divyakotla1991/SharedXNet
cd SharedXNet
python -m venv sharedxnet_env
```

### Activate Environment - Linux/macOS

```text
source sharedxnet_env/bin/activate
```

### Activate Environment - Windows

```text
sharedxnet_env\Scripts\activate
```

### Install Dependencies

```text
pip install -r requirements.txt
```

## Recommended Environment

| Component | Recommended Configuration |
|---|---|
| Python | 3.10 |
| PyTorch | 2.x |
| CUDA | CUDA-compatible environment |
| GPU | NVIDIA GPU recommended |
| Input size | 512 x 512 |

A GPU with sufficient memory is strongly recommended for full-resolution multi-task training.

## Verify the Installation

```text
python smoke_test.py
```

The synthetic smoke test verifies dataset tensor flow, model initialization, ResNet-50, CTAF, classification and detection outputs, loss calculation, and backward propagation.

## Data Preparation

### NIH ChestXray14

```text
data/
`-- NIH/
    |-- images/
    `-- Data_Entry_2017.csv
```

Update the corresponding paths in:

```text
configs/nih_pretrain.yaml
```

### VinDr-CXR

```text
data/
`-- VinDr-CXR/
    |-- train/
    |-- test/
    `-- annotations/
```

Update the corresponding paths in:

```text
configs/vindr_multitask.yaml
```

The directory structure can be adapted by changing the dataset-loader configuration.

## Image Preprocessing

The preprocessing pipeline includes:

- Resize to 512 x 512
- Intensity normalization
- Bounding-box coordinate transformation
- Random horizontal flipping
- Small rotation
- Scaling and translation
- Intensity/contrast augmentation
- Optional CLAHE
- Tensor conversion

Geometric transformations are applied consistently to images and bounding boxes. Validation and test images use deterministic preprocessing only.

## Stage 1: NIH Classification Pretraining

Run:

```text
python train_nih.py --config configs/nih_pretrain.yaml
```

This stage learns transferable thoracic representations using image-level multi-label classification.

A successful run produces a pretrained checkpoint such as:

```text
outputs/checkpoints/nih_best.pth
```

## Stage 2: Joint VinDr Multi-Task Training

Run:

```text
python train_multitask.py --config configs/vindr_multitask.yaml
```

The trainer loads NIH-pretrained parameters when configured and subsequently optimizes the ResNet-50 backbone, CTAF module, classification head, and detection head using the adaptive multi-task objective.

## Default Training Parameters

| Parameter | Value |
|---|---:|
| Input Resolution | 512 x 512 |
| Backbone | ResNet-50 |
| CTAF Dimension | 512 |
| Attention Heads | 8 |
| Attention Dropout | 0.1 |
| Classification Dropout | 0.4 |
| Optimizer | Adam |
| Initial Learning Rate | 1 x 10^-4 |
| Minimum Learning Rate | 1 x 10^-6 |
| Maximum Epochs | 100 |
| Batch Size | 32 |
| Gradient Clip | 5.0 |
| Early-Stopping Patience | 15 |
| Confidence Threshold | 0.25 |
| NMS IoU Threshold | 0.50 |
| Maximum Detections | 100 |

## Configuration

```text
model:
  backbone: resnet50
  input_size: 512
  ctaf_dim: 512
  attention_heads: 8
  attention_dropout: 0.1
  classification_dropout: 0.4

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.0001
  min_learning_rate: 0.000001
  optimizer: adam
  gradient_clip: 5.0
  patience: 15

detection:
  confidence_threshold: 0.25
  nms_iou_threshold: 0.50
  max_detections: 100

experiment:
  seed: 42
```

## Evaluation

Run:

```text
python evaluate.py \
    --config configs/vindr_multitask.yaml \
    --checkpoint outputs/checkpoints/sharedxnet_best.pth
```

### Classification Metrics

- Precision
- Recall
- F1-score
- Macro-F1
- Micro-F1
- Class-wise F1-score
- ROC-AUC
- Class-wise AUC

### Class-Specific Threshold Optimization

A fixed probability threshold of 0.5 is not assumed.

For each disease class, the validation set is searched for the threshold that maximizes class-wise F1. The selected threshold is then frozen before test-set evaluation.

### Detection Metrics

- Intersection over Union (IoU)
- Mean IoU (mIoU)
- Average Precision (AP)
- mAP@0.50
- mAP@0.75

## Inference

Run:

```text
python inference.py \
    --checkpoint outputs/checkpoints/sharedxnet_best.pth \
    --image path/to/chest_xray.png
```

The inference pipeline performs deterministic preprocessing, SharedXNet forward propagation, class-specific thresholding, detection confidence filtering, class-wise NMS, and final prediction generation.

## Explainability

### Grad-CAM

Grad-CAM identifies image regions influencing a selected disease-class prediction.

Outputs are stored under:

```text
outputs/gradcam/
```

### CTAF Attention Visualization

Both Global-to-Local and Local-to-Global CTAF interaction directions can be visualized.

These attention maps illustrate internal feature interaction and should not be interpreted as lesion-segmentation masks.

Outputs are stored under:

```text
outputs/attention_maps/
```

### Bounding-Box Visualization

Detection outputs provide:

- Explicit lesion location
- Predicted lesion class
- Detection confidence

Together, Grad-CAM, CTAF attention, and bounding boxes provide complementary interpretations of model behavior.

## Ablation Experiments

The framework supports the following ablation configurations:

- Full SharedXNet
- SharedXNet without CTAF
- SharedXNet without adaptive weighting
- Shared backbone with fixed loss weighting
- Global-to-local CTAF only
- Local-to-global CTAF only
- SharedXNet without NIH pretraining

Run:

```text
python experiments/ablation.py --config configs/ablation.yaml
```

## Repeated-Run Evaluation

For robust experimental reporting, SharedXNet supports repeated independent runs using different random seeds.

The framework can aggregate:

- Mean
- Standard deviation
- 95% confidence intervals

for principal classification and detection metrics.

## Statistical Analysis

Run:

```text
python statistics.py
```

The statistical analysis includes:

- Paired t-test
- Wilcoxon signed-rank test
- p-values
- Confidence intervals
- Effect-size analysis

## Cross-Dataset Evaluation

Cross-dataset analysis is supported for harmonized image-level disease labels shared between VinDr-CXR and NIH ChestXray14.

Because equivalent lesion-level annotations are not available across all labels, cross-dataset lesion-detection performance should not be reported where ground-truth bounding-box supervision is unavailable.

## Computational Efficiency

The framework supports profiling of:

- Number of parameters
- Trainable parameters
- Inference latency
- Throughput
- GPU memory usage
- Training time
- Model size

## Expected Experimental Outputs

The following outputs are organized under the `outputs/` directory:

```text
training_history.csv
classification_metrics.csv
classwise_classification.csv
detection_metrics.csv
classwise_detection.csv
validation_thresholds.csv
adaptive_loss_history.csv
five_run_statistics.csv
statistical_tests.csv
efficiency_metrics.csv
predictions.csv
```

## Reproducibility

Random seeds are controlled using:

```text
random.seed(seed)
numpy.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
```

For each experiment, retain:

- Configuration file
- Random seed
- Dataset split
- Checkpoint
- Training history
- Validation thresholds
- Final evaluation metrics

## Suggested Experimental Workflow

1. Prepare NIH ChestXray14
2. Prepare VinDr-CXR
3. Run smoke test
4. NIH classification pretraining
5. VinDr joint multi-task training
6. Optimize validation thresholds
7. Evaluate test classification
8. Evaluate lesion detection
9. Generate Grad-CAM
10. Generate CTAF attention maps
11. Run ablation experiments
12. Run five independent seeds
13. Perform statistical testing
14. Run cross-dataset evaluation
15. Profile computational efficiency

## Research Scope

SharedXNet is intended as a research implementation for retrospective chest X-ray experiments using public datasets.

The repository is not intended to provide clinical diagnoses or function as a medical device.

Experimental results obtained from public datasets should not be interpreted as evidence of deployment readiness without prospective, multi-institutional, and clinically supervised validation.

## Citation

If this repository contributes to your research, cite the corresponding SharedXNet research paper.

Replace the placeholder bibliographic fields after publication.

```text
@article{sharedxnet,
  title   = {SharedXNet: A Shared Representation Learning Framework for Simultaneous Disease Detection and Classification in Chest X-Rays},
  year    = {2026}
}
```

## License

This repository is provided for academic and research purposes.

Users are responsible for complying with the respective licenses, access conditions, and usage policies of NIH ChestXray14, VinDr-CXR, pretrained models, and all third-party software dependencies.

## Disclaimer

This software is provided for research and educational use only.

It is not a clinical diagnostic system and should not be used to make medical decisions or replace professional interpretation by qualified healthcare practitioners.
