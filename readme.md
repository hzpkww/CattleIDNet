# Learning Discriminative Representations via Progressive Feature Fusion and Mask-Weighted Contrastive Loss for Animal Face Identification

## 1. Overview
This repository provides an implementation for **individual cattle face identification** in unconstrained farm environments.

**performance:**

- Recognition Accuracy: **99.1%**
- F1-score: **99.5%**
- mAP@0.5:0.95: **88.7%**
- Dataset scale: **6,830** dairy cattle facial images

**Keywords:** cattle face recognition; precision livestock management; background suppression; multi-scale feature fusion; ArcFace metric learning

---

## 2. Project Structure
```text
.
├── .idea/                     # IDE configs (optional)
├── __pycache__/               # Python cache
├── asserts/                   # Assets/resources (figures, logs, configs, etc.)
├── checkpoints/               # Training checkpoints
├── core/                      # Core training/inference utilities (dataloader, trainer, metrics, etc.)
├── data/                      # Data configs / splits / annotations (if provided)
├── dataset/                   # Dataset root (images/splits)
├── images/                    # Example images / visualization outputs
├── model/                     # Model definitions (BIFM, PRFE, backbone, heads, etc.)
├── comparison.py              # Compare results / ablation / baseline comparisons
├── confusion_matrix.py        # Compute & visualize confusion matrix
├── loss_functions.py          # Loss implementations (e.g., MW-ArcFace)
├── model.pt                   # Pretrained weights (if provided)
├── test.py                    # Evaluation / inference entry
└── train_efficient.py         # Training entry
```
## 3. Installation
### 3.1 Environment
Python: >= 3.8 (recommended 3.10)

OS: Windows / Linux (Linux recommended)

GPU: CUDA 11.8

### 3.2 Create a virtual environment
Conda

conda create -n cattleid python=3.10 -y
conda activate cattleid

#### Linux/Mac:
source .venv/bin/activate
#### Windows:
.venv\Scripts\activate
### 3.3 Dependencies
```shell
pip install torch torchvision timm albumentations onnx onnxruntime pycocotools PyYAML scipy numpy opencv-python psutil py-cpuinfo safetensors tqdm matplotlib scikit-learn opencv-python-headless opencv-python-headless
Install PyTorch matching your CUDA version from the official PyTorch installation guide.
```

## 4. Training
Run:

```python
python train_efficient.py #（by using YOLOv12i detect and crop the cattle face first)

#Outputs

#Checkpoints: checkpoints/

#Logs/figures: asserts/ and/or images/
python test.py #Test with pretrained weights
```
