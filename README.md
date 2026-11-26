# Screw Inspection System

A computer vision project for automatically detecting defective screws using **PatchCore anomaly detection**. The goal is to develop a vision-based inspection system that can eventually integrate with a conveyor belt and ESP32 controller to identify and reject defective screws.

## Current Progress

The initial computer vision pipeline has been implemented and tested using the screw category from the [MVTec Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad).

**Completed:**
- Python environment configured with NVIDIA GPU acceleration.
- MVTec screw dataset downloaded and loaded.
- PatchCore anomaly detection model trained using only normal screw images.
- Individual screw inference implemented with anomaly scores and heatmaps.
- Full test dataset evaluation implemented.
- Diagnostic script created to visualize misclassified screws and generate reports.

**Initial Evaluation Results:**

| Metric | Result |
|---|---:|
| Test images | 160 |
| Accuracy | 92.50% |
| Precision | 94.21% |
| Recall | 95.80% |
| F1 Score | 95.00% |

These results are from the MVTec benchmark dataset and do not yet represent performance on the actual conveyor system.

## Requirements

- Python 3.11
- NVIDIA GPU with compatible CUDA support (optional, but recommended)
- Git
- MVTec AD dataset (screw category)

## Installation

Clone the repository:

```bash
git clone https://github.com/m0zzaR/ScrewInspection.git
cd ScrewInspection
```

Create and activate a virtual environment:

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Verify that PyTorch can access your GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Dataset Setup

Download the MVTec Anomaly Detection Dataset and place the `screw` category inside the project's `dataset` directory.

The expected structure is:

```text
ScrewInspection/
├── dataset/
│   └── screw/
│       ├── train/
│       │   └── good/
│       ├── test/
│       │   ├── good/
│       │   ├── manipulated_front/
│       │   ├── scratch_head/
│       │   ├── scratch_neck/
│       │   ├── thread_side/
│       │   └── thread_top/
│       └── ground_truth/
├── src/
├── models/
├── results/
└── requirements.txt
```

The dataset is not included in this repository. Refer to MVTec's licensing terms before using it, particularly for commercial applications.

## Running the Project

Run commands from the main project directory with the virtual environment activated.

**1. Train the model**

```powershell
python .\src\train.py
```

This trains PatchCore using normal screw images and saves the trained checkpoint under:

```text
results/Patchcore/MVTecAD/screw/
```

**2. Test an individual image**

```powershell
python .\src\test_model.py
```

The script runs inference on the selected test image and displays the original image and anomaly heatmap.

**3. Evaluate the entire dataset**

```powershell
python .\src\evaluate_model.py
```

This evaluates all test categories and calculates accuracy, precision, recall, and F1 score. It also generates:

```text
results/evaluation_report.csv
```

**4. Diagnose model performance**

```powershell
python .\src\diagnose_model.py
```

This generates anomaly heatmaps for misclassified images and a detailed CSV report:

```text
results/diagnostics/
├── diagnostic_report.csv
└── misclassified_images/
```

## Future Development

The next development stages are:

- Test sensitivity to screw position, rotation, and scale.
- Integrate a camera and develop screw localization using OpenCV.
- Process multiple images of a rotating screw as one inspection.
- Improve anomaly detection accuracy using real camera data.
- Integrate computer vision decisions with the ESP32.
- Implement automated rejection of defective screws on the conveyor.

**Project Status:** Computer vision prototype completed; physical system integration and real-world validation are in progress.