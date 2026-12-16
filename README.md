# Neural Networks & Deep Learning Research Lab

A collection of Python and TensorFlow experiments exploring neural-network fundamentals, deep-learning architectures, computer vision, generative models, and selected advanced learning methods.

This repository is organized as a learning and experimentation lab: individual scripts demonstrate particular models or techniques, rather than one unified production application.

![Experiment map](docs/experiment-map.svg)

## Topics and implementations

| Topic | Representative files |
|---|---|
| Perceptrons and ANN fundamentals | `LAB2_PERCEPTRON.py`, `Lab3_Perceptron.py`, `Lab06_ANN.py`, `Lab07_Ann.py`, `ANN_processing.py` |
| Image processing | `LAB4_Images.py`, `Lab04_imageProcessing.py` |
| CNN architectures | `CNN_Lab08.py`, `CNNavg.py`, `CNNmax.py`, `LeNet5.py`, `VGG16.py`, `VGG_16.py` |
| Regularization | `Regularization.py` |
| Autoencoders | `Lab10_Autoencoders.py` |
| Denoising autoencoders | `Lab11_Denoising.py` |
| GANs | `GANS.py`, `Lab12_GANs.py` |
| Self-organizing maps | `Lab13_som.py`, `minisom.py` |
| Graph neural networks | `Lab18_GNN.py` |
| Interactive ML/game experiment | `Cartwheel game.py` |

Saved `.keras` files are model artifacts produced by selected experiments. Image and CSV files support individual scripts.

## Technology

- Python
- TensorFlow / Keras
- NumPy and pandas
- Matplotlib
- scikit-learn
- OpenCV and Pillow
- TensorFlow GNN for the graph experiment

See `requirements.txt` for the pinned environment used by this repository.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run an individual experiment from the repository root, for example:

```bash
python Lab06_ANN.py
python LeNet5.py
python Lab10_Autoencoders.py
python Lab13_som.py
```

Each script has its own data and execution assumptions. Review the selected file before running it.

## Data and reproducibility

Some experiments expect local CSV/image datasets that are not included in the repository. In particular, `GANS.py` contains a machine-specific Windows dataset path; update that path or refactor it into a command-line/configuration value before running on another machine.

Do not assume that every saved model can be reproduced from the repository alone. Record dataset provenance, preprocessing, random seeds, training settings, and evaluation metrics when extending an experiment.

## Suggested next improvements

- Group scripts into topic folders while preserving their original entry points.
- Add a small README for each experiment with dataset, architecture, command, and observed result.
- Replace machine-specific paths with configuration arguments.
- Separate generated model checkpoints and datasets from source code where practical.
- Add reproducible evaluation and comparisons rather than relying only on training accuracy.
