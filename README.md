# tensorflow-scripting

Notebooks and scripts from working through image classification with TensorFlow and Keras, from a first sequential network up to transfer learning on chest X-rays.

## What's inside

| File | What it covers |
|---|---|
| `theoretical_drug_test.py` | A first sequential network on synthetic data, plus saving and loading a model |
| `dogs_and_cats.ipynb` | Two-class image classification, then fine-tuning a pretrained VGG16 to tell only cats from dogs |
| `pneumonia_detector.ipynb` | Classifying lung X-rays as healthy, viral pneumonia or bacterial pneumonia |
| `googlenet_pneumo.ipynb`, `googlenet_test.ipynb` | The same pneumonia task with a GoogLeNet-style (Inception) architecture |

## Data

The datasets are not in the repo. Download them from Kaggle:

- Chest X-rays: [Bacterial / Viral Pneumonia / Normal](https://www.kaggle.com/kostasdiamantaras/chest-xrays-bacterial-viral-pneumonia-normal?select=labels_train.csv)
- Cats and dogs: [Dogs vs. Cats Redux](https://www.kaggle.com/c/dogs-vs-cats-redux-kernels-edition/data?select=train.zip)

## Setup

Written in 2020 on Windows with Python 3.8.

1. Create a [virtual environment](https://docs.python.org/3/library/venv.html) (`run_venv.bat` activates it).
2. Install [TensorFlow](https://www.tensorflow.org/install/pip#virtual-environment-install) and [JupyterLab](https://jupyter.org/install).
3. For GPU training: CUDA Toolkit 10.1 and cuDNN 7.6.5.

**GPU note:** if TensorFlow cannot find the CUDA DLLs even with `PATH` set, copying them into `Windows\System32` works as a last resort.
