# Brain Tumor Detection (CNN)

A Convolutional Neural Network (CNN) built with TensorFlow and Keras for binary classification of brain MRI images (`yes` vs. `no` tumor).

## Overview
- **Input Size:** `224 x 224` RGB images (`IMG_SIZE = 224`)
- **Dataset Split:** `80%` training (`1,604` images) and `20%` validation (`400` images) via `ImageDataGenerator` with pixel rescaling (`1.0 / 255`)
- **Architecture:**
  - Three `Conv2D` + `MaxPooling2D` blocks (`32`, `64`, and `128` filters with `3x3` kernels and `ReLU` activation)
  - `Flatten` layer followed by a `128`-unit `Dense` (`ReLU`) layer and a `1`-unit `Dense` (`Sigmoid`) output layer
- **Training Setup:** `Adam` optimizer, `binary_crossentropy` loss, `5` epochs, batch size `32`

## Usage
1. Mount Google Drive and point the generator to your dataset directory (`/content/drive/MyDrive/brain_tumor_detaction`).
2. Train and save the model (`brain_tumor_detaction.h5` or `.keras`).
3. Load the saved model, preprocess a `224 x 224` image (rescaled by `1.0 / 255`), and run `model.predict()` using a `0.5` threshold.
