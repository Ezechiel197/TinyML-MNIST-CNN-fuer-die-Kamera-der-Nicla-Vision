# MNIST-CNN for the Arduino Nicla Vision Camera

This project trains a Convolutional Neural Network (CNN) on the **MNIST** dataset using an augmentation pipeline tailored to real camera conditions in **TensorFlow 2.21.0**. The goal is robust digit recognition on an embedded vision system such as the **Arduino Nicla Vision**, including a pruned model variant (`mnist_cnn_Pruned.txt` / TFLite conversion).

---

## Overview & Core Concepts

- **Color Space Separation (Ink Space vs. Paper Space):** Training starts in the original MNIST ink space (digit = `1.0`, background = `0.0`) so geometric transformations can cleanly fill empty border regions with `0.0`. Before lighting and noise augmentation, `to_paper(x)` converts into paper space (`1.0 - x`: dark digit on a bright background), matching the target camera image.
- **Camera-Realistic Augmentation:** The pipeline combines stroke-width variation, geometric distortions (including perspective for angled camera views), lighting changes, and sensor noise.
- **Model Compression & Pruning:** The pruned TFLite model structure (`TFL3`, `min_runtime_version 2.21.0`, MLIR-converted) reduces network complexity across Conv2D, MaxPooling, Flatten, and Dense layers for deployment on resource-constrained hardware.

---

## Data & Augmentation Pipeline

The processing pipeline in the notebook runs through five fixed stages:

1. **Load & Normalize Dataset:** Loads the 60,000 training and 10,000 test images (`28×28×1`, `float32`, range `[0.0, 1.0]`) from `tf.keras.datasets.mnist.load_data()` in ink space.
2. **Adjust Stroke Width (`stroke_width`):** Uses morphology via `tf.nn.max_pool2d` (`(2, 2)`, stride `1`, padding `"SAME"`) to vary stroke thickness (e.g., thinner pencil-like strokes compared to typical MNIST strokes).
3. **Geometric Augmentation (`geo_aug`):** Applies sequentially in ink space:
  - `RandomZoom((-0.2, 0.3), fill_mode="constant")` for scale variations
  - `RandomPerspective(0.4, 0.4)` for perspective distortion (camera angles)
  - `RandomTranslation(0.25, 0.25, fill_mode="constant")` for shifts within the frame
  - `RandomRotation(0.15)` for rotations
4. **Inversion to Paper Space (`to_paper`):** Computes `x = 1 - x` so digits are dark and the background is bright.
5. **Photometric Augmentation & Clipping (`photo_aug`):** Simulates lighting and sensor effects in paper space with `RandomBrightness((-0.4, 0.1), value_range=(0, 1))`, `RandomContrast(0.2)`, and `GaussianNoise(0.08)`, clipping the result to `[0.0, 1.0]` via `tf.clip_by_value(x, 0.0, 1.0)`.

> **Note:** In the notebook, `BATCH = 128` and `AUTOTUNE = tf.data.AUTOTUNE` are already prepared for the downstream `tf.data` pipeline.

---

## Model Architecture & Pruned TFLite Variant

From the layer names and operation graphs of the converted model (`mnist_cnn_Pruned.txt`), the CNN pipeline structure can be mapped as follows:

| Stage / Block | Involved Operations (from Model Graph) | Function |
| :--- | :--- | :--- |
| **Feature Extraction 1** | `conv2d_1/convolution`, `BiasAdd`, `Relu`, `max_pooling2d_1/MaxPool2d` | Local edge detection & spatial downsampling |
| **Feature Extraction 2** | `conv2d_1_2/convolution`, `BiasAdd`, `Relu`, `max_pooling2d_1_2/MaxPool2d` | Deeper feature extraction & further resolution reduction |
| **Feature Extraction 3** | `conv2d_2_1/convolution`, `BiasAdd`, `Relu`, `max_pooling2d_2_1/MaxPool2d` | Higher-level spatial features for digit shapes |
| **Classification Head** | `flatten_1/Reshape` → `dense_1/MatMul` (`Relu`) → `dense_1_2/MatMul` (`BiasAdd`) | Outputs class logits (`output_0` / `serving_default_keras_tensor_20:0`) |

- **Runtime & Format:** FlatBuffer header `TFL3`, generated via MLIR (`MLIR Converted.`), with `min_runtime_version 2.21.0` and `serving_default` as signature input/output.

---

## Project Structure

```text
├── MNIST-CNN für die Kamera der Nicla Vision.ipynb   # Data preparation, augmentation & visualization
├── mnist_cnn_Pruned.txt                              # Converted / pruned model representation (TFL3 / MLIR)
└── README.md                                         # Project documentation
```

---

## Author
Ezechiel Tonkeme

---

## Picture
<img width="464" height="676" alt="image" src="https://github.com/user-attachments/assets/2ebfd97a-f5bf-4294-b876-363e4fbfac09" />


