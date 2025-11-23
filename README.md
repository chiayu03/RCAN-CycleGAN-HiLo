# RCAN-CycleGAN for HiLo-like Optical Sectioning

This repository contains a lightweight RCAN-based CycleGAN implementation in TensorFlow/Keras
for translating wide-field endomicroscopy images into HiLo-like optical-sectioned images
(and vice versa).

The code is organized into three main scripts:

- `models/cyclegan_model.py` – model definitions (generators, discriminators, CycleGAN wrapper)
- `train.py` – training loop (CycleGAN with LSGAN loss, cycle consistency, identity, and SSIM)
- `predict_eval.py` – inference and quantitative evaluation (SSIM / PSNR, plus baseline)

> **Note:** The original project uses 256×256 grayscale `.tif` images and wide-field/HiLo
> pairs from an endomicroscopy HiLo dataset.

---

## 1. Model Overview

### 1.1 Generators: RCAN-style (G and F)

Both generators are variants of a lightweight **Residual Channel Attention Network (RCAN)**:

- Shallow feature extraction (3×3 Conv)
- Several **Residual Channel Attention Blocks (RCABs)**:
  - Two 3×3 convolutions with LeakyReLU
  - A spatial attention Conv layer (with sigmoid) to re-weight features
  - Residual connection from block input to output
- A trunk convolution and long skip connection from shallow features
- Final 3×3 Conv to output a 1-channel image

Directions:

- **G**: wide-field → HiLo-like
- **F**: HiLo-like → wide-field

### 1.2 Discriminators: PatchGAN with Instance Normalization

The discriminators use a **PatchGAN** architecture:

- 4×4 convolutions with stride 2 for downsampling
- LeakyReLU activations
- **InstanceNormalization** (custom Keras layer) applied after all but the first conv
- Final 4×4 Conv outputs a 2D map of real/fake logits, each corresponding to a local image patch

This replaces Batch Normalization with Instance Normalization, which often works better for
image-to-image translation with smaller batch sizes and style/contrast differences.

### 1.3 Losses and Optimization

The training script implements:

- **Adversarial loss** (LSGAN, using MSE):
  - Generator tries to make discriminator outputs close to 1
  - Discriminator tries to separate real and fake patches
- **Cycle consistency loss**:
  - L1 loss between real A and cycled A (A → B → A)
  - L1 loss between real B and cycled B (B → A → B)
  - Plus an **SSIM term** to emphasize structural similarity
- **Identity loss**:
  - Encourages G(B) ≈ B and F(A) ≈ A when fed images from their own domain

Weighted combination (in `train.py`):

- `LAMBDA_ADV` – adversarial loss weight
- `LAMBDA_CYCLE` – cycle-consistency weight
- `LAMBDA_ID` – identity loss weight
- `LAMBDA_SSIM` – SSIM term inside the cycle loss

Optimizers:

- **TTUR** (Two Time-Scale Update Rule):
  - Adam for generators (G, F) with a higher learning rate
  - Adam for discriminators (D_A, D_B) with a lower learning rate

---

## 2. Installation

### 2.1 Clone this repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
````

### 2.2 Create and activate a virtual environment (optional but recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2.3 Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** By default, `tensorflow` installs the CPU version.
> If you have a GPU environment with CUDA/cuDNN, you may instead install
> `tensorflow-gpu` or a specific TensorFlow version that matches your system.

---

## 3. Dataset Preparation

The code assumes **grayscale `.tif` images** resized to **256×256**.
There are two domains:

* **Domain A (wide-field)** – e.g., `Uni_aligned`, `Uni_input`
* **Domain B (HiLo)** – e.g., `HiLo_ground truth`

A recommended directory layout:

```text
data/
├── TrainA/          # wide-field training images (domain A)
├── TrainB/          # HiLo training images (domain B)
├── ValTestA/        # wide-field validation/test images
└── ValTestB/        # HiLo validation/test images
```

In the original project, filenames are related by a simple string replacement:
for example, `"UniC..."` ↔ `"HiLoC..."`, and the prediction script uses
`fname.replace("UniC", "HiLoC")` to match input to ground truth.

Before running the scripts, edit the **paths at the top** of `train.py` and
`predict_eval.py` to point to your own dataset, for example:

```python
# In train.py
path_train_A = "/path/to/data/TrainA"
path_train_B = "/path/to/data/TrainB"

# In predict_eval.py
input_folder = "/path/to/data/ValTestA"
gt_folder    = "/path/to/data/ValTestB"
output_folder = "./Predictions"
```

---

## 4. Training

### 4.1 Configure training script

Open `train.py` and check:

* **Data paths**: `path_train_A`, `path_train_B`
* **Image size**: `IMG_SIZE = (256, 256)` (should match your dataset)
* **Batch size**: `BATCH_SIZE`
* **Number of epochs**: `EPOCHS`
* **Output/checkpoint directory**: `save_dir`

By default, the script:

* Builds the CycleGAN model from `models/cyclegan_model.py`
* Tries to **resume** from the latest epoch in `save_dir` if existing `.h5` files are found
* Uses `tf.data` pipelines with shuffle, batch, and prefetch
* Saves model checkpoints every 5 epochs
* Plots loss curves as `loss_curves.png` in `save_dir`

### 4.2 Run training

```bash
python train.py
```

At the end of training, you should see `.h5` files such as:

* `G_generator_epoch_XXX.h5`
* `F_generator_epoch_XXX.h5`
* `D_A_epoch_XXX.h5`
* `D_B_epoch_XXX.h5`

and a `loss_curves.png` showing generator and discriminator losses over epochs.

---

## 5. Inference and Evaluation

The script `predict_eval.py`:

* Loads a trained generator `G` (e.g., `G_generator_epoch_450.h5`)
* Runs inference on validation/test wide-field images
* Saves predicted HiLo-like images
* Computes **SSIM** and **PSNR** between:

  * `prediction` vs `ground truth`
  * `input` vs `ground truth` (baseline)
* Logs per-image metrics and averages into a CSV file

### 5.1 Configure paths

At the top of `predict_eval.py`, set:

```python
IMG_SIZE = (256, 256)

input_folder  = "/path/to/data/ValTestA"  # wide-field input
gt_folder     = "/path/to/data/ValTestB"  # HiLo ground truth
output_folder = "./Predictions"

model_path = "./Results/G_generator_epoch_450.h5"
```

The script will automatically create `output_folder` if it does not exist and
write predicted `.tif` files and a CSV file, e.g.:

```text
Predictions/
├── some_image_pred.tif
├── ...
└── ssim_psnr_SSIM.csv
```

The CSV file contains:

* Per-image `SSIM` and `PSNR` for **prediction vs GT**
* Per-image `SSIM_baseline` and `PSNR_baseline` for **input vs GT**
* Averages at the end of the file:

  * `Average` (prediction vs GT)
  * `Average_baseline` (input vs GT)

### 5.2 Run inference & evaluation

```bash
python predict_eval.py
```

The script will print:

* Number of processed images
* Average SSIM/PSNR for prediction vs ground truth
* Average baseline SSIM/PSNR for input vs ground truth

---

## 6. GPU Configuration

In the original environment, the training script may include lines such as:

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
```

This pins TensorFlow to a specific GPU. For a more general public setup, you may:

* Remove or comment out this line, and let TensorFlow choose available GPUs, or
* Set it externally in your shell before running Python:

```bash
export CUDA_VISIBLE_DEVICES=0  # use GPU 0
python train.py
```

Make sure your CUDA and cuDNN versions are compatible with the installed TensorFlow.

---

## 7. Citation

If you use this code in academic work, please consider citing the corresponding paper or project
once it is published.

> *Example placeholder (update with your own reference):*
>
> Lin, C.-Y. et al., “Histogram-Based Res-UNet Model for Optical Sectioning HiLo Endo-Microscopy,” 2025.

---

## 8. License

This project is released under the **MIT License** (see the `LICENSE` file for details).

Feel free to use, modify, and extend the code for your own research and applications.
Contributions and pull requests are welcome.