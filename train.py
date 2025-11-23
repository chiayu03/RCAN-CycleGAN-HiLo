"""
Training script for RCAN-CycleGAN on HiLo / wide-field endomicroscopy data.

- Domain A: wide-field images
- Domain B: HiLo ground truth images
- Model: RCAN-based generators + PatchGAN discriminators with InstanceNormalization
- Loss:
  * LSGAN adversarial loss (MSE)
  * Cycle-consistency loss (L1 + SSIM)
  * Identity loss (L1)
- Optimization:
  * TTUR: different Adam learning rates for generators and discriminators
- Checkpoint:
  * Automatically resumes from latest epoch in `save_dir` if weights exist.

Author: Chia-Yu (Amanda) Lin
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tqdm import tqdm

from CycleGAN_model import CycleGANModel  # make sure this is in your PYTHONPATH

# Optional: set random seeds for reproducibility
import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ----------------------------------------------------------------------
# Paths (EDIT THESE FOR YOUR ENVIRONMENT)
# ----------------------------------------------------------------------
# Domain A: wide-field images
# Domain B: HiLo ground-truth images
path_train_A = "/path/to/TrainA"  # e.g., "data/TrainA" (wide-field)
path_train_B = "/path/to/TrainB"  # e.g., "data/TrainB" (HiLo)

IMG_SIZE = (256, 256)
BATCH_SIZE = 10

# ----------------------------------------------------------------------
# I/O utils
# ----------------------------------------------------------------------
def load_image_py(image_path):
    """Load grayscale .tif, resize to IMG_SIZE, scale to [0,1], keep channel dim."""
    path_np = image_path.numpy()
    path = path_np.decode("utf-8") if isinstance(path_np, bytes) else str(path_np)

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unable to load image: " + path)

    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = np.expand_dims(img, axis=-1).astype(np.float32) / 255.0
    return img

def load_image(image_path):
    image = tf.py_function(func=load_image_py, inp=[image_path], Tout=tf.float32)
    image.set_shape(IMG_SIZE + (1,))
    return image

def get_image_paths(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".tif")
    ]

# ----------------------------------------------------------------------
# Build datasets
# ----------------------------------------------------------------------
train_A_paths = get_image_paths(path_train_A)
train_B_paths = get_image_paths(path_train_B)

AUTOTUNE = tf.data.AUTOTUNE

dataset_A = (
    tf.data.Dataset.from_tensor_slices(train_A_paths)
    .map(load_image, num_parallel_calls=AUTOTUNE)
    .shuffle(buffer_size=len(train_A_paths), reshuffle_each_iteration=True)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

dataset_B = (
    tf.data.Dataset.from_tensor_slices(train_B_paths)
    .map(load_image, num_parallel_calls=AUTOTUNE)
    .shuffle(buffer_size=len(train_B_paths), reshuffle_each_iteration=True)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
cyclegan = CycleGANModel(input_shape_wide=(256, 256, 1), input_shape_HiLo=(256, 256, 1))
G = cyclegan.G          # A -> B
F = cyclegan.F          # B -> A
D_A = cyclegan.D_wide   # Discriminator in domain A (Wide)
D_B = cyclegan.D_HiLo   # Discriminator in domain B (HiLo)

# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------
mse_loss = tf.keras.losses.MeanSquaredError()
mae_loss = tf.keras.losses.MeanAbsoluteError()

def generator_loss(fake_output):
    return mse_loss(tf.ones_like(fake_output), fake_output)

def discriminator_loss(real_output, fake_output):
    real_loss = mse_loss(tf.ones_like(real_output), real_output)
    fake_loss = mse_loss(tf.zeros_like(fake_output), fake_output)
    return 0.5 * (real_loss + fake_loss)

def cycle_consistency_loss(real_image, cycled_image):
    return mae_loss(real_image, cycled_image)

def identity_loss(real_image, same_image):
    return mae_loss(real_image, same_image)

def ssim_loss(real, generated):
    return 1.0 - tf.reduce_mean(tf.image.ssim(real, generated, max_val=1.0))

LAMBDA_ADV = 15.0
LAMBDA_CYCLE = 10.0
LAMBDA_ID = 5.0
LAMBDA_SSIM = 5.0

# ----------------------------------------------------------------------
# Checkpoint / resume
# ----------------------------------------------------------------------
save_dir = "./aligned_result"
os.makedirs(save_dir, exist_ok=True)
latest_epoch = 0

model_files = sorted(
    [
        f
        for f in os.listdir(save_dir)
        if f.startswith("G_generator_epoch_") and f.endswith(".h5")
    ],
    key=lambda x: int(x.split("_")[-1].split(".")[0]),
)

def try_load(model, path):
    """Robust loader: first normal load, then by_name with skip_mismatch."""
    try:
        model.load_weights(path)
        print(f"[OK] Loaded weights: {path}")
        return True
    except Exception as e:
        print(f"[WARN] Standard load failed for {path}: {e}")
        try:
            model.load_weights(path, by_name=True, skip_mismatch=True)
            print(f"[OK] Partially loaded by name (skip mismatch): {path}")
            return True
        except Exception as e2:
            print(f"[FAIL] Fallback load failed for {path}: {e2}")
            return False

if model_files:
    latest_epoch = int(model_files[-1].split("_")[-1].split(".")[0])
    print(f"Resuming from epoch {latest_epoch}")

    try_load(G, os.path.join(save_dir, f"G_generator_epoch_{latest_epoch}.h5"))
    try_load(F, os.path.join(save_dir, f"F_generator_epoch_{latest_epoch}.h5"))
    try_load(D_A, os.path.join(save_dir, f"D_A_epoch_{latest_epoch}.h5"))
    try_load(D_B, os.path.join(save_dir, f"D_B_epoch_{latest_epoch}.h5"))
else:
    print("No saved models found. Starting from scratch.")

# ----------------------------------------------------------------------
# Optimizers (TTUR)
# ----------------------------------------------------------------------
g_optimizer  = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
f_optimizer  = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
d_A_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)
d_B_optimizer = tf.keras.optimizers.Adam(1e-4, beta_1=0.5)

# ----------------------------------------------------------------------
# Training step
# ----------------------------------------------------------------------
epoch_list, G_loss_list, F_loss_list, d_A_loss_list, d_B_loss_list = [], [], [], [], []

@tf.function
def train_step(real_A, real_B):
    with tf.GradientTape(persistent=True) as tape:
        # Forward cycles
        fake_B = G(real_A, training=True)     # A -> B
        cycled_A = F(fake_B, training=True)   # A -> B -> A

        fake_A = F(real_B, training=True)     # B -> A
        cycled_B = G(fake_A, training=True)   # B -> A -> B

        # Identity mappings
        same_B = G(real_B, training=True)     # B -> B
        same_A = F(real_A, training=True)     # A -> A

        # Discriminators
        disc_real_A = D_A(real_A, training=True)
        disc_real_B = D_B(real_B, training=True)
        disc_fake_A = D_A(fake_A, training=True)
        disc_fake_B = D_B(fake_B, training=True)

        # Adversarial terms
        G_loss_adv = generator_loss(disc_fake_B)
        F_loss_adv = generator_loss(disc_fake_A)

        # Cycle (L1 + SSIM)
        cycle_loss_L1 = cycle_consistency_loss(real_A, cycled_A) + cycle_consistency_loss(real_B, cycled_B)
        cycle_loss_SSIM = ssim_loss(real_A, cycled_A) + ssim_loss(real_B, cycled_B)
        total_cycle_loss = cycle_loss_L1 + LAMBDA_SSIM * cycle_loss_SSIM

        # Identity
        id_loss_A = identity_loss(real_A, same_A)
        id_loss_B = identity_loss(real_B, same_B)

        # Total generator losses
        total_G_loss = LAMBDA_ADV * G_loss_adv + LAMBDA_CYCLE * total_cycle_loss + LAMBDA_ID * id_loss_B
        total_F_loss = LAMBDA_ADV * F_loss_adv + LAMBDA_CYCLE * total_cycle_loss + LAMBDA_ID * id_loss_A

        # Discriminator losses
        d_A_loss = discriminator_loss(disc_real_A, disc_fake_A)
        d_B_loss = discriminator_loss(disc_real_B, disc_fake_B)

    # Apply grads
    gradients_G   = tape.gradient(total_G_loss, G.trainable_variables)
    gradients_F   = tape.gradient(total_F_loss, F.trainable_variables)
    gradients_d_A = tape.gradient(d_A_loss, D_A.trainable_variables)
    gradients_d_B = tape.gradient(d_B_loss, D_B.trainable_variables)

    g_optimizer.apply_gradients(zip(gradients_G,   G.trainable_variables))
    f_optimizer.apply_gradients(zip(gradients_F,   F.trainable_variables))
    d_A_optimizer.apply_gradients(zip(gradients_d_A, D_A.trainable_variables))
    d_B_optimizer.apply_gradients(zip(gradients_d_B, D_B.trainable_variables))

    return {
        "G_loss": total_G_loss,
        "F_loss": total_F_loss,
        "d_A_loss": d_A_loss,
        "d_B_loss": d_B_loss,
    }

# ----------------------------------------------------------------------
# Main training loop
# ----------------------------------------------------------------------
def main():
    EPOCHS = 500
    total_batches = len(train_A_paths) // BATCH_SIZE  # for tqdm display only

    for epoch in range(latest_epoch, EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        epoch_G_loss = 0.0
        epoch_F_loss = 0.0
        epoch_d_A_loss = 0.0
        epoch_d_B_loss = 0.0
        num_batches = 0

        for real_A, real_B in tqdm(
            tf.data.Dataset.zip((dataset_A, dataset_B)),
            total=total_batches,
            desc="Training batches",
        ):
            losses = train_step(real_A, real_B)
            epoch_G_loss += float(losses["G_loss"])
            epoch_F_loss += float(losses["F_loss"])
            epoch_d_A_loss += float(losses["d_A_loss"])
            epoch_d_B_loss += float(losses["d_B_loss"])
            num_batches += 1

        avg_G_loss  = epoch_G_loss / num_batches
        avg_F_loss  = epoch_F_loss / num_batches
        avg_d_A_loss = epoch_d_A_loss / num_batches
        avg_d_B_loss = epoch_d_B_loss / num_batches

        epoch_list.append(epoch + 1)
        G_loss_list.append(avg_G_loss)
        F_loss_list.append(avg_F_loss)
        d_A_loss_list.append(avg_d_A_loss)
        d_B_loss_list.append(avg_d_B_loss)

        print(
            f"  Epoch {epoch + 1}: "
            f"G_loss={avg_G_loss:.4f}, "
            f"F_loss={avg_F_loss:.4f}, "
            f"d_A_loss={avg_d_A_loss:.4f}, "
            f"d_B_loss={avg_d_B_loss:.4f}"
        )

        # Save full models every 5 epochs
        if (epoch + 1) % 5 == 0:
            G.save(os.path.join(save_dir, f"G_generator_epoch_{epoch + 1}.h5"))
            F.save(os.path.join(save_dir, f"F_generator_epoch_{epoch + 1}.h5"))
            D_A.save(os.path.join(save_dir, f"D_A_epoch_{epoch + 1}.h5"))
            D_B.save(os.path.join(save_dir, f"D_B_epoch_{epoch + 1}.h5"))

    # Plot losses
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_list, G_loss_list, label="G_loss")
    plt.plot(epoch_list, F_loss_list, label="F_loss")
    plt.plot(epoch_list, d_A_loss_list, label="d_A_loss")
    plt.plot(epoch_list, d_B_loss_list, label="d_B_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "loss_curves.png"))
    plt.show()

if __name__ == "__main__":
    main()
