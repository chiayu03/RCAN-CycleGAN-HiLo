"""
Prediction and evaluation script for the RCAN-CycleGAN HiLo model.

This script:
- Loads a trained generator G (wide-field → HiLo).
- Runs inference on validation/test images and saves predicted .tif images.
- Computes SSIM and PSNR between prediction and ground truth.
- Computes baseline SSIM and PSNR between input wide-field images and ground truth.
- Writes per-image metrics and overall averages to a CSV file.

Directories (edit these paths before running):
- input_folder: wide-field input images
- gt_folder: HiLo ground-truth images
- output_folder: directory for predictions and the CSV log.

Author: Chia-Yu (Amanda) Lin
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import csv

IMG_SIZE = (256, 256)

def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    return img

def main():
    # ======= EDIT THESE PATHS FOR YOUR ENVIRONMENT =======
    input_folder = "/path/to/ValTestA"   # wide-field input
    gt_folder = "/path/to/ValTestB"      # HiLo ground truth
    output_folder = "./Predictions"
    model_path = "./Results/G_generator_epoch_450.h5"
    # =====================================================

    csv_path = os.path.join(output_folder, "ssim_psnr_SSIM.csv")

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not os.path.exists(model_path):
        raise ValueError("Model file not found: " + model_path)

    G = tf.keras.models.load_model(model_path)
    print("Loaded Generator model from:", model_path)

    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".tif")]
    print(f"Found {len(image_files)} images in {input_folder}")

    total_ssim = 0.0
    total_psnr = 0.0
    total_ssim_base = 0.0
    total_psnr_base = 0.0
    count = 0

    with open(csv_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Filename", "SSIM", "PSNR", "SSIM_baseline", "PSNR_baseline"])

        for fname in tqdm(image_files, desc="Processing images"):
            input_path = os.path.join(input_folder, fname)

            # Adjust this mapping rule to your own naming convention
            gt_name = fname.replace("UniC", "HiLoC")
            gt_path = os.path.join(gt_folder, gt_name)

            if not os.path.exists(gt_path):
                print(f"Ground truth not found for: {gt_name}")
                continue

            input_img = load_image(input_path)
            gt_img = load_image(gt_path)

            input_tensor = np.expand_dims(np.expand_dims(input_img, axis=0), axis=-1)
            pred = G.predict(input_tensor)
            pred_img = pred.squeeze()

            pred_uint8 = (pred_img * 255).astype(np.uint8)
            pred_save_path = os.path.join(output_folder, fname.replace(".tif", "_pred.tif"))
            cv2.imwrite(pred_save_path, pred_uint8)

            gt_uint8 = (gt_img * 255).astype(np.uint8)
            in_uint8 = (input_img * 255).astype(np.uint8)

            ssim_val = ssim(gt_uint8, pred_uint8, data_range=255)
            psnr_val = psnr(gt_uint8, pred_uint8, data_range=255)

            ssim_base = ssim(gt_uint8, in_uint8, data_range=255)
            psnr_base = psnr(gt_uint8, in_uint8, data_range=255)

            writer.writerow([fname, ssim_val, psnr_val, ssim_base, psnr_base])

            total_ssim += ssim_val
            total_psnr += psnr_val
            total_ssim_base += ssim_base
            total_psnr_base += psnr_base
            count += 1

        avg_ssim = total_ssim / count if count > 0 else 0.0
        avg_psnr = total_psnr / count if count > 0 else 0.0
        avg_ssim_base = total_ssim_base / count if count > 0 else 0.0
        avg_psnr_base = total_psnr_base / count if count > 0 else 0.0

        writer.writerow([])
        writer.writerow(["Average", avg_ssim, avg_psnr])
        writer.writerow(["Average_baseline", avg_ssim_base, avg_psnr_base])

    print("All predictions and SSIM/PSNR results:", output_folder)
    print("SSIM/PSNR CSV result:", csv_path)
    print(f"Average SSIM: {avg_ssim:.4f}, Average PSNR: {avg_psnr:.2f} dB")
    print(f"Average Baseline (input vs GT) — SSIM: {avg_ssim_base:.4f}, PSNR: {avg_psnr_base:.2f} dB")

if __name__ == "__main__":
    main()
