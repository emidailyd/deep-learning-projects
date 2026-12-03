"""
Autorius: Emilija Dailydžionytė
LSP numeris: 2312018
Versija: 1.0
Variantas: Intel Natural Scenes kraštovaizdžių rinkinys (forest, glacier, mountain, sea)
"""

# importai, seed nustatymai ir direktorijos
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from model import ColorizationNet

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "intel_landscapes"
MODEL_DIR = BASE_DIR / "models"
PLOT_DIR = BASE_DIR / "plots"
METRICS_DIR = BASE_DIR / "metrics"

MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(exist_ok=True)

SEED = 42
BATCH_SIZE = 16
NUM_WORKERS = 4
IMAGE_SIZE = 256
EPOCHS = 50
TEST_SIZE = 0.2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU available:", torch.cuda.is_available())
print("Using device:", device)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    print("GPU:", torch.cuda.get_device_name(0))


# iš spalvoto vaizdo padaroma grayscale
class ColorizationDataset(Dataset):
    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        rgb_image, _ = self.subset[index]
        grayscale_image = TF.rgb_to_grayscale(
            rgb_image,
            num_output_channels=1,
        )
        return grayscale_image, rgb_image


def stratified_split_indices(targets, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for class_id in np.unique(targets):
        class_indices = np.where(targets == class_id)[0]
        rng.shuffle(class_indices)

        test_count = max(1, min(int(len(class_indices) * test_size), len(class_indices) - 1))
        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


# duomenų paruošimas ir train/test split
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
class_names = full_dataset.classes
targets = np.array(full_dataset.targets)

print(f"Dataset folder: {DATA_DIR}")
print(f"Found classes: {class_names}")
print(f"Total images: {len(full_dataset)}")

unique_classes, counts = np.unique(targets, return_counts=True)
for class_id, count in zip(unique_classes, counts):
    print(f"Class '{class_names[class_id]}' -> {count} images")

train_indices, test_indices = stratified_split_indices(
    targets,
    test_size=TEST_SIZE,
    seed=SEED,
)

train_dataset = ColorizationDataset(Subset(full_dataset, train_indices))
test_dataset = ColorizationDataset(Subset(full_dataset, test_indices))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

print(f"Train images: {len(train_dataset)}")
print(f"Test images: {len(test_dataset)}")


# modelis, nuostolių funkcija ir optimizatorius
model = ColorizationNet().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

trainable_parameters = sum(parameter.numel() for parameter in model.parameters()
                           if parameter.requires_grad)
print(f"Trainable parameters: {trainable_parameters}")


# vienos epochos mokymo funkcija
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for grayscale_images, rgb_images in loader:
        grayscale_images = grayscale_images.to(device)
        rgb_images = rgb_images.to(device)

        optimizer.zero_grad()
        predicted_rgb = model(grayscale_images)
        loss = criterion(predicted_rgb, rgb_images)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * grayscale_images.shape[0]
        total_samples += grayscale_images.shape[0]

    return total_loss / total_samples


# modelio treniravimo ciklas per visas epochas
loss_history = []

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
    loss_history.append(train_loss)
    print(f"Epoch {epoch}/{EPOCHS} | loss={train_loss:.4f}")

model_path = MODEL_DIR / "colorization_model.pth"
torch.save(model.state_dict(), model_path)
print(f"Model saved: {model_path}")


# testavimo prognozės
model.eval()
all_grayscale = []
all_predicted = []
all_original = []

with torch.no_grad():
    for grayscale_images, rgb_images in test_loader:
        predicted_rgb = model(grayscale_images.to(device)).cpu()
        all_grayscale.append(grayscale_images.numpy())
        all_predicted.append(predicted_rgb.numpy())
        all_original.append(rgb_images.numpy())

all_grayscale = np.concatenate(all_grayscale) * 0.5 + 0.5
all_predicted = np.concatenate(all_predicted) * 0.5 + 0.5
all_original = np.concatenate(all_original) * 0.5 + 0.5


# metrikos: PSNR, SSIM, MSE ir MAE
def calculate_colorization_metrics(predicted_images, original_images):
    psnr_values = []
    ssim_values = []
    mse_values = []
    mae_values = []

    for predicted_image, original_image in zip(predicted_images, original_images):
        predicted_image = np.clip(predicted_image.transpose(1, 2, 0), 0, 1)
        original_image = np.clip(original_image.transpose(1, 2, 0), 0, 1)

        psnr_values.append(psnr(
            (original_image * 255).astype(np.uint8),
            (predicted_image * 255).astype(np.uint8),
            data_range=255,
        ))
        ssim_values.append(np.mean([
            ssim(original_image[:, :, channel], predicted_image[:, :, channel], data_range=1.0)
            for channel in range(3)
        ]))
        mse_values.append(np.mean((original_image - predicted_image) ** 2))
        mae_values.append(np.mean(np.abs(original_image - predicted_image)))

    return psnr_values, ssim_values, mse_values, mae_values


psnr_values, ssim_values, mse_values, mae_values = calculate_colorization_metrics(
    all_predicted,
    all_original,
)

metrics_text = (
    "Testavimo aibės metrikos\n"
    f"Dataset: {DATA_DIR}\n"
    f"Classes: {class_names}\n"
    f"Train images: {len(train_dataset)}\n"
    f"Test images: {len(test_dataset)}\n"
    f"PSNR: {np.mean(psnr_values):.4f} +/- {np.std(psnr_values):.4f}\n"
    f"SSIM: {np.mean(ssim_values):.4f} +/- {np.std(ssim_values):.4f}\n"
    f"MSE:  {np.mean(mse_values):.4f} +/- {np.std(mse_values):.4f}\n"
    f"MAE:  {np.mean(mae_values):.4f} +/- {np.std(mae_values):.4f}\n"
)

print()
print(metrics_text)
(METRICS_DIR / "test_metrics.txt").write_text(metrics_text, encoding="utf-8")


# loss grafikas
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.title("Training loss")
plt.grid(True)
plt.savefig(PLOT_DIR / "loss.png", dpi=120)
plt.close()


# keli testavimo pavyzdžiai: įvestis, modelio rezultatas, originalas
sample_count = min(5, len(all_predicted))
fig, axes = plt.subplots(sample_count, 3, figsize=(10, 3.5 * sample_count))
if sample_count == 1:
    axes = np.expand_dims(axes, axis=0)

for sample_index in range(sample_count):
    grayscale_image = np.clip(all_grayscale[sample_index, 0], 0, 1)
    predicted_image = np.clip(all_predicted[sample_index].transpose(1, 2, 0), 0, 1)
    original_image = np.clip(all_original[sample_index].transpose(1, 2, 0), 0, 1)

    axes[sample_index, 0].imshow(grayscale_image, cmap="gray")
    axes[sample_index, 0].set_title("Įvestis (grayscale)")
    axes[sample_index, 0].axis("off")

    axes[sample_index, 1].imshow(predicted_image)
    axes[sample_index, 1].set_title("Modelio rezultatas")
    axes[sample_index, 1].axis("off")

    axes[sample_index, 2].imshow(original_image)
    axes[sample_index, 2].set_title("Originalus RGB")
    axes[sample_index, 2].axis("off")

plt.tight_layout()
plt.savefig(PLOT_DIR / "samples.png", dpi=120)
plt.close()

print(f"Metrics saved to: {METRICS_DIR / 'test_metrics.txt'}")
print(f"Plots saved to: {PLOT_DIR}")
