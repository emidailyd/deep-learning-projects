"""
python3 lab3_predict.py --input data/demo --output data/output
"""

import argparse
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor
from PIL import Image
from torchvision import transforms

from model import ColorizationNet

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "colorization_model.pth"
IMAGE_SIZE = 256
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

gray_transform: Callable[[Image.Image], Tensor] = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def parse_args():
    parser = argparse.ArgumentParser(description="Colorize one image or a folder of images.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Input image file or folder.")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "data" / "output",
                        help="Folder where colorized PNG files will be saved.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH,
                        help="Trained model checkpoint.")
    return parser.parse_args()


def load_model(model_path: Path, device: torch.device) -> ColorizationNet:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    model = ColorizationNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def iter_images(input_path: Path):
    if input_path.is_file():
        yield input_path
        return
    for image_path in sorted(input_path.iterdir()):
        if image_path.suffix.lower() in IMAGE_EXTS:
            yield image_path


def colorize(image_path: Path, model: ColorizationNet, device: torch.device) -> Image.Image:
    image = Image.open(image_path).convert("L")
    tensor: Tensor = gray_transform(image)
    tensor = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor).squeeze(0).cpu()
    output = torch.clamp(output * 0.5 + 0.5, 0, 1)
    output_np = (output.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(output_np)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = load_model(args.model, device)

    image_paths = list(iter_images(args.input))
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {args.input}")

    for image_path in image_paths:
        result = colorize(image_path, model, device)
        output_path = args.output / f"colorized_{image_path.stem}.png"
        result.save(output_path)
        print(f"{image_path} -> {output_path}")


if __name__ == "__main__":
    main()
