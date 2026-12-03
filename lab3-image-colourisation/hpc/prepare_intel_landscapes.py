import argparse
import shutil
from pathlib import Path

CLASSES = ["forest", "glacier", "mountain", "sea"]
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "intel_landscapes"


parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
args = parser.parse_args()

source_folders = [
    args.source / "seg_train" / "seg_train",
    args.source / "seg_test" / "seg_test",
]

if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

for class_name in CLASSES:
    output_class_dir = OUTPUT_DIR / class_name
    output_class_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0
    for source_folder in source_folders:
        input_class_dir = source_folder / class_name
        for image_path in sorted(input_class_dir.glob("*.jpg")):
            output_path = output_class_dir / f"{class_name}_{image_count:05d}.jpg"
            shutil.copy2(image_path, output_path)
            image_count += 1

    print(f"{class_name}: {image_count} images")

print(f"Prepared dataset: {OUTPUT_DIR}")
