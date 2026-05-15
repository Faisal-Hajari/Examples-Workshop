import os

from PIL import Image

IMAGE_DIR = "images"
OUTPUT_DIR = "images_cropped"
OUTPUT_SIZE = (384, 384)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

CROP_LABELS = ("tl", "tr", "bl", "br")


def collect_images(directory: str) -> list[str]:
    paths = []
    for root, _, files in os.walk(directory):
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.join(root, name))
    return sorted(paths)


def four_crops(image: Image.Image) -> list[Image.Image]:
    w, h = image.size
    mid_x, mid_y = w // 2, h // 2
    boxes = [
        (0, 0, mid_x, mid_y),
        (mid_x, 0, w, mid_y),
        (0, mid_y, mid_x, h),
        (mid_x, mid_y, w, h),
    ]
    return [image.crop(box) for box in boxes]


def process_image(path: str, output_dir: str) -> int:
    image = Image.open(path).convert("RGB")
    stem = os.path.splitext(os.path.basename(path))[0]
    saved = 0

    for label, crop in zip(CROP_LABELS, four_crops(image)):
        resized = crop.resize(OUTPUT_SIZE, Image.Resampling.LANCZOS)
        out_path = os.path.join(output_dir, f"{stem}_{label}.jpg")
        resized.save(out_path, quality=95)
        print(f"Saved {out_path}")
        saved += 1

    return saved


if __name__ == "__main__":
    if not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image_paths = collect_images(IMAGE_DIR)
    if not image_paths:
        raise ValueError(f"No images found in {IMAGE_DIR}")

    total = 0
    for path in image_paths:
        total += process_image(path, OUTPUT_DIR)

    print(f"Done. Wrote {total} crops ({len(image_paths)} images x 4) to {OUTPUT_DIR}/")
