import os

import torch

from backend import EmbeddingBackend, ImageSearch

IMAGE_DIR = "images_cropped"
CACHE_PATH = "embeddings_cache_cropped.pkl"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def collect_images(directory: str) -> list[str]:
    paths = []
    for root, _, files in os.walk(directory):
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.abspath(os.path.join(root, name)))
    return sorted(paths)


if __name__ == "__main__":
    if not os.path.isdir(IMAGE_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    image_paths = collect_images(IMAGE_DIR)
    if not image_paths:
        raise ValueError(f"No images found in {IMAGE_DIR}")

    print(f"Device: {DEVICE}")
    print(f"Indexing {len(image_paths)} images from {IMAGE_DIR} -> {CACHE_PATH}")

    backend = EmbeddingBackend(device=DEVICE)
    search = ImageSearch(backend, cache_path=CACHE_PATH)
    search.index_image(image_paths)

    print(f"Done. Cached {len(search.cache)} embeddings.")
