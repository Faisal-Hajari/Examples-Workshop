import torch
from PIL import Image
import open_clip
import numpy as np
import os
import pickle

MODEL_NAME = "ViT-SO400M-14-SigLIP-384"
PRETRAINED = "webli"


class EmbeddingBackend:
    def __init__(self, device="cuda"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
        self.model.to(device)
        self.model.eval()

    def embed_image(self, image_path):
        image = self.preprocess(Image.open(image_path)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_features = self.model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().squeeze()

    def embed_text(self, text):
        text_tokens = self.tokenizer([text]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().squeeze()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

class ImageSearch: 
    def __init__(self, backend:EmbeddingBackend, cache_path:str):
        self.backend = backend
        self.cache_path = cache_path
        self.cache = {}
        self.load_cache()
    
    def load_cache(self):
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "rb") as f:
                self.cache = pickle.load(f)

    def index_image(self, images:list[str]):
        for image_path in images:
            image_features = self.backend.embed_image(image_path)
            self.cache[image_path] = image_features
        self.save_cache()
    
    def save_cache(self):
        with open(self.cache_path, "wb") as f:
            pickle.dump(self.cache, f)
    
    def search_text(self, query:str, k:int=10):
        query_features = self.backend.embed_text(query)
        similarities = []
        for image_path, image_features in self.cache.items():
            similarity = cosine_similarity(image_features, query_features)
            similarities.append((image_path, similarity))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]

    def search_image(self, image_path:str, k:int=10):
        query_features = self.backend.embed_image(image_path)
        similarities = []
        for cached_path, cached_features in self.cache.items():
            similarity = cosine_similarity(cached_features, query_features)
            similarities.append((cached_path, similarity))
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]


if __name__ == "__main__":
    backend = EmbeddingBackend()
    image_path = "image.png"
    text = "cat with sunglasses"
    text2 = "dog in the park"
    image_features = backend.embed_image(image_path)
    text_features = backend.embed_text(text)
    text2_features = backend.embed_text(text2)
    similarity = cosine_similarity(image_features, text_features)
    similarity2 = cosine_similarity(image_features, text2_features)
    print(similarity)
    print(similarity2)
