from tqdm import tqdm
from pathlib import Path

import torch 
from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image

class DINOEmbedder:
    def __init__(self, model):
        self.root_dir = Path(__file__).parent
        self.pretrained_model_name = model
        self.processor = AutoImageProcessor.from_pretrained(self.pretrained_model_name)
        self.model = AutoModel.from_pretrained(
            self.pretrained_model_name
        )

    def embed_json_data(self, data) -> None:
        emb_vec={}
        for item in tqdm(data):
            emb_vec[item['product_id']] = []
            for img_url in item["images"]:
                image = load_image(img_url)
                inputs = self.processor(images=image, return_tensors="pt").to(self.model.device)
                with torch.inference_mode():
                    outputs = self.model(**inputs)
                emb_vec[item['product_id']].append(outputs.last_hidden_state[:,0])
        torch.save(emb_vec, self.root_dir/"catalog_embeddings.pt")
        print("Embeddings successfully saved to catalog_embeddings | length:", len(emb_vec))
        return emb_vec

    def embed(self, img_url):
        image = load_image(img_url)
        inputs = self.processor(images=image, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:,0]




