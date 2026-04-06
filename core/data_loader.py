import json
from pathlib import Path
import torch

class DataLoader:
    def __init__(self):
        self.root_dir = Path(__file__).resolve().parents[1]
        self.json_path = self.root_dir / "examples" / "jewellery_products_subset.json"
        self.embeddings_path = self.root_dir/ "catalog_embeddings.pt"

    def get_json_path(self) -> Path:
        return self.json_path

    def load_json(self) -> list:
        with open(self.json_path, "r") as f:
            data = json.load(f)
        print("data loaded successfully | length:",len(data))
        return data 
    
    def load_embeddings(self):
        embeddings = torch.load(self.embeddings_path)
        return embeddings
        

    
