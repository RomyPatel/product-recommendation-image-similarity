from pathlib import Path 
import argparse 
import torch 
import numpy as np

from core.data_loader import DataLoader
from core.model import DINOEmbedder

from sklearn.metrics.pairwise import cosine_similarity


root_dir = Path(__file__).resolve().parent
embeddings_path = root_dir/ "catalog_embeddings.pt"
path = Path(embeddings_path)

MODEL_DINOV3="facebook/dinov3-vits16-pretrain-lvd1689m"
image_embedder = DINOEmbedder(model=MODEL_DINOV3)
data_loader = DataLoader()

if path.exists():
    print("Embeddings found")
    embeddings = torch.load(path)
else:
    print("Creating Embeddings")
    data = data_loader.load_json()
    embeddings = image_embedder.embed_json_data(data)

parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=str, required=True)
parser.add_argument("--url", type=str, required=True)

args = parser.parse_args()
query_product_id, query_img_url = args.pid, args.url
query_img_embd = image_embedder.embed(query_img_url)

similarity_score = []
for db_product_id, db_img_embd in embeddings.items():
    score = []
    if db_product_id != query_product_id:
        for embd in db_img_embd:
            s = cosine_similarity(query_img_embd, embd)
            score.append(s)
        similarity_score.append([db_product_id, np.mean(score)])

similarity_score.sort(key=lambda x: x[1], reverse=True)
print(similarity_score[:3])






