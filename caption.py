"""Phase 3: caption an image with the trained model.

Usage:
    python caption.py image.jpg
    python caption.py image.jpg --method greedy
    python caption.py image.jpg --beam 5
"""
import argparse
import torch
from PIL import Image

from model import Captioner, greedy, beam_search, build_cnn

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Trained decoder
ckpt = torch.load("caption_model.pt", map_location=device)
model = Captioner(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()
idx2word, max_len = ckpt["idx2word"], ckpt["max_len"]

# 2. Same ResNet50 and preprocessing as prepare.py
cnn, preprocess = build_cnn(device)


@torch.no_grad()
def caption_image(path, method="beam", k=3):
    img = Image.open(path).convert("RGB")
    feat = cnn(preprocess(img).unsqueeze(0).to(device))[0]          # (2048,)
    if method == "greedy":
        return greedy(model, feat, idx2word, max_len)
    return beam_search(model, feat, idx2word, max_len, k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to an image")
    ap.add_argument("--method", choices=["greedy", "beam"], default="beam")
    ap.add_argument("--beam", type=int, default=3)
    a = ap.parse_args()

    print("Caption:", caption_image(a.image, a.method, a.beam))
