import os, re, random, pickle, argparse
from collections import Counter

import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image

PAD, START, END, UNK = 0, 1, 2, 3
MAX_LEN = 36                                      # tokens incl. <start>/<end>


class ImgDS(Dataset):
    def __init__(self, img_dir, ids, preprocess):
        self.img_dir, self.ids, self.pre = img_dir, ids, preprocess

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.img_dir, self.ids[i])).convert("RGB")
        return self.pre(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=None,
                    help="folder containing Images/ and captions.txt (skips the Kaggle download)")
    ap.add_argument("--out", default="data", help="output folder (replaces the Google Drive folder)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    # ---------- Setup ----------
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ---------- Download / locate Flickr8k ----------
    if a.data_dir:
        path = a.data_dir
    else:
        import kagglehub
        path = kagglehub.dataset_download("adityajn105/flickr8k")
    IMG_DIR = os.path.join(path, "Images")
    CAP_FILE = os.path.join(path, "captions.txt")
    print(os.listdir(path), len(os.listdir(IMG_DIR)), "images")

    # ---------- Clean captions, split, vocabulary ----------
    df = pd.read_csv(CAP_FILE)                    # columns: image, caption

    def clean(t):
        t = re.sub(r"[^a-z ]", "", t.lower())
        return re.sub(r"\s+", " ", t).strip()

    df["caption"] = df["caption"].apply(clean)
    captions = df.groupby("image")["caption"].apply(list).to_dict()
    image_ids = sorted(captions)

    random.shuffle(image_ids)
    n = len(image_ids)
    train_ids = image_ids[:int(.8 * n)]
    val_ids = image_ids[int(.8 * n):int(.9 * n)]
    test_ids = image_ids[int(.9 * n):]

    # Vocabulary (built from training captions only)
    counter = Counter(w for i in train_ids for c in captions[i] for w in c.split())
    words = [w for w, c in counter.items() if c >= 5]
    idx2word = {PAD: "<pad>", START: "<start>", END: "<end>", UNK: "<unk>"}
    for w in words:
        idx2word[len(idx2word)] = w
    word2idx = {w: i for i, w in idx2word.items()}

    print("Vocab size:", len(word2idx),
          "| train/val/test:", len(train_ids), len(val_ids), len(test_ids))

    # ---------- ResNet50 feature extraction ----------
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    cnn = models.resnet50(weights=weights)
    cnn.fc = nn.Identity()                        # output: 2048-d vector
    cnn = cnn.to(device).eval()
    preprocess = weights.transforms()             # resize 232 -> crop 224 -> normalize

    loader = DataLoader(ImgDS(IMG_DIR, image_ids, preprocess),
                        batch_size=64, num_workers=a.workers)
    feats = []
    with torch.no_grad():
        for b, x in enumerate(loader, 1):
            feats.append(cnn(x.to(device)).cpu())
            if b % 20 == 0:
                print(f"  extracted {min(b * 64, len(image_ids))}/{len(image_ids)}")
    feats = torch.cat(feats).half()               # (8091, 2048)
    features = {img: feats[i] for i, img in enumerate(image_ids)}
    print(feats.shape)

    # ---------- Save ----------
    torch.save(features, os.path.join(OUT, "features.pt"))
    with open(os.path.join(OUT, "data.pkl"), "wb") as f:
        pickle.dump(dict(captions=captions, train_ids=train_ids, val_ids=val_ids,
                         test_ids=test_ids, word2idx=word2idx, idx2word=idx2word,
                         max_len=MAX_LEN), f)
    print(f"Saved features.pt and data.pkl to ./{OUT}/")


if __name__ == "__main__":                        # required on Windows for DataLoader workers
    main()