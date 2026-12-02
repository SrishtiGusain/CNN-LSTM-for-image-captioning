import os, pickle, random, argparse

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import matplotlib
matplotlib.use("Agg")                         # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from model import Captioner, greedy, beam_search, PAD, START, END, UNK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with features.pt and data.pkl")
    ap.add_argument("--out", default="caption_model.pt", help="where to save the best checkpoint")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--bleu_n", type=int, default=300, help="number of test images used for BLEU")
    a = ap.parse_args()

    SEED = 42
    random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    # ---------- Load the Phase 1 outputs (replaces the variables Colab kept in memory) ----------
    features = torch.load(os.path.join(a.data, "features.pt"))
    d = pickle.load(open(os.path.join(a.data, "data.pkl"), "rb"))
    captions, word2idx, idx2word, MAX_LEN = d["captions"], d["word2idx"], d["idx2word"], d["max_len"]
    train_ids, val_ids, test_ids = d["train_ids"], d["val_ids"], d["test_ids"]

    # ---------- Datasets and DataLoaders ----------
    def encode(c):
        ids = [word2idx.get(w, UNK) for w in c.split()][:MAX_LEN - 2]
        return [START] + ids + [END]

    class CapDS(Dataset):
        def __init__(self, ids):
            self.items = [(i, encode(c)) for i in ids for c in captions[i]]
        def __len__(self): return len(self.items)
        def __getitem__(self, k):
            img, seq = self.items[k]
            return features[img].float(), torch.tensor(seq)

    def collate(batch):
        f = torch.stack([b[0] for b in batch])
        s = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=PAD)
        return f, s

    train_dl = DataLoader(CapDS(train_ids), batch_size=a.batch, shuffle=True,  collate_fn=collate)
    val_dl   = DataLoader(CapDS(val_ids),   batch_size=a.batch, shuffle=False, collate_fn=collate)
    print(len(train_dl), "train batches")

    # ---------- Model ----------
    cfg = dict(vocab_size=len(word2idx), feat_dim=2048, emb=256, hid=512, drop=0.4)
    model = Captioner(**cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    def run_epoch(dl, train):
        model.train(train)
        total = 0
        with torch.set_grad_enabled(train):
            for f, s in dl:
                f, s = f.to(device), s.to(device)
                logits = model(f, s[:, :-1])
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), s[:, 1:].reshape(-1))
                if train:
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                total += loss.item()
        return total / len(dl)

    # ---------- Train ----------
    best, wait, PATIENCE = 1e9, 0, a.patience
    hist = {"train": [], "val": []}
    for ep in range(1, a.epochs + 1):
        tr, va = run_epoch(train_dl, True), run_epoch(val_dl, False)
        sched.step(va)
        hist["train"].append(tr); hist["val"].append(va)
        print(f"Epoch {ep:02d} | train {tr:.3f} | val {va:.3f}")
        if va < best:
            best, wait = va, 0
            torch.save(dict(state_dict=model.state_dict(), config=cfg,
                            word2idx=word2idx, idx2word=idx2word, max_len=MAX_LEN),
                       a.out)
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping"); break

    plt.plot(hist["train"], label="train"); plt.plot(hist["val"], label="val")
    plt.legend(); plt.title("Loss"); plt.savefig("loss_curve.png"); plt.close()
    print("Saved", a.out, "and loss_curve.png")

    # ---------- Evaluate (BLEU) and quick check ----------
    ckpt = torch.load(a.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    refs, hyps = [], []
    for img in test_ids[:a.bleu_n]:
        refs.append([c.split() for c in captions[img]])
        hyps.append(beam_search(model, features[img].float().to(device), idx2word).split())

    sm = SmoothingFunction().method1
    for n, w in enumerate([(1, 0, 0, 0), (.5, .5, 0, 0), (.33, .33, .33, 0), (.25, .25, .25, .25)], 1):
        print(f"BLEU-{n}: {corpus_bleu(refs, hyps, weights=w, smoothing_function=sm):.3f}")

    for img in random.sample(test_ids, 3):
        print(img, "->", greedy(model, features[img].float().to(device), idx2word))


if __name__ == "__main__":
    main()
