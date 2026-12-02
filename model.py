import torch, torch.nn as nn

PAD, START, END, UNK = 0, 1, 2, 3

class Captioner(nn.Module):
    def __init__(self, vocab_size, feat_dim=2048, emb=256, hid=512, drop=0.4):
        super().__init__()
        self.img_proj = nn.Linear(feat_dim, hid)
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(hid, vocab_size)

    def init_state(self, feats):
        h = torch.tanh(self.img_proj(self.drop(feats))).unsqueeze(0)   # (1, B, hid)
        return h, torch.zeros_like(h)

    def forward(self, feats, inp):                  # training (teacher forcing)
        out, _ = self.lstm(self.drop(self.embed(inp)), self.init_state(feats))
        return self.fc(self.drop(out))

    def step(self, tok, state):                     # one step for inference
        out, state = self.lstm(self.embed(tok), state)
        return self.fc(out), state


def _decode(ids, idx2word):
    words = []
    for i in ids:
        if i == END: break
        if i in (START, PAD, UNK): continue
        words.append(idx2word[i])
    return " ".join(words)


@torch.no_grad()
def greedy(model, feat, idx2word, max_len=36):
    model.eval()
    state = model.init_state(feat.unsqueeze(0))
    tok = torch.tensor([[START]], device=feat.device)
    ids = []
    for _ in range(max_len):
        logits, state = model.step(tok, state)
        nxt = int(logits[0, -1].argmax())
        ids.append(nxt)
        if nxt == END: break
        tok = torch.tensor([[nxt]], device=feat.device)
    return _decode(ids, idx2word)


@torch.no_grad()
def beam_search(model, feat, idx2word, max_len=36, k=3):
    model.eval()
    state = model.init_state(feat.unsqueeze(0))
    beams, done = [(0.0, [START], state)], []
    for _ in range(max_len):
        cand = []
        for score, seq, st in beams:
            tok = torch.tensor([[seq[-1]]], device=feat.device)
            logits, new_st = model.step(tok, st)
            logp = torch.log_softmax(logits[0, -1], -1)
            top = logp.topk(k)
            for lp, i in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((score + lp, seq + [i], new_st))
        cand.sort(key=lambda c: c[0], reverse=True)
        beams = []
        for c in cand[:k]:
            (done if c[1][-1] == END else beams).append(c)
        if not beams: break
    pool = done or beams
    best = max(pool, key=lambda c: c[0] / len(c[1]))     # length-normalised
    return _decode(best[1], idx2word)
