# CNN-LSTM-for-image-captioning
Image captioning in PyTorch: a frozen ResNet50 encoder and an LSTM decoder with beam search, trained on Flickr8k and evaluated with BLEU.

# Image Captioning with CNN (ResNet50) + LSTM in PyTorch

A system that looks at a photo and writes a sentence describing it. A pretrained **ResNet50**
turns each image into a feature vector, and an **LSTM** decoder generates the caption word by word.
It is trained on the **Flickr8k** dataset (8,091 images, 5 captions each).

The project has three phases, one script each:

| Phase | Script | What it does |
|---|---|---|
| 1. Data + features | `prepare.py` | Downloads Flickr8k, cleans captions, splits the data, builds the vocabulary, extracts ResNet50 features |
| 2. Training | `train.py` | Trains the LSTM decoder, saves the best checkpoint, evaluates with BLEU |
| 3. Inference | `caption.py` | Loads the checkpoint and captions any image |

`model.py` holds the model and caption-generation code shared by all three scripts.

---

## How it works

```
Phase 1 (once)                                   Phase 2
Image ──► ResNet50 (frozen) ──► 2048-d vector ──► Linear + tanh ──► LSTM initial state
                                                                         │
Caption ──► clean ──► word IDs ──► Embedding ──► LSTM ──► Linear ──► next-word scores
```

- **Encoder:** ResNet50 (ImageNet weights) with its final classification layer removed, giving a 2048-d vector per image. It is frozen and run only once, so training is fast.
- **Decoder:** the image vector initializes the LSTM hidden state. The LSTM then predicts one word at a time, from `<start>` until `<end>`.
- **Training:** teacher forcing, cross-entropy loss (padding ignored), Adam optimizer, dropout, gradient clipping, learning-rate scheduling and early stopping.
- **Decoding:** greedy search or beam search (with length normalization).
- **Evaluation:** BLEU-1 to BLEU-4 against the 5 human captions per image.

---

## Project structure

```
resnet_image_captioning/
├── README.md
├── requirements.txt
├── model.py             # Captioner model, build_cnn(), greedy and beam search
├── prepare.py           # Phase 1
├── train.py             # Phase 2
├── caption.py           # Phase 3
├── data/                # created by prepare.py
│   ├── features.pt      #   ResNet50 features for all images
│   └── data.pkl         #   captions, train/val/test splits, vocabulary
├── caption_model.pt     # created by train.py (best checkpoint)
└── loss_curve.png       # created by train.py
```

---

## Requirements

- Python 3.9 or newer
- A GPU is optional. It speeds up Phases 1 and 2, but everything also runs on CPU.

Install (Windows PowerShell shown; use `source venv/bin/activate` on macOS/Linux):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` contains: `torch`, `torchvision`, `pillow`, `pandas`, `numpy`, `nltk`, `matplotlib`, `kagglehub`.

> With an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org first, then the rest.

---

## Dataset

**Flickr8k** has 8,091 images and a `captions.txt` file with 5 captions per image.

- `prepare.py` downloads it automatically through `kagglehub` (Kaggle dataset `adityajn105/flickr8k`). This may need Kaggle credentials (`~/.kaggle/kaggle.json`, or the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables).
- Or download it manually from Kaggle, unzip it, and pass the folder with `--data_dir`. The folder must contain `Images/` and `captions.txt`.

The split is done **by image** (80% train, 10% validation, 10% test), so the 5 captions of one picture never end up in different splits. The vocabulary is built from training captions only; words appearing fewer than 5 times are dropped.

---

## Usage

### Phase 1: prepare the data (run once)

```powershell
python prepare.py
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data_dir PATH` | none | Use a manually downloaded dataset instead of the Kaggle download |
| `--out FOLDER` | `data` | Where to save `features.pt` and `data.pkl` |
| `--workers N` | `2` | DataLoader workers. Use `0` if you get multiprocessing errors on Windows |
| `--seed N` | `42` | Random seed for the split |

### Phase 2: train and evaluate

```powershell
python train.py
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--data FOLDER` | `data` | Folder with the Phase 1 output |
| `--out FILE` | `caption_model.pt` | Where to save the best checkpoint |
| `--epochs N` | `30` | Maximum epochs |
| `--batch N` | `128` | Batch size |
| `--lr X` | `1e-3` | Learning rate |
| `--patience N` | `4` | Stop after N epochs without validation improvement |
| `--bleu_n N` | `300` | Number of test images used for BLEU (`810` = full test set) |

Training saves the checkpoint with the lowest validation loss, writes `loss_curve.png`, then prints BLEU-1 to BLEU-4 and three sample captions.

### Phase 3: caption an image

```powershell
python caption.py image.jpg
python caption.py image.jpg --method greedy
python caption.py image.jpg --beam 5
```

---

## Evaluation

Image captioning has no single "accuracy", because many different sentences can describe one image correctly. Quality is measured by comparing the generated caption with the human captions:

- **BLEU-1:** word overlap
- **BLEU-4:** 4-word phrase overlap

For this setup (frozen ResNet50 and a plain LSTM on Flickr8k), typical values are roughly BLEU-1 of 0.55 to 0.62 and BLEU-4 of 0.15 to 0.22. Your own numbers will vary with the random split and training length.

---

## Configuration

| Setting | Default | Where |
|---|---|---|
| Embedding size | 256 | `cfg` in `train.py` |
| LSTM hidden size | 512 | `cfg` in `train.py` |
| Dropout | 0.4 | `cfg` in `train.py` |
| Feature size | 2048 | `cfg` in `train.py` (`FEAT_DIM` in `model.py`) |
| Minimum word frequency | 5 | `prepare.py` |
| Maximum caption length | 36 tokens | `MAX_LEN` in `prepare.py` |
| Beam width | 3 | `--beam` in `caption.py` |

---

## Important notes

- **Preprocessing must match.** `prepare.py` and `caption.py` both build the CNN with `build_cnn()` from `model.py` (ResNet50, `IMAGENET1K_V2` weights and their bundled transforms). If you change the CNN, change it in `build_cnn()` and update the feature size, then rerun Phases 1 and 2.
- **Everything needed for inference is inside `caption_model.pt`:** weights, model settings, vocabulary and maximum length. You only need `model.py` beside it.
- **Don't mix files from different CNNs.** A `features.pt` or `caption_model.pt` made with another CNN (for example VGG16, 4096-d) will not load here. Keep each version in its own folder.
- **The first run downloads the ResNet50 weights** (about 100 MB), which are cached afterwards.
- **Speed:** without a GPU, `prepare.py` takes roughly 10 to 25 minutes (one time). `train.py` works on pre-extracted features, so it takes a few minutes per run.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'model'` | `model.py` must be in the same folder as the script. Check the file name is exactly `model.py` (not `model.py.txt` or `model (1).py`) and run the command from that folder. |
| Yellow underline under `import matplotlib` or `from nltk...` in VS Code | The package is missing from the selected interpreter. Run `python -m pip install matplotlib nltk`, then choose the right interpreter with `Ctrl+Shift+P` → **Python: Select Interpreter**. |
| `FileNotFoundError: data/features.pt` | Run `prepare.py` first, from the same folder. |
| `FileNotFoundError: caption_model.pt` | Run `train.py` first, or copy the checkpoint into this folder. |
| Kaggle download fails | Set up Kaggle credentials, or download Flickr8k manually and use `--data_dir`. |
| DataLoader or multiprocessing error on Windows | Run `python prepare.py --workers 0`. |
| Size mismatch when loading a checkpoint | The checkpoint was trained with a different CNN or feature size. Retrain with matching files. |
| Poor captions for some images | The model only knows Flickr8k content (mostly people, dogs and outdoor scenes). |

---

## Possible improvements

- Add **attention** over spatial CNN features (Show, Attend and Tell)
- Use **GloVe** pretrained word embeddings
- Train on a larger dataset (Flickr30k, MS-COCO)
- Fine-tune the top CNN layers
- Try a stronger encoder (CLIP, Vision Transformer)
- Add a Streamlit interface and text-to-speech (gTTS)

---

## Acknowledgements

- Dataset: Flickr8k (Hodosh, Young and Hockenmaier, 2013)
- Pretrained CNN: ResNet50 from `torchvision`
  
