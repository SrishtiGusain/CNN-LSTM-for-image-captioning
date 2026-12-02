import os
import torch, torch.nn as nn
import streamlit as st
from torchvision import models
from PIL import Image

from model import Captioner, greedy, beam_search

CKPT_PATH = "caption_model.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="Image Captioning", page_icon="🖼️", layout="centered")


# ---------- Load models once (cached across reruns) ----------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    ckpt = torch.load(CKPT_PATH, map_location=device)

    decoder = Captioner(**ckpt["config"]).to(device)
    decoder.load_state_dict(ckpt["state_dict"])
    decoder.eval()

    # Same CNN + preprocessing as Phase 1
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    cnn = models.resnet50(weights=weights)
    cnn.fc = nn.Identity()
    cnn = cnn.to(device).eval()

    return decoder, cnn, weights.transforms(), ckpt["idx2word"], ckpt["max_len"]


@torch.no_grad()
def make_caption(image, decoder, cnn, preprocess, idx2word, max_len, method, k):
    feat = cnn(preprocess(image).unsqueeze(0).to(device))[0]        # (2048,)
    if method == "Greedy":
        return greedy(decoder, feat, idx2word, max_len)
    return beam_search(decoder, feat, idx2word, max_len, k)


# ---------- UI ----------
st.title("🖼️ Image Captioning")
st.caption("CNN (ResNet50) + LSTM trained on Flickr8k")

if not os.path.exists(CKPT_PATH):
    st.error(f"`{CKPT_PATH}` not found. Put the trained checkpoint in this folder "
             "(created in Phase 2) and restart the app.")
    st.stop()

decoder, cnn, preprocess, idx2word, max_len = load_models()

with st.sidebar:
    st.header("Settings")
    method = st.radio("Decoding method", ["Beam search", "Greedy"])
    k = st.slider("Beam width", 2, 10, 3, disabled=(method == "Greedy"))
    st.markdown("---")
    st.write(f"Running on: **{device.upper()}**")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("Could not read this file as an image. Please try another one.")
        st.stop()

    st.image(image, use_container_width=True)

    with st.spinner("Generating caption..."):
        caption = make_caption(image, decoder, cnn, preprocess, idx2word, max_len, method, k)

    if caption.strip():
        st.success(caption.capitalize() + ".")
    else:
        st.warning("The model did not produce a caption for this image. Try another image.")

    if st.checkbox("Compare both methods"):
        c1, c2 = st.columns(2)
        c1.markdown("**Greedy**")
        c1.write(make_caption(image, decoder, cnn, preprocess, idx2word, max_len, "Greedy", k))
        c2.markdown(f"**Beam search (k={k})**")
        c2.write(make_caption(image, decoder, cnn, preprocess, idx2word, max_len, "Beam search", k))
else:
    st.info("Upload a JPG or PNG image to get a caption.")