"""Small web demo: upload a photo and see what the model thinks."""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from data import CLASSES
from images import to_tensor
from train import build_model, predict

MODEL_PATH = Path(__file__).parents[1] / "models" / "resnet18_chicken.pt"


@st.cache_resource
def load_model() -> torch.nn.Module:
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return model


st.title("Chicken disease classifier")
st.write("Upload a photo of chicken droppings. The model picks the most likely of four classes.")
upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
if upload:
    image = Image.open(upload)
    probabilities = predict(load_model(), to_tensor(image).unsqueeze(0), "cpu")[0]
    left, right = st.columns(2)
    left.image(image)
    best = int(probabilities.argmax())
    right.metric("Most likely", CLASSES[best], f"{probabilities[best]:.0%} model score", delta_color="off")
    right.bar_chart(dict(zip(CLASSES, probabilities.tolist())), horizontal=True)
st.caption("A learning project, not a diagnosis. Ask a vet if your animals are ill.")
