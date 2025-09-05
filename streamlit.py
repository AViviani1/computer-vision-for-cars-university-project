import streamlit as st
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from utils import UNet, UNetNoSkip, DoubleConv, idx_to_RGB, preprocess_image, get_prediction, streamlit_app, print_legend


# Set page config
st.set_page_config(page_title="Image Segmentation App", layout="wide")

# Title
st.title("Image Segmentation Application")

# Create class dictionaries
class_colors = {}
color_to_idx = {}
with open('class_dict.csv', 'r') as f:
    next(f)  # Skip header
    for line in f:
        name, r, g, b = line.strip().split(',')
        class_colors[name] = [int(r), int(g), int(b)]
        color_to_idx[tuple([int(r), int(g), int(b)])] = len(class_colors)-1

idx_to_color = {v: k for k, v in color_to_idx.items()}

# Legend for the segmentation mask
legend_elements = [
    Patch(color=np.array(v) / 255, label=k) for k, v in class_colors.items()
]


@st.cache_resource
def load_models():
    UNet_model = UNet(in_channels=3, out_channels=32)
    UNet_model = torch.load("UNet_cpu.pt", weights_only=False)
    UNet_model.eval()

    UNetNoSkip_model = UNetNoSkip(in_channels=3, out_channels=32) 
    UNetNoSkip_model = torch.load("UNetNoSkip_cpu.pt", weights_only=False)
    UNetNoSkip_model.eval()
    return UNet_model, UNetNoSkip_model


device = torch.device("cpu")


def main():
    # Load model
    UNet_model, UNetNoSkip_model = load_models()

    # Choose model
    model_choice = st.radio("Choose a model", ["U-Net", "U-Net without Skip Connections", "Both"])
    st.write("You selected:", model_choice)
    
    
    # File uploader
    uploaded_file = st.file_uploader("Load an image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        
        if model_choice == "U-Net":
            streamlit_app(image, UNet_model, idx_to_color)
        elif model_choice == "U-Net without Skip Connections":
            streamlit_app(image, UNetNoSkip_model, idx_to_color)
        elif model_choice == "Both":
            col1, col2 = st.columns(2)
            with col1:
                col1.subheader("U-Net")
                streamlit_app(image, UNet_model, idx_to_color)
            with col2:
                col2.subheader("U-Net without Skip Connections")
                streamlit_app(image, UNetNoSkip_model, idx_to_color)

        # Legend for the segmentation mask
        print_legend(class_colors)


if __name__ == "__main__":
    main()
