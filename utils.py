import torch
import torch.nn as nn
from torchvision import transforms

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Model definitions

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=32, features=[16, 32, 64, 128]): # out channel 32 classes
        super (UNet, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Down part of UNet
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Up part of UNet
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature*2, feature, kernel_size=2, stride=2,
                )
            )
            self.ups.append(DoubleConv(feature*2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1] # reverse order

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx//2]

            if x.shape != skip_connection.shape:
                x = torch.nn.functional.interpolate(x, size=skip_connection.shape[2:])


            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx+1](concat_skip)

        return self.final_conv(x)


class UNetNoSkip(nn.Module):
    def __init__(self, in_channels=3, out_channels=32, features=[16, 32, 64, 128]):
        super(UNetNoSkip, self).__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Down part of UNet
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Up part of UNet
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature * 2, feature, kernel_size=2, stride=2,
                )
            )
            self.ups.append(DoubleConv(feature, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        for down in self.downs:
            x = down(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)  # Transposed convolution

            # Apply interpolation after the first upsampling layer
            if idx == 0:
                x = torch.nn.functional.interpolate(x, size=(9, 12), mode="bilinear", align_corners=True)

            x = self.ups[idx + 1](x)  # Double convolution

        return self.final_conv(x)



# Functions for image processing and streamlit app

# Helper function to convert index mask to RGB
def idx_to_RGB(mask, idx_to_color):
    h, w = mask.shape
    rgb_image = np.zeros((h, w, 3), dtype=np.uint8)
    for idx, color in idx_to_color.items():
        rgb_image[mask == idx] = color
    return rgb_image

# Resize and convert to tensor
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((72, 96)),
        transforms.ToTensor(),  # Converts PIL image to tensor and normalizes to [0, 1]
    ])
    input_tensor = transform(image)
    return input_tensor.unsqueeze(0)  # Add batch dimension


# Function to get model prediction
device = torch.device("cpu")
def get_prediction(model, input_tensor):
    with torch.no_grad():
        output = model(input_tensor.to(device))  # input_tensor already has a batch dimension
        prediction = output.argmax(dim=1).byte().cpu().numpy()  # Apply argmax along class dimension
    return prediction[0]  # Remove batch dimension for visualization


# Functions for the Streamlit app
def streamlit_app(image, model, idx_to_color):
    
    container = st.container()
    col1, col2 = container.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Process image and get prediction
    try:
        input_tensor = preprocess_image(image)
        prediction = get_prediction(model, input_tensor)
        
        # Convert prediction to RGB
        prediction_rgb = idx_to_RGB(prediction, idx_to_color)
        
        # Display segmentation mask with legend
        with col2:
            st.subheader("Segmentation Mask")
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(prediction_rgb)
            ax.axis('off')
            
            st.pyplot(fig)
            
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")


def print_legend(class_colors):
    # Add legend
    c = st.container()
    c.subheader("Legend")

    # Create 4 columns for the legend
    cols = c.columns(4)
    for idx, (class_name, color) in enumerate(class_colors.items()):
        col = cols[idx % 4]  # Cycle through columns
        col.markdown(
            f"<div style='display: flex; align-items: center;'>"
            f"<div style='width: 20px; height: 20px; background-color: rgb{tuple(color)}; margin-right: 10px;'></div>"
            f"{class_name}</div>",
            unsafe_allow_html=True,
        )
