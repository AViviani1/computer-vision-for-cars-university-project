# Computer Vision for Cars: U-Net Image Segmentation

## Overview
This project explores image segmentation using a U-Net architecture, with a focus on applications relevant to self-driving cars and urban scene understanding. The main goal is to partition images into meaningful segments (objects and areas of interest) using deep learning.

## Project Highlights
- **U-Net Model**: A fully convolutional neural network with encoder and decoder parts, enhanced by skip connections. The encoder extracts features, while the decoder upsamples and reconstructs the segmentation mask. Skip connections directly transfer features from encoder to decoder, improving segmentation quality.
- **Skip Connections Study**: To assess the importance of skip connections, a second U-Net variant without skip connections was implemented and compared.
- **Dataset**: The [CamVid dataset](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/) was used, containing 701 labeled urban scene images across 32 semantic classes. Images were resized (10x smaller, preserving aspect ratio) and augmented with horizontal flips (using the `albumentations` library).
- **Class Imbalance**: The dataset is highly imbalanced, with common classes (like road and building) dominating, while rare classes (like animal) are scarcely represented.

## Model Architecture
- **Parameters**: The U-Net has ~2 million trainable parameters.
- **Structure**: 4 encoder and 4 decoder steps, each with two 3x3 convolutions (stride=1, padding=1). Max pooling is used for downsampling in the encoder, and transposed convolutions for upsampling in the decoder. Skip connections concatenate encoder features to the decoder at each level. A final 1x1 convolution outputs the segmentation mask.

## Evaluation Metrics
- **Pixel Accuracy**: Proportion of correctly classified pixels.
- **Dice Score**: 2 × (Area of Overlap) / (Total Area).
- **Intersection over Union (IoU)**: (Area of Overlap) / (Area of Union).
- Metrics are computed per class and averaged overall.

## Results
- **Performance**: The standard U-Net significantly outperforms the variant without skip connections across all metrics. Confusion matrices show a clearer diagonal (better class separation) for the standard U-Net.
- **Segmentation Output**: The U-Net can distinguish key classes (road, car, sidewalk, trees, buildings, sky). The variant without skip connections mainly learns only a few classes and produces checkerboard artifacts, indicating poor feature learning.
- **Artifacts**: Checkerboard artifacts in the no-skip U-Net are due to transposed convolutions introducing uneven overlap during upsampling.

## Dashboard
An interactive dashboard allows users to:
- Select which model(s) to use for prediction.
- Load and segment images, displaying original and predicted masks with color-coded legends.
- Compare outputs from both models side-by-side.

## Usage
1. **Install dependencies** (see `requirements.txt`).
2. **Run the dashboard** (see `streamlit.py`).
3. **Upload an image** to see segmentation results.

## File Structure
- `streamlit.py`: Streamlit dashboard for interactive demo.
- `utils.py`: Utility functions for data processing and model evaluation.
- `big-imaging-project-alessandro-viviani.ipynb`: Jupyter notebook with code, experiments, and results.
- `class_dict.csv`: Mapping of class indices to class names/colors.

## Acknowledgements
- CamVid dataset: University of Cambridge.
- U-Net architecture: Olaf Ronneberger et al.
- Albumentations library for data augmentation.

---

For questions or contributions, please open an issue or submit a pull request!
