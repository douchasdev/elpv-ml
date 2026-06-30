from src.features import extract_lbp_features
from pathlib import Path
from src.preprocessing import preprocess_image

import cv2
import matplotlib.pyplot as plt

DATASET_PATH = Path("dataset")

IMAGES_PATH = DATASET_PATH / "images"


image_path = IMAGES_PATH / "cell0001.png"

image = cv2.imread(
    str(image_path),
    cv2.IMREAD_GRAYSCALE
)

processed = preprocess_image(image)

features = extract_lbp_features(processed)

print(features.shape)

print(features)

plt.figure(figsize=(10,4))

plt.bar(
    range(len(features)),
    features
)

plt.xlabel("Padrão LBP")

plt.ylabel("Frequência")

plt.title("Histograma LBP")

plt.show()