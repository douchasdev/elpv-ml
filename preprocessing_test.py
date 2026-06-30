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

import matplotlib.pyplot as plt

fig, ax = plt.subplots(1,2, figsize=(10,5))

ax[0].imshow(image, cmap="gray")
ax[0].set_title("Original")
ax[0].axis("off")

ax[1].imshow(processed, cmap="gray")
ax[1].set_title("Pré-processada")
ax[1].axis("off")

plt.show()

print(image.shape)

print(processed.shape)

print(processed.min())

print(processed.max())

print(processed.dtype)