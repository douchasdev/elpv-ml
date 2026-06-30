import cv2
import numpy as np


def resize_image(image, size=(128, 128)):
    """
    Redimensiona a imagem.
    """
    return cv2.resize(image, size)


def apply_clahe(image):
    """
    Aplica CLAHE para melhorar o contraste.
    """
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image)


def normalize_image(image):
    """
    Normaliza os pixels para o intervalo [0,1].
    """
    return image.astype(np.float32) / 255.0


def preprocess_image(image):
    """
    Pipeline completo de pré-processamento.
    """

    image = resize_image(image)

    image = apply_clahe(image)

    image = normalize_image(image)

    return image


def load_and_preprocess(image_path):
    """
    Carrega uma imagem em escala de cinza e aplica o pipeline de pré-processamento.
    """

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Não foi possível carregar a imagem: {image_path}")

    return preprocess_image(image)