from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt


def load_labels(labels_path: Path):
    """
    Carrega o arquivo labels.csv do dataset ELPV.
    """

    labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        engine="python",
        header=None,
        names=["image", "label", "type"]
    )

    return labels


def check_images(images_path: Path, labels):
    """
    Verifica se todas as imagens podem ser carregadas.
    """

    invalid_images = []

    sizes = []

    for image_name in labels["image"]:

        img = cv2.imread(str(images_path / Path(image_name).name),
                         cv2.IMREAD_GRAYSCALE)

        if img is None:
            invalid_images.append(image_name)
            continue

        sizes.append(img.shape)

    return invalid_images, sizes


def show_one_example_per_class(images_path, labels):
    """
    Mostra uma imagem de exemplo para cada classe do dataset.
    """

    classes = sorted(labels["label"].unique())

    plt.figure(figsize=(4 * len(classes), 4))

    for i, classe in enumerate(classes):
        # Pega uma imagem aleatória da classe atual
        row = labels[labels["label"] == classe].sample(1, random_state=42).iloc[0]

        image_name = Path(row["image"]).name
        image_path = images_path / image_name

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        plt.subplot(1, len(classes), i + 1)
        plt.imshow(image, cmap="gray")
        plt.title(f"Classe {classe}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def plot_class_distribution(labels):

    labels["label"].value_counts().sort_index().plot(
        kind="bar",
        figsize=(8,5)
    )

    plt.title("Distribuição das Classes")

    plt.xlabel("Classe")

    plt.ylabel("Quantidade")

    plt.grid(axis="y")

    plt.show()