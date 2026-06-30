from pathlib import Path
from src.utils import load_labels
from src.utils import check_images
from src.utils import plot_class_distribution
from src.utils import show_one_example_per_class

DATASET_PATH = Path("dataset")

IMAGES_PATH = DATASET_PATH / "images"
LABELS_PATH = DATASET_PATH / "labels.csv"

labels = load_labels(LABELS_PATH)

print(labels.head())

print("="*50)
print("INFORMAÇÕES DO DATASET")
print("="*50)

print(f"\nNúmero de imagens: {len(labels)}")

print("\nDistribuição das classes:")

print(labels["label"].value_counts().sort_index())

print("\nTipos de células:")

print(labels["type"].value_counts())

invalid_images, sizes = check_images(IMAGES_PATH, labels)

print(f"\nImagens inválidas: {len(invalid_images)}")

print(f"Resoluções encontradas: {set(sizes)}")

show_one_example_per_class(IMAGES_PATH, labels)

plot_class_distribution(labels)