from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import load_labels
from src.preprocessing import preprocess_image
from src.features import extract_lbp_features
from src.model import create_svm_model, train_model, predict_model
from src.evaluation import (
    save_metrics,
    save_confusion_matrix,
    save_visual_examples
)


RANDOM_STATE = 42


def build_feature_base(labels, images_path):
    """
    Constrói a base de atributos X e o vetor de classes y.

    X: atributos extraídos com LBP
    y: classes binárias
       0 = célula funcional
       1 = célula defeituosa
    """

    X = []
    y = []
    valid_rows = []

    for _, row in labels.iterrows():
        image_name = Path(row["image"]).name
        image_path = images_path / image_name

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"Imagem não encontrada: {image_path}")
            continue

        processed_image = preprocess_image(image)

        features = extract_lbp_features(processed_image)

        label = 1 if row["label"] > 0 else 0

        X.append(features)
        y.append(label)
        valid_rows.append(row)

    X = np.array(X)
    y = np.array(y)
    valid_labels = pd.DataFrame(valid_rows)

    return X, y, valid_labels


def main():
    print("Iniciando projeto ELPV - LBP + SVM")

    base_path = Path(".")
    dataset_path = base_path / "dataset"
    images_path = dataset_path / "images"
    labels_path = dataset_path / "labels.csv"

    outputs_path = base_path / "outputs"
    correct_path = outputs_path / "correct_predictions"
    wrong_path = outputs_path / "wrong_predictions"

    outputs_path.mkdir(exist_ok=True)
    correct_path.mkdir(parents=True, exist_ok=True)
    wrong_path.mkdir(parents=True, exist_ok=True)

    print("\n02 - Leitura do dataset")
    labels = load_labels(labels_path)

    print("Quantidade de amostras:", len(labels))
    print(labels.head())

    print("\n03 e 04 - Pré-processamento e Extração de atributos LBP")
    print("05 - Construção da base de atributos")

    X, y, valid_labels = build_feature_base(labels, images_path)

    print("Formato de X:", X.shape)
    print("Formato de y:", y.shape)

    print("\nDistribuição das classes:")
    unique, counts = np.unique(y, return_counts=True)

    for classe, quantidade in zip(unique, counts):
        nome = "Funcional" if classe == 0 else "Defeituosa"
        print(f"{classe} - {nome}: {quantidade}")

    print("\n06 - Train/Test Split")

    X_train, X_test, y_train, y_test, labels_train, labels_test = train_test_split(
        X,
        y,
        valid_labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Treino:", X_train.shape)
    print("Teste:", X_test.shape)

    print("\n07 - StandardScaler")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n08 - Treinamento do SVM")

    model = create_svm_model()
    model = train_model(model, X_train_scaled, y_train)

    print("\n09 - Predição")

    y_pred = predict_model(model, X_test_scaled)

    print("\n10 - Métricas")

    metrics_path = outputs_path / "metrics.txt"
    save_metrics(y_test, y_pred, metrics_path)

    print(f"Métricas salvas em: {metrics_path}")

    print("\n11 - Matriz de confusão")

    confusion_matrix_path = outputs_path / "confusion_matrix.png"
    save_confusion_matrix(y_test, y_pred, confusion_matrix_path)

    print(f"Matriz de confusão salva em: {confusion_matrix_path}")

    print("\n12 - Análise visual")

    save_visual_examples(
        images_path=images_path,
        labels_test=labels_test,
        y_test=y_test,
        y_pred=y_pred,
        correct_dir=correct_path,
        wrong_dir=wrong_path,
        max_examples=10
    )

    print(f"Exemplos corretos salvos em: {correct_path}")
    print(f"Exemplos incorretos salvos em: {wrong_path}")

    print("\nProcesso finalizado com sucesso.")


if __name__ == "__main__":
    main()