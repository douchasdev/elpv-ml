from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def calculate_metrics(y_test, y_pred):
    """
    Calcula as principais métricas do projeto.
    """

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_defeituosa": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_defeituosa": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1_defeituosa": f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    }

    return metrics


def save_metrics(y_test, y_pred, output_path):
    """
    Salva as métricas em um arquivo .txt.
    """

    output_path = Path(output_path)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Funcional", "Defeituosa"],
        zero_division=0
    )

    metrics = calculate_metrics(y_test, y_pred)

    with open(output_path, "w", encoding="utf-8") as file:
        file.write("MÉTRICAS DO MODELO LBP + SVM\n")
        file.write("=" * 40)
        file.write("\n\n")

        file.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        file.write(f"Precision Macro: {metrics['precision_macro']:.4f}\n")
        file.write(f"Recall Macro: {metrics['recall_macro']:.4f}\n")
        file.write(f"F1-score Macro: {metrics['f1_macro']:.4f}\n")
        file.write("\n")

        file.write(f"Precision Classe Defeituosa: {metrics['precision_defeituosa']:.4f}\n")
        file.write(f"Recall Classe Defeituosa: {metrics['recall_defeituosa']:.4f}\n")
        file.write(f"F1-score Classe Defeituosa: {metrics['f1_defeituosa']:.4f}\n")

        file.write("\nRELATÓRIO COMPLETO\n")
        file.write("=" * 40)
        file.write("\n")
        file.write(report)


def save_confusion_matrix(y_test, y_pred, output_path):
    """
    Gera e salva a matriz de confusão.
    """

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Funcional", "Defeituosa"]
    )

    disp.plot(values_format="d")

    plt.title("Matriz de Confusão - LBP + SVM")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_visual_examples(images_path, labels_test, y_test, y_pred, correct_dir, wrong_dir, max_examples=10):
    """
    Salva exemplos de classificações corretas e incorretas.
    """

    correct_dir = Path(correct_dir)
    wrong_dir = Path(wrong_dir)

    correct_dir.mkdir(parents=True, exist_ok=True)
    wrong_dir.mkdir(parents=True, exist_ok=True)

    correct_count = 0
    wrong_count = 0

    for image_name, true_label, pred_label in zip(labels_test["image"], y_test, y_pred):
        image_path = images_path / Path(image_name).name

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        true_name = "Funcional" if true_label == 0 else "Defeituosa"
        pred_name = "Funcional" if pred_label == 0 else "Defeituosa"

        plt.figure(figsize=(4, 4))
        plt.imshow(image, cmap="gray")
        plt.title(f"Real: {true_name}\nPredito: {pred_name}")
        plt.axis("off")

        if true_label == pred_label and correct_count < max_examples:
            save_path = correct_dir / f"correto_{correct_count + 1}_real_{true_label}_pred_{pred_label}.png"
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            correct_count += 1

        elif true_label != pred_label and wrong_count < max_examples:
            save_path = wrong_dir / f"erro_{wrong_count + 1}_real_{true_label}_pred_{pred_label}.png"
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
            wrong_count += 1

        plt.close()

        if correct_count >= max_examples and wrong_count >= max_examples:
            break