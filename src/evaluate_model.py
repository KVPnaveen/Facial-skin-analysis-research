"""Evaluate the trained DermaSense_AI skin-type model on the held-out test split.

Run from the project root:
    python src/evaluate_model.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving plots safely
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf


# ---------------------------------------------------------------------------
# Configuration (paths are relative to the project root)
# ---------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8

MODEL_PATH = Path("models") / "skin_type_model.keras"
SPLIT_PATH = Path("outputs") / "dataset_split.json"
CLASS_NAMES_PATH = Path("outputs") / "class_names.json"

OUTPUTS_DIR = Path("outputs")
EVAL_RESULTS_PATH = OUTPUTS_DIR / "evaluation_results.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"


def load_json_file(file_path: Path, description: str):
    """Load and parse a JSON file with clear error messages."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(
            f"{description} not found at '{file_path.as_posix()}'. "
            "Ensure you are running this script from the project root."
        )
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{file_path.as_posix()}': {exc}") from exc


def load_test_split(
    split_path: Path,
    class_names: list[str],
) -> tuple[list[str], list[int]]:
    """Load ONLY the held-out 'test' split from dataset_split.json and validate entries."""
    split_data = load_json_file(split_path, "Dataset split manifest")

    if not isinstance(split_data, dict) or "test" not in split_data:
        raise ValueError(
            f"'{split_path.as_posix()}' must be a JSON object containing a 'test' key."
        )

    test_entries = split_data["test"]
    if not isinstance(test_entries, list) or not test_entries:
        raise ValueError(f"The 'test' split in '{split_path.as_posix()}' is empty or invalid.")

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    test_paths: list[str] = []
    test_labels: list[int] = []

    for i, entry in enumerate(test_entries):
        if not isinstance(entry, dict) or "path" not in entry or "label" not in entry:
            raise ValueError(
                f"Invalid test entry at index {i} in '{split_path.as_posix()}': "
                "expected 'path' and 'label' keys."
            )

        img_path = Path(entry["path"])
        label_name = entry["label"]

        if not img_path.exists() or not img_path.is_file():
            raise FileNotFoundError(
                f"Test image not found: '{img_path.as_posix()}'."
            )
        if label_name not in class_to_idx:
            raise ValueError(
                f"Unknown label '{label_name}' in test split (expected one of {class_names})."
            )

        test_paths.append(img_path.as_posix())
        test_labels.append(class_to_idx[label_name])

    return test_paths, test_labels


def decode_and_resize(
    file_path: tf.Tensor,
    label: tf.Tensor,
    num_classes: int,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Decode RGB image, resize to 224x224 as float32 [0, 255], and one-hot encode label.

    Note: The saved MobileNetV2 model already includes the Rescaling(1/127.5, offset=-1.0)
    layer (`mobilenetv2_preprocess`), so images must be passed in [0, 255] float32 range
    to match src/train_skin_type.py without double-scaling.
    """
    image_bytes = tf.io.read_file(file_path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)

    one_hot_label = tf.one_hot(label, depth=num_classes)
    return image, one_hot_label


def build_test_dataset(
    test_paths: list[str],
    test_labels: list[int],
    num_classes: int,
) -> tf.data.Dataset:
    """Build an unshuffled, non-augmented tf.data.Dataset for test evaluation."""
    test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
    test_ds = test_ds.map(
        lambda p, l: decode_and_resize(p, l, num_classes),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    test_ds = test_ds.batch(BATCH_SIZE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return test_ds


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Render and save a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="DermaSense_AI - Test Set Confusion Matrix",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    # Annotate each cell with its integer count
    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run held-out test set evaluation and save metrics, report, and plot."""
    print("=" * 60)
    print("DermaSense_AI - Held-Out Test Set Evaluation")
    print("=" * 60)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load class names
    print("\n[1/5] Loading class names...")
    try:
        class_names = load_json_file(CLASS_NAMES_PATH, "Class names file")
        if not isinstance(class_names, list) or not all(isinstance(c, str) for c in class_names):
            raise ValueError(f"'{CLASS_NAMES_PATH.as_posix()}' must contain a JSON list of strings.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return
    print(f"  Classes ({len(class_names)}): {', '.join(class_names)}")

    # 2. Load ONLY the held-out test split
    print("\n[2/5] Loading held-out test split...")
    try:
        test_paths, test_labels = load_test_split(SPLIT_PATH, class_names)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return
    print(f"  Loaded {len(test_paths)} test images (train/validation splits excluded).")

    # 3. Load trained model
    print("\n[3/5] Loading trained model...")
    if not MODEL_PATH.exists() or not MODEL_PATH.is_file():
        print(f"ERROR: Trained model not found at '{MODEL_PATH.as_posix()}'.")
        return
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as exc:
        print(f"ERROR: Failed to load model from '{MODEL_PATH.as_posix()}': {exc}")
        return

    # 4. Build test dataset, evaluate loss/accuracy, and generate predictions
    print("\n[4/5] Evaluating model on test images...")
    test_ds = build_test_dataset(test_paths, test_labels, num_classes=len(class_names))
    eval_metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
    test_loss = float(eval_metrics["loss"])
    test_accuracy = float(eval_metrics.get("accuracy", 0.0))

    y_pred_probs = model.predict(test_ds, verbose=0)
    y_true = np.array(test_labels, dtype=int)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Compute scikit-learn classification metrics
    acc_sklearn = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    precision_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    label_indices = list(range(len(class_names)))
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    # Display results
    print("\n" + "=" * 60)
    print("Test Set Evaluation Metrics")
    print("=" * 60)
    print(f"Test Loss               : {test_loss:.4f}")
    print(f"Test Accuracy           : {test_accuracy:.4f} (sklearn: {acc_sklearn:.4f})")
    print(f"Precision (Macro)       : {precision_macro:.4f}")
    print(f"Recall (Macro)          : {recall_macro:.4f}")
    print(f"F1-score (Macro)        : {f1_macro:.4f}")
    print(f"Precision (Weighted)    : {precision_weighted:.4f}")
    print(f"Recall (Weighted)       : {recall_weighted:.4f}")
    print(f"F1-score (Weighted)     : {f1_weighted:.4f}")
    print("\nClassification Report:")
    print(report_text)
    print("Confusion Matrix (rows = true, cols = predicted):")
    print(cm)

    # 5. Save evaluation results, confusion matrix plot, and classification report
    print("\n[5/5] Saving evaluation artifacts to outputs/...")
    evaluation_results = {
        "model_path": MODEL_PATH.as_posix(),
        "split_path": SPLIT_PATH.as_posix(),
        "num_test_images": len(test_paths),
        "class_names": class_names,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=2)

    save_confusion_matrix_plot(cm, class_names, CONFUSION_MATRIX_PATH)

    full_report_content = (
        "DermaSense_AI - Held-Out Test Set Evaluation Report\n"
        + "=" * 60
        + f"\nModel: {MODEL_PATH.as_posix()}\n"
        + f"Test images: {len(test_paths)}\n\n"
        + f"Test Loss            : {test_loss:.4f}\n"
        + f"Test Accuracy        : {test_accuracy:.4f}\n"
        + f"Precision (Macro)    : {precision_macro:.4f}\n"
        + f"Recall (Macro)       : {recall_macro:.4f}\n"
        + f"F1-score (Macro)     : {f1_macro:.4f}\n"
        + f"Precision (Weighted) : {precision_weighted:.4f}\n"
        + f"Recall (Weighted)    : {recall_weighted:.4f}\n"
        + f"F1-score (Weighted)  : {f1_weighted:.4f}\n\n"
        + "Classification Report:\n"
        + report_text
        + "\nConfusion Matrix (rows = true, cols = predicted):\n"
        + f"Classes: {class_names}\n"
        + np.array2string(cm)
        + "\n"
    )
    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(full_report_content)

    print("Saved files:")
    print(f"  Evaluation results JSON : {EVAL_RESULTS_PATH.as_posix()}")
    print(f"  Confusion matrix plot   : {CONFUSION_MATRIX_PATH.as_posix()}")
    print(f"  Classification report   : {CLASSIFICATION_REPORT_PATH.as_posix()}")


if __name__ == "__main__":
    main()

