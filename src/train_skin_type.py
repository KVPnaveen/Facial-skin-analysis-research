"""Baseline training script for DermaSense_AI skin-type classification.

Trains a MobileNetV2-based classifier (ImageNet pretrained, frozen base)
on 224x224 RGB images across five skin-type classes:
    combination, dry, normal, oily, sensitive

Run from the project root:
    python src/train_skin_type.py
"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend for saving plots safely
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf


# ---------------------------------------------------------------------------
# Configuration (paths are relative to the project root)
# ---------------------------------------------------------------------------
SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.3

DATA_DIR = Path("data") / "skin_types"
MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")

MODEL_PATH = MODELS_DIR / "skin_type_model.keras"
CLASS_NAMES_PATH = OUTPUTS_DIR / "class_names.json"
HISTORY_JSON_PATH = OUTPUTS_DIR / "training_history.json"
HISTORY_PLOT_PATH = OUTPUTS_DIR / "training_history.png"
SPLIT_PATH = OUTPUTS_DIR / "dataset_split.json"

CLASS_NAMES = ["combination", "dry", "normal", "oily", "sensitive"]
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def set_reproducible_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_image_paths_and_labels(data_dir: Path, class_names: list[str]) -> tuple[list[str], list[int]]:
    """Collect image file paths and integer class labels from class folders."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory '{data_dir.as_posix()}' not found. "
            "Please run this script from the DermaSense_AI project root."
        )

    image_paths: list[str] = []
    labels: list[int] = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists() or not class_dir.is_dir():
            raise FileNotFoundError(
                f"Expected class folder '{class_dir.as_posix()}' is missing."
            )

        class_files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not class_files:
            raise ValueError(
                f"No supported image files found in '{class_dir.as_posix()}'."
            )

        for img_path in class_files:
            image_paths.append(img_path.as_posix())
            labels.append(class_idx)

    return image_paths, labels


def print_split_summary(name: str, labels: list[int], class_names: list[str]) -> None:
    """Print total count and per-class distribution for a dataset split."""
    counts = Counter(labels)
    dist = ", ".join(f"{class_names[i]}={counts.get(i, 0)}" for i in range(len(class_names)))
    print(f"  {name:<10}: {len(labels):>3} images ({dist})")


def compute_file_hash(file_path: Path, chunk_size: int = 8192) -> str:
    """Compute the SHA-256 hash of a file without modifying it."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def detect_exact_duplicates(
    image_paths: list[str],
    labels: list[int],
    class_names: list[str],
) -> list[list[tuple[str, str]]]:
    """Detect exact duplicate images by SHA-256 file hash and report them."""
    hash_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for img_path_str, label in zip(image_paths, labels):
        file_hash = compute_file_hash(Path(img_path_str))
        hash_groups[file_hash].append((img_path_str, class_names[label]))

    duplicate_groups = [group for group in hash_groups.values() if len(group) > 1]

    if not duplicate_groups:
        print("  No exact duplicate images found.")
    else:
        total_dup_files = sum(len(group) for group in duplicate_groups)
        print(
            f"  WARNING: Found {len(duplicate_groups)} exact duplicate group(s) "
            f"({total_dup_files} files total). No files were modified or deleted:"
        )
        for idx, group in enumerate(duplicate_groups, start=1):
            print(f"    Group {idx}:")
            for path_str, class_name in group:
                print(f"      - [{class_name}] {path_str}")

    return duplicate_groups


def decode_and_resize(file_path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Read an image file, decode as RGB, resize to 224x224, and one-hot encode label."""
    image_bytes = tf.io.read_file(file_path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32)  # Pixel values in [0, 255]

    one_hot_label = tf.one_hot(label, depth=len(CLASS_NAMES))
    return image, one_hot_label


def build_datasets(
    train_paths: list[str],
    train_labels: list[int],
    val_paths: list[str],
    val_labels: list[int],
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create tf.data pipelines for training (with augmentation) and validation."""
    augmentation_layer = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="train_data_augmentation",
    )

    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    train_ds = train_ds.shuffle(buffer_size=len(train_paths), seed=SEED, reshuffle_each_iteration=True)
    train_ds = train_ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.batch(BATCH_SIZE)
    # Apply augmentation ONLY to training batches
    train_ds = train_ds.map(
        lambda x, y: (augmentation_layer(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    val_ds = val_ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(BATCH_SIZE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


def build_model(num_classes: int) -> tf.keras.Model:
    """Build a MobileNetV2 feature-extractor model with a custom classification head."""
    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="input_image")

    # Rescale [0, 255] RGB pixels to [-1, 1] as expected by MobileNetV2
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze base layers so MobileNetV2 acts as a fixed feature extractor
    base_model.trainable = False

    # Pass training=False so BatchNormalization layers remain in inference mode
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="skin_type_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="DermaSense_MobileNetV2")
    return model


def save_training_plot(history_dict: dict[str, list[float]], output_path: Path) -> None:
    """Plot training and validation accuracy/loss and save the figure."""
    epochs_range = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy subplot
    axes[0].plot(epochs_range, history_dict["accuracy"], marker="o", label="Train Accuracy")
    axes[0].plot(epochs_range, history_dict["val_accuracy"], marker="o", label="Validation Accuracy")
    axes[0].set_title("Training and Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Loss subplot
    axes[1].plot(epochs_range, history_dict["loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs_range, history_dict["val_loss"], marker="o", label="Validation Loss")
    axes[1].set_title("Training and Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the baseline MobileNetV2 training pipeline."""
    print("=" * 60)
    print("DermaSense_AI - Baseline Skin-Type Training (MobileNetV2)")
    print("=" * 60)

    set_reproducible_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset paths and labels
    print("\n[1/7] Loading dataset from class folders...")
    try:
        image_paths, labels = load_image_paths_and_labels(DATA_DIR, CLASS_NAMES)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return
    print(f"  Found {len(image_paths)} images across {len(CLASS_NAMES)} classes.")

    # 2. Detect exact duplicate images using SHA-256 hashing (read-only)
    print("\n[2/7] Checking for exact duplicate images using SHA-256 hashing...")
    duplicate_groups = detect_exact_duplicates(image_paths, labels, CLASS_NAMES)
    if duplicate_groups:
        print(
            "\nWARNING: Exact duplicate images were detected. "
            "Please review the duplicate images above before continuing."
        )
        print("Stopping script before dataset splitting, model building, or training.")
        return

    # 3. Stratified train / validation / test split (70% / 15% / 15%)
    print("\n[3/7] Splitting dataset (70% train, 15% validation, 15% test)...")
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=SEED,
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        stratify=temp_labels,
        random_state=SEED,
    )

    print_split_summary("Train", train_labels, CLASS_NAMES)
    print_split_summary("Validation", val_labels, CLASS_NAMES)
    print_split_summary("Test", test_labels, CLASS_NAMES)
    print("  Note: Test set is held out and NOT used during training or model selection.")

    # Save split manifest so evaluation can use the exact held-out test set later
    split_manifest = {
        "seed": SEED,
        "class_names": CLASS_NAMES,
        "train": [{"path": p, "label": CLASS_NAMES[l]} for p, l in zip(train_paths, train_labels)],
        "validation": [{"path": p, "label": CLASS_NAMES[l]} for p, l in zip(val_paths, val_labels)],
        "test": [{"path": p, "label": CLASS_NAMES[l]} for p, l in zip(test_paths, test_labels)],
    }
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    # 4. Build tf.data pipelines
    print("\n[4/7] Building input pipelines (augmentation on training set only)...")
    train_ds, val_ds = build_datasets(train_paths, train_labels, val_paths, val_labels)

    # 5. Build and compile MobileNetV2 model
    print("\n[5/7] Building MobileNetV2 model (ImageNet weights, frozen base)...")
    try:
        model = build_model(num_classes=len(CLASS_NAMES))
    except Exception as exc:
        print(f"ERROR: Failed to build MobileNetV2 model: {exc}")
        print("If ImageNet weights need to be downloaded, check your internet connection.")
        return

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # 6. Train with EarlyStopping and ModelCheckpoint
    print(f"\n[6/7] Starting training for up to {EPOCHS} epochs...")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # 7. Save class names, training history, and training plot
    print("\n[7/7] Saving artifacts to outputs/...")
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(CLASS_NAMES, f, indent=2)

    history_dict = {
        metric: [float(v) for v in values]
        for metric, values in history.history.items()
    }
    with open(HISTORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    save_training_plot(history_dict, HISTORY_PLOT_PATH)

    # Display summary of recorded metrics
    best_epoch_idx = int(np.argmin(history_dict["val_loss"]))
    print("\n" + "=" * 60)
    print("Training Complete - Summary")
    print("=" * 60)
    print(f"Epochs completed         : {len(history_dict['loss'])}")
    print(f"Best epoch (min val_loss): {best_epoch_idx + 1}")
    print(f"  Train Loss             : {history_dict['loss'][best_epoch_idx]:.4f}")
    print(f"  Train Accuracy         : {history_dict['accuracy'][best_epoch_idx]:.4f}")
    print(f"  Validation Loss        : {history_dict['val_loss'][best_epoch_idx]:.4f}")
    print(f"  Validation Accuracy    : {history_dict['val_accuracy'][best_epoch_idx]:.4f}")
    print("\nSaved files:")
    print(f"  Best model             : {MODEL_PATH.as_posix()}")
    print(f"  Class names            : {CLASS_NAMES_PATH.as_posix()}")
    print(f"  Training history JSON  : {HISTORY_JSON_PATH.as_posix()}")
    print(f"  Training history plot  : {HISTORY_PLOT_PATH.as_posix()}")
    print(f"  Dataset split manifest : {SPLIT_PATH.as_posix()}")


if __name__ == "__main__":
    main()

