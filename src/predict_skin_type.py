"""Predict skin type from a facial image using the trained DermaSense_AI model.

Example usage (from the project root):
    python src/predict_skin_type.py test_images/my_face.jpg
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf


# ---------------------------------------------------------------------------
# Configuration (paths are relative to the project root)
# ---------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)
MODEL_PATH = Path("models") / "skin_type_model.keras"
CLASS_NAMES_PATH = Path("outputs") / "class_names.json"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict facial skin type using the trained DermaSense_AI MobileNetV2 model."
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the input facial image (e.g., test_images/my_face.jpg).",
    )
    return parser.parse_args()


def load_class_names(class_names_path: Path) -> list[str]:
    """Load the ordered class names from outputs/class_names.json."""
    if not class_names_path.exists() or not class_names_path.is_file():
        raise FileNotFoundError(
            f"Class names file not found at '{class_names_path.as_posix()}'. "
            "Ensure you are running this script from the project root."
        )
    try:
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{class_names_path.as_posix()}': {exc}") from exc

    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(name, str) for name in class_names)
    ):
        raise ValueError(f"'{class_names_path.as_posix()}' must be a non-empty list of class names.")

    return class_names


def preprocess_image(image_path: Path) -> np.ndarray:
    """Load an image with Pillow, convert to RGB, resize to 224x224, and batch it.

    Note: Do NOT apply additional normalization (such as /255.0 or [-1, 1] scaling).
    The saved model already includes the MobileNetV2 Rescaling(1/127.5, offset=-1.0)
    layer and expects float32 pixel values in [0, 255].
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: '{image_path}'.")
    if not image_path.is_file():
        raise ValueError(f"Provided path is not a file: '{image_path}'.")
    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported image file extension '{image_path.suffix}'. "
            f"Supported formats: {supported}"
        )

    try:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            resized_img = rgb_img.resize(IMAGE_SIZE)
            img_array = np.asarray(resized_img, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unable to open or decode image '{image_path}': {exc}") from exc

    # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    return np.expand_dims(img_array, axis=0)


def main() -> None:
    """Run single-image skin-type prediction and display results."""
    args = parse_args()
    image_path = Path(args.image_path)

    print("=" * 60)
    print("DermaSense_AI - Skin Type Prediction")
    print("=" * 60)

    # 1. Load class names (preserving exact training order)
    try:
        class_names = load_class_names(CLASS_NAMES_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    # 2. Load and prepare input image using Pillow
    try:
        input_tensor = preprocess_image(image_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    # 3. Load trained model
    if not MODEL_PATH.exists() or not MODEL_PATH.is_file():
        print(f"ERROR: Trained model not found at '{MODEL_PATH.as_posix()}'.")
        sys.exit(1)

    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as exc:
        print(f"ERROR: Failed to load model from '{MODEL_PATH.as_posix()}': {exc}")
        sys.exit(1)

    # 4. Run prediction
    predictions = model.predict(input_tensor, verbose=0)
    probabilities = predictions[0]

    if len(probabilities) != len(class_names):
        print(
            f"ERROR: Model output size ({len(probabilities)}) does not match "
            f"number of classes in '{CLASS_NAMES_PATH.as_posix()}' ({len(class_names)})."
        )
        sys.exit(1)

    # Sort all classes by predicted probability in descending order
    ranked_results = sorted(
        zip(class_names, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    predicted_label, top_prob = ranked_results[0]

    # 5. Display prediction results
    print(f"Input image          : {image_path}")
    print(f"Predicted skin type  : {predicted_label}")
    print(f"Confidence           : {float(top_prob) * 100:.2f}% ({float(top_prob):.4f})")
    print("\nClass probabilities (descending):")
    for label, prob in ranked_results:
        print(f"  - {label:<12}: {float(prob) * 100:6.2f}% ({float(prob):.4f})")

    # 6. Medical / research disclaimer
    print("\n" + "-" * 60)
    print("DISCLAIMER:")
    print(
        "This output is an experimental image-based prediction and is NOT a\n"
        "medical diagnosis. Skin conditions vary with lighting, camera quality,\n"
        "and skin state, and sensitive skin in particular cannot be reliably\n"
        "confirmed from a facial image alone."
    )
    print("-" * 60)


if __name__ == "__main__":
    main()

