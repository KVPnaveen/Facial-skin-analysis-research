"""Inspect the DermaSense_AI skin_types dataset structure and image integrity."""

from pathlib import Path
from PIL import Image, UnidentifiedImageError

DATASET_DIR = Path("data") / "skin_types"
EXPECTED_CLASSES = ["combination", "dry", "normal", "oily", "sensitive"]
EXPECTED_IMAGES_PER_CLASS = 20
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def verify_image(image_path: Path) -> tuple[bool, str | None]:
    """Check whether an image file can be opened and verified with PIL."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True, None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, str(exc)


def inspect_class_folder(class_dir: Path) -> dict:
    """Scan a single class folder and collect valid, corrupted, and unsupported files."""
    valid_files: list[str] = []
    corrupted_files: list[tuple[str, str]] = []
    unsupported_files: list[str] = []
    unexpected_dirs: list[str] = []

    for entry in sorted(class_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            unexpected_dirs.append(entry.name)
            continue

        if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            unsupported_files.append(entry.name)
            continue

        is_valid, error = verify_image(entry)
        if is_valid:
            valid_files.append(entry.name)
        else:
            corrupted_files.append((entry.name, error or "Unreadable image"))

    return {
        "valid_files": valid_files,
        "corrupted_files": corrupted_files,
        "unsupported_files": unsupported_files,
        "unexpected_dirs": unexpected_dirs,
    }


def main() -> None:
    """Run dataset inspection and print a structured report."""
    print("=" * 60)
    print("DermaSense_AI Dataset Inspection")
    print("=" * 60)
    print(f"Dataset path: {DATASET_DIR.as_posix()}\n")

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        print(f"ERROR: Dataset directory '{DATASET_DIR.as_posix()}' was not found.")
        print("Ensure you are running this script from the project root.")
        return

    existing_entries = {p.name: p for p in DATASET_DIR.iterdir()}
    unexpected_root_entries = sorted(
        name for name in existing_entries if name not in EXPECTED_CLASSES
    )

    total_valid = 0
    total_corrupted = 0
    total_unsupported = 0
    missing_classes: list[str] = []
    count_mismatches: list[str] = []
    unexpected_subdirs_found = False

    for class_name in EXPECTED_CLASSES:
        class_dir = DATASET_DIR / class_name
        print(f"--- Class: {class_name} ---")

        if not class_dir.exists() or not class_dir.is_dir():
            print("  [MISSING] Class folder does not exist.\n")
            missing_classes.append(class_name)
            continue

        result = inspect_class_folder(class_dir)
        valid_files = result["valid_files"]
        corrupted_files = result["corrupted_files"]
        unsupported_files = result["unsupported_files"]
        unexpected_dirs = result["unexpected_dirs"]

        total_valid += len(valid_files)
        total_corrupted += len(corrupted_files)
        total_unsupported += len(unsupported_files)
        if unexpected_dirs:
            unexpected_subdirs_found = True

        if len(valid_files) != EXPECTED_IMAGES_PER_CLASS:
            count_mismatches.append(
                f"{class_name} (found {len(valid_files)}, expected {EXPECTED_IMAGES_PER_CLASS})"
            )

        print(f"  Valid images ({len(valid_files)}/{EXPECTED_IMAGES_PER_CLASS}):")
        if valid_files:
            for filename in valid_files:
                print(f"    - {filename}")
        else:
            print("    (none)")

        if corrupted_files:
            print(f"  Corrupted / unreadable images ({len(corrupted_files)}):")
            for filename, error in corrupted_files:
                print(f"    - {filename} -> {error}")

        if unsupported_files:
            print(f"  Unsupported file types ({len(unsupported_files)}):")
            for filename in unsupported_files:
                print(f"    - {filename}")

        if unexpected_dirs:
            print(f"  Unexpected subdirectories ({len(unexpected_dirs)}):")
            for dirname in unexpected_dirs:
                print(f"    - {dirname}/")

        print()

    expected_total = len(EXPECTED_CLASSES) * EXPECTED_IMAGES_PER_CLASS
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total valid images       : {total_valid} / {expected_total}")
    print(f"Total corrupted images   : {total_corrupted}")
    print(f"Total unsupported files  : {total_unsupported}")

    if unexpected_root_entries:
        print(f"Unexpected root entries  : {', '.join(unexpected_root_entries)}")

    issues: list[str] = []
    if missing_classes:
        issues.append(f"Missing class folders: {', '.join(missing_classes)}")
    if unexpected_root_entries:
        issues.append(f"Unexpected entries in {DATASET_DIR.as_posix()}: {', '.join(unexpected_root_entries)}")
    if count_mismatches:
        issues.append(f"Image count mismatch in: {', '.join(count_mismatches)}")
    if total_corrupted > 0:
        issues.append(f"{total_corrupted} corrupted or unreadable image(s) detected")
    if total_unsupported > 0:
        issues.append(f"{total_unsupported} unsupported file(s) detected")
    if unexpected_subdirs_found:
        issues.append("Unexpected subdirectories found inside class folders")

    print()
    if not issues:
        print("DATASET STRUCTURE STATUS: VALID")
        print("All 5 class folders exist with 20 valid images each (100 total).")
    else:
        print("DATASET STRUCTURE STATUS: ISSUES FOUND")
        for issue in issues:
            print(f"  - {issue}")


if __name__ == "__main__":
    main()

