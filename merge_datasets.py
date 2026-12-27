import shutil
from pathlib import Path
import yaml

# Target 5-class mapping for Indian road conditions
TARGET_CLASSES = {
    "car": 0,
    "motorcycle": 1,
    "auto_rickshaw": 2,
    "bus": 3,
    "truck": 4,
}

# Source class name aliases -> target class name
CLASS_ALIASES = {
    "car": "car",
    "cars": "car",
    "sedan": "car",
    "suv": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bike": "motorcycle",
    "two_wheeler": "motorcycle",
    "auto": "auto_rickshaw",
    "auto_rickshaw": "auto_rickshaw",
    "autorickshaw": "auto_rickshaw",
    "rickshaw": "auto_rickshaw",
    "tuk_tuk": "auto_rickshaw",
    "three_wheeler": "auto_rickshaw",
    "bus": "bus",
    "truck": "truck",
}

SPLITS = ["train", "valid", "test"]


MANUAL_OVERRIDES = {
    "dataset_2": {0: TARGET_CLASSES["auto_rickshaw"], 1: TARGET_CLASSES["auto_rickshaw"]},
    "dataset_5": {0: TARGET_CLASSES["truck"]},
}


def load_class_map_from_yaml(dataset_folder: Path):
    """Reads data.yaml inside a dataset folder and builds source_id -> target_id map."""
    if dataset_folder.name in MANUAL_OVERRIDES:
        return MANUAL_OVERRIDES[dataset_folder.name]

    yaml_path = dataset_folder / "data.yaml"
    if not yaml_path.exists():
        # Fallback: direct 0-4 mapping if no data.yaml is found
        return {i: i for i in range(5)}

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    names = data.get("names", [])
    if isinstance(names, dict):
        items = names.items()
    else:
        items = enumerate(names)

    class_map = {}
    for src_id, raw_name in items:
        norm = str(raw_name).strip().lower().replace("-", "_").replace(" ", "_")
        if norm in CLASS_ALIASES:
            target_name = CLASS_ALIASES[norm]
            class_map[int(src_id)] = TARGET_CLASSES[target_name]
    return class_map


def merge_yolo_datasets(raw_dir: str = "raw_datasets", output_dir: str = "merged_dataset"):
    raw_path = Path(raw_dir)
    out_images = Path(output_dir) / "images"
    out_labels = Path(output_dir) / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    total_merged = 0

    for dataset_folder in sorted(raw_path.iterdir()):
        if not dataset_folder.is_dir():
            continue

        class_map = load_class_map_from_yaml(dataset_folder)
        if not class_map:
            print(f"[SKIP] {dataset_folder.name}: no matching target classes in data.yaml")
            continue

        ds_count = 0
        for split in SPLITS:
            images_dir = dataset_folder / split / "images"
            labels_dir = dataset_folder / split / "labels"
            if not images_dir.exists() or not labels_dir.exists():
                continue

            for img_file in images_dir.iterdir():
                if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue

                label_file = labels_dir / f"{img_file.stem}.txt"
                if not label_file.exists():
                    continue

                new_lines = []
                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        src_cls_id = int(parts[0])
                        if src_cls_id in class_map:
                            new_cls_id = class_map[src_cls_id]
                            new_lines.append(f"{new_cls_id} {' '.join(parts[1:5])}")

                if new_lines:
                    out_name = f"{dataset_folder.name}_{split}_{img_file.stem}"
                    shutil.copy2(img_file, out_images / f"{out_name}{img_file.suffix}")
                    with open(out_labels / f"{out_name}.txt", "w", encoding="utf-8") as out_f:
                        out_f.write("\n".join(new_lines) + "\n")
                    ds_count += 1
                    total_merged += 1

        print(f"[OK] {dataset_folder.name}: merged {ds_count} images")

    print(f"\nTotal merged: {total_merged} valid labeled images into '{output_dir}'")


if __name__ == "__main__":
    merge_yolo_datasets("raw_datasets", "merged_dataset")