import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]
CLASSES = ["T1", "T2", "L1", "L2", "L3", "L4", "L5", "S1", "S2"]


def parse_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    width = int(root.findtext("size/width", default="0"))
    height = int(root.findtext("size/height", default="0"))
    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        box = obj.find("bndbox")
        if name not in CLASSES or box is None:
            continue
        xmin = float(box.findtext("xmin", default="0"))
        ymin = float(box.findtext("ymin", default="0"))
        xmax = float(box.findtext("xmax", default="0"))
        ymax = float(box.findtext("ymax", default="0"))
        if xmax > xmin and ymax > ymin:
            objects.append((name, xmin, ymin, xmax, ymax))
    return width, height, objects


def find_image(xml_path):
    for ext in IMAGE_EXTS:
        image_path = xml_path.with_suffix(ext)
        if image_path.exists():
            return image_path
    return None


def collect_pairs(data_dir):
    pairs = []
    for xml_path in Path(data_dir).rglob("*.xml"):
        image_path = find_image(xml_path)
        if image_path:
            pairs.append((image_path, xml_path))
    return sorted(pairs, key=lambda item: str(item[0]))


def yolo_line(name, box, width, height):
    xmin, ymin, xmax, ymax = box
    x_center = ((xmin + xmax) / 2) / width
    y_center = ((ymin + ymax) / 2) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return f"{CLASSES.index(name)} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def copy_split(items, split, output_dir, copy_images):
    image_dir = output_dir / "images" / split
    label_dir = output_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for image_path, xml_path in items:
        width, height, objects = parse_xml(xml_path)
        if width <= 0 or height <= 0 or not objects:
            continue

        target_image = image_dir / image_path.name
        if copy_images:
            shutil.copy2(image_path, target_image)
        else:
            if target_image.exists():
                target_image.unlink()
            target_image.symlink_to(image_path.resolve())

        lines = [
            yolo_line(name, (xmin, ymin, xmax, ymax), width, height)
            for name, xmin, ymin, xmax, ymax in objects
        ]
        (label_dir / f"{image_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def write_yaml(output_dir):
    data_yaml = output_dir / "spine.yaml"
    names = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASSES))
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {output_dir.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                names,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return data_yaml


def main():
    parser = argparse.ArgumentParser(description="Convert Pascal VOC spine labels to a YOLOv8 dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("완"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolo_dataset"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true")
    args = parser.parse_args()

    pairs = collect_pairs(args.data_dir)
    if not pairs:
        raise SystemExit(f"No image/XML pairs found under {args.data_dir}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    val_count = max(1, int(len(pairs) * args.val_ratio))
    val_items = pairs[:val_count]
    train_items = pairs[val_count:]

    copy_split(train_items, "train", args.output_dir, args.copy_images)
    copy_split(val_items, "val", args.output_dir, args.copy_images)
    data_yaml = write_yaml(args.output_dir)

    print(f"train images: {len(train_items)}")
    print(f"val images: {len(val_items)}")
    print(f"data yaml: {data_yaml}")


if __name__ == "__main__":
    main()
