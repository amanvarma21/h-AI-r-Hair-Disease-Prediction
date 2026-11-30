import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from config import DATASET_ROOT


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_split_summary(root: Path):
    split_summary = {}
    image_groups = {}
    sizes = Counter()
    total_images = 0

    for split_name in ["train", "val", "test"]:
        split_dir = root / split_name
        if not split_dir.exists():
            continue

        class_counts = {}
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_count = 0
            for image_path in sorted(class_dir.glob("*")):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                class_count += 1
                total_images += 1
                image_hash = sha256_file(image_path)
                image_groups.setdefault(image_hash, []).append({
                    "path": str(image_path),
                    "split": split_name,
                    "class": class_dir.name,
                })
                with Image.open(image_path) as img:
                    sizes[(img.size[0], img.size[1])] += 1
            class_counts[class_dir.name] = class_count

        split_summary[split_name] = {
            "class_counts": class_counts,
            "total_images": sum(class_counts.values()),
            "num_classes": len(class_counts),
        }

    duplicate_groups = {
        image_hash: locations
        for image_hash, locations in image_groups.items()
        if len(locations) > 1
    }
    cross_split_duplicate_groups = {
        image_hash: locations
        for image_hash, locations in duplicate_groups.items()
        if len({location["split"] for location in locations}) > 1
    }
    class_sets = {
        split_name: set(values["class_counts"])
        for split_name, values in split_summary.items()
    }
    class_sets_match = len(class_sets) > 0 and all(
        classes == next(iter(class_sets.values()))
        for classes in class_sets.values()
    )
    class_balance = {
        split_name: {
            "balanced": len(set(values["class_counts"].values())) <= 1,
            "minimum_images_per_class": min(values["class_counts"].values(), default=0),
            "maximum_images_per_class": max(values["class_counts"].values(), default=0),
        }
        for split_name, values in split_summary.items()
    }
    size_distribution = [
        {"size": [width, height], "count": count}
        for (width, height), count in sorted(sizes.items())
    ]

    summary = {
        "root": str(root),
        "split_summary": split_summary,
        "total_images": total_images,
        "duplicate_groups": duplicate_groups,
        "cross_split_duplicate_groups": cross_split_duplicate_groups,
        "checks": {
            "required_splits_present": all(
                split_name in split_summary for split_name in ("train", "val", "test")
            ),
            "class_sets_match": class_sets_match,
            "class_balance": class_balance,
            "no_exact_duplicates": not duplicate_groups,
            "no_cross_split_exact_duplicates": not cross_split_duplicate_groups,
        },
        "size_distribution": size_distribution,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit dataset for balance, duplicates, and image-size consistency.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATASET_ROOT,
        help="Dataset root containing train/val/test directories",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save the audit JSON report")
    args = parser.parse_args()

    report = collect_split_summary(args.data_root)

    print("Dataset audit report")
    print("=" * 40)
    for split_name, values in report["split_summary"].items():
        print(f"{split_name}: total={values['total_images']}, classes={values['num_classes']}")
        for cls, count in values["class_counts"].items():
            print(f"  - {cls}: {count}")

    print("\nImage size distribution:")
    for size_info in report["size_distribution"]:
        size = tuple(size_info["size"])
        count = size_info["count"]
        print(f"  - {size}: {count}")

    checks = report["checks"]
    print("\nIntegrity checks:")
    print(f"  - Required train/val/test splits present: {checks['required_splits_present']}")
    print(f"  - Class sets match across splits: {checks['class_sets_match']}")
    for split_name, result in checks["class_balance"].items():
        print(
            f"  - {split_name} class counts balanced: {result['balanced']} "
            f"({result['minimum_images_per_class']}-{result['maximum_images_per_class']} images/class)"
        )
    print(f"  - Exact duplicate groups: {len(report['duplicate_groups'])}")
    print(f"  - Cross-split exact duplicate groups: {len(report['cross_split_duplicate_groups'])}")
    for image_hash, locations in list(report["duplicate_groups"].items())[:5]:
        print(f"    - {image_hash}: {[item['path'] for item in locations]}")
    print("\nNote: exact file hashes do not detect near-duplicates or images from the same patient/source.")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved audit summary to {args.output_json}")


if __name__ == "__main__":
    main()
