import argparse
import json
from pathlib import Path
from typing import List, Dict, Any


def build_from_dir(src: Path) -> List[Dict[str, Any]]:
    if not src.exists():
        raise SystemExit(f"missing directory: {src}")
    entries = []
    for p in sorted(src.glob("*.jpg")):
        fn = p.name
        num = fn.split(".")[0].lstrip("0")
        image_id = int(num) if num else 0
        url = f"http://images.cocodataset.org/test2017/{fn}"
        entries.append({"file_name": fn, "url": url, "id": image_id, "captions": []})
    return entries


def build_from_annotations(
    ann_path: Path, split: str, limit: int = 0
) -> List[Dict[str, Any]]:
    if not ann_path.exists():
        raise SystemExit(f"missing annotations file: {ann_path}")

    data = json.load(open(ann_path))
    captions_by_id: Dict[int, List[str]] = {}
    for ann in data.get("annotations", []):
        captions_by_id.setdefault(ann["image_id"], []).append(ann["caption"])

    entries: List[Dict[str, Any]] = []
    for img in data.get("images", []):
        url = img.get("coco_url")
        if not url:
            continue
        image_id = int(img["id"])
        entry = {
            "file_name": img["file_name"],
            "url": url,
            "id": image_id,
            "captions": captions_by_id.get(image_id, []),
            "split": split,
        }
        entries.append(entry)
        if limit and len(entries) >= limit:
            break
    return entries


def main():
    parser = argparse.ArgumentParser(description="Build coco_urls.json manifest.")
    parser.add_argument(
        "--split",
        choices=["test", "val", "train"],
        default="val",
        help="Which COCO split to use for the manifest.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of entries (0 = all).",
    )
    args = parser.parse_args()

    root = Path(".")
    out = root / "data/coco_urls.json"

    if args.split == "test":
        entries = build_from_dir(root / "data/test2017")
    else:
        ann_file = root / "data" / "annotations" / f"captions_{args.split}2017.json"
        entries = build_from_annotations(ann_file, args.split, args.limit)

    with out.open("w") as f:
        json.dump(entries, f, indent=2)

    print(f"wrote {len(entries)} entries to {out} (split={args.split})")


if __name__ == "__main__":
    main()
