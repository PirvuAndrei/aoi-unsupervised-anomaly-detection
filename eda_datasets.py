"""Numără imaginile și rezoluțiile pe clase pentru MVTec AD și VisA (1cls).

Utilizare:
  python eda_datasets.py --mvtec <folder cu bottle/, cable/...> --visa <folder cu candle/, capsules/...>
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from PIL import Image

EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def images(folder):
    return [p for p in folder.rglob("*") if p.suffix.lower() in EXT] if folder.is_dir() else []


def scan(name, root):
    rows = []
    for cls in sorted(Path(root).iterdir()):
        if not (cls / "train" / "good").is_dir():
            continue
        train = images(cls / "train" / "good")
        good = images(cls / "test" / "good")
        test = images(cls / "test")
        sizes = Counter()
        for p in train + test:
            with Image.open(p) as im:
                sizes[im.size] += 1
        rows.append({
            "dataset": name,
            "clasa": cls.name,
            "train_normale": len(train),
            "test_normale": len(good),
            "test_defecte": len(test) - len(good),
            "masti": len(images(cls / "ground_truth")),
            "rezolutii_LxH": "; ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common()),
        })
    if not rows:
        raise SystemExit(f"Nu am găsit clase cu train/good în {root}")
    total = {"dataset": name, "clasa": "TOTAL", "rezolutii_LxH": ""}
    for key in ("train_normale", "test_normale", "test_defecte", "masti"):
        total[key] = sum(r[key] for r in rows)
    return rows + [total]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvtec")
    ap.add_argument("--visa")
    ap.add_argument("--out", default="eda_datasets.csv")
    args = ap.parse_args()
    rows = []
    for name, root in (("MVTec AD", args.mvtec), ("VisA", args.visa)):
        if root:
            rows += scan(name, root)
    if not rows:
        ap.error("dați --mvtec și/sau --visa")
    fields = ["dataset", "clasa", "train_normale", "test_normale", "test_defecte", "masti", "rezolutii_LxH"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(" | ".join(str(r[k]) for k in fields))


if __name__ == "__main__":
    main()
