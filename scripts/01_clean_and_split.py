import argparse
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def img_to_label(img_path: Path) -> Path:
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        cand = Path(*parts).with_suffix(".txt")
        if cand.exists():
            return cand
    return img_path.with_suffix(".txt")


def extract_video_id(stem: str) -> str:
    return re.sub(r"(_x\d+|_\d+ms|_frame_?\d+|_\d{4,})$", "", stem)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def clip_yolo_boxes(lbl_path: Path):
    fixed_lines, classes, was_clipped = [], [], False
    if not lbl_path.exists():
        return fixed_lines, classes, was_clipped

    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
            nx1, ny1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
            nx2, ny2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
            if max(abs(nx1 - x1), abs(ny1 - y1), abs(nx2 - x2), abs(ny2 - y2)) > 1e-4:
                was_clipped = True
            nw, nh = nx2 - nx1, ny2 - ny1
            if nw <= 0.01 or nh <= 0.01:
                continue
            fixed_lines.append(f"{cid} {(nx1 + nx2) / 2:.6f} {(ny1 + ny2) / 2:.6f} {nw:.6f} {nh:.6f}")
            classes.append(cid)

    return fixed_lines, classes, was_clipped


def main(raw_dir: Path, out_dir: Path, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42):
    yaml_files = list(raw_dir.rglob("data.yaml"))
    if not yaml_files:
        raise FileNotFoundError(f"data.yaml not found in {raw_dir}")

    with open(yaml_files[0], "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    names = raw_cfg["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    all_imgs = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)

    cleaning_log = {
        "raw_total_images": len(all_imgs),
        "dropped_no_label": 0,
        "dropped_exact_md5": 0,
        "dropped_cross_video_near_dup": 0,
        "dropped_same_video_frozen": 0,
        "dropped_single_frame": 0,
        "clipped_boxes_frames": 0,
    }

    seen_md5 = set()
    seen_dhash_vid = []
    records = []

    for img_p in all_imgs:
        vid_id = extract_video_id(img_p.stem)
        fixed_lines, cids, clipped = clip_yolo_boxes(img_to_label(img_p))
        if not fixed_lines:
            cleaning_log["dropped_no_label"] += 1
            continue

        md5 = hashlib.md5(img_p.read_bytes()).hexdigest()
        if md5 in seen_md5:
            cleaning_log["dropped_exact_md5"] += 1
            continue

        with Image.open(img_p) as im:
            w_px, h_px = im.size
            dh = compute_dhash(im)

        if any(prev_vid != vid_id and bin(dh ^ prev_dh).count("1") <= 2 for prev_dh, prev_vid in seen_dhash_vid):
            cleaning_log["dropped_cross_video_near_dup"] += 1
            continue

        if any(prev_vid == vid_id and dh == prev_dh for prev_dh, prev_vid in seen_dhash_vid):
            cleaning_log["dropped_same_video_frozen"] += 1
            continue

        seen_md5.add(md5)
        seen_dhash_vid.append((dh, vid_id))
        if clipped:
            cleaning_log["clipped_boxes_frames"] += 1

        records.append({
            "img_path": img_p,
            "video_id": vid_id,
            "main_class": names[cids[0]],
            "fixed_lines": fixed_lines,
            "img_w": w_px,
            "img_h": h_px,
        })

    videos = defaultdict(list)
    for r in records:
        videos[r["video_id"]].append(r)

    clean_videos = {}
    for vid, items in videos.items():
        if len(items) < 2:
            cleaning_log["dropped_single_frame"] += len(items)
            continue
        cls_counts = pd.Series([x["main_class"] for x in items]).value_counts()
        clean_videos[vid] = {"class": cls_counts.index[0], "items": items}

    rng = random.Random(seed)
    by_class = defaultdict(list)
    for vid, info in sorted(clean_videos.items()):
        by_class[info["class"]].append(vid)

    split_assign = {}
    for _, vid_list in sorted(by_class.items()):
        rng.shuffle(vid_list)
        n = len(vid_list)
        n_test = max(1, round(n * test_ratio))
        n_val = max(1, round(n * val_ratio))
        for v in vid_list[:n_test]:
            split_assign[v] = "test"
        for v in vid_list[n_test:n_test + n_val]:
            split_assign[v] = "val"
        for v in vid_list[n_test + n_val:]:
            split_assign[v] = "train"

    shutil.rmtree(out_dir, ignore_errors=True)
    for s in ("train", "val", "test"):
        (out_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

    bbox_rows = []
    summary = {
        s: {
            "total_images": 0,
            "unique_videos": 0,
            "images_per_class": {n: 0 for n in names.values()},
            "videos_per_class": {n: 0 for n in names.values()},
        }
        for s in ("train", "val", "test")
    }
    resolutions = defaultdict(int)

    for idx_v, (vid, info) in enumerate(sorted(clean_videos.items())):
        sp = split_assign[vid]
        cname = info["class"]
        summary[sp]["unique_videos"] += 1
        summary[sp]["videos_per_class"][cname] += 1

        for idx_f, item in enumerate(info["items"]):
            safe_name = f"v{idx_v:03d}_f{idx_f:03d}"
            ext = item["img_path"].suffix.lower()
            shutil.copy2(item["img_path"], out_dir / "images" / sp / f"{safe_name}{ext}")
            (out_dir / "labels" / sp / f"{safe_name}.txt").write_text(
                "\n".join(item["fixed_lines"]) + "\n", encoding="utf-8"
            )

            summary[sp]["total_images"] += 1
            summary[sp]["images_per_class"][cname] += 1
            resolutions[f"{item['img_w']}x{item['img_h']}"] += 1

            for ln in item["fixed_lines"]:
                p = ln.split()
                cid = int(p[0])
                xc, yc, bw, bh = map(float, p[1:5])
                bbox_rows.append({
                    "split": sp,
                    "class": names[cid],
                    "video_id": vid,
                    "safe_name": safe_name,
                    "img_w": item["img_w"],
                    "img_h": item["img_h"],
                    "rel_w": bw,
                    "rel_h": bh,
                    "rel_area": bw * bh,
                    "aspect_ratio": (bw * item["img_w"]) / max(bh * item["img_h"], 1e-6),
                })

    clean_cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    with open(out_dir / "data_clean.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(clean_cfg, f, sort_keys=False, allow_unicode=True)

    passport = {
        "cleaning_log": cleaning_log,
        "splits": summary,
        "resolutions": dict(sorted(resolutions.items(), key=lambda x: -x[1])),
    }
    (out_dir / "dataset_passport.json").write_text(
        json.dumps(passport, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(bbox_rows).to_csv(out_dir / "bbox_stats.csv", index=False)

    print(json.dumps({"cleaning_log": cleaning_log, "splits": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and video-level split YOLO guitar dataset.")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Path to unzipped CVAT YOLO export")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for cleaned dataset")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args.raw_dir, args.out_dir, args.val_ratio, args.test_ratio, args.seed)