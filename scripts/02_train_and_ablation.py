import argparse
import json
import platform
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import ultralytics
import yaml
from ultralytics import RTDETR, YOLO

try:
    from ultralytics.utils.torch_utils import get_flops
except Exception:
    get_flops = None

MODELS = {
    "YOLOv5n":   (YOLO,   "yolov5nu.pt"),
    "YOLOv8n":   (YOLO,   "yolov8n.pt"),
    "YOLOv8s":   (YOLO,   "yolov8s.pt"),
    "YOLOv8m":   (YOLO,   "yolov8m.pt"),
    "YOLOv10n":  (YOLO,   "yolov10n.pt"),
    "YOLOv11n":  (YOLO,   "yolo11n.pt"),
    "RT-DETR-l": (RTDETR, "rtdetr-l.pt"),
}


def get_params_and_flops(model, imgsz: int = 640):
    params = sum(p.numel() for p in model.model.parameters())
    flops = None
    try:
        info = model.model.info(verbose=False)
        if isinstance(info, (tuple, list)) and len(info) >= 4:
            flops = info[3]
    except Exception:
        pass
    if not flops and get_flops is not None:
        try:
            flops = get_flops(model.model, imgsz=imgsz)
        except Exception:
            flops = None
    return round(params / 1e6, 2), (round(float(flops), 1) if flops else None)


def save_env_info(out_dir: Path):
    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    (out_dir / "env_info.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    return env_info


def run_benchmark(dataset_dir: Path, out_dir: Path, epochs: int, batch: int, imgsz: int, seed: int):
    dataset_yaml = dataset_dir / "data_clean.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Config not found: {dataset_yaml}")

    t3_path = out_dir / "table3_models_test.csv"
    t4_path = out_dir / "table4_per_class_test.csv"
    table3_rows = pd.read_csv(t3_path).to_dict("records") if t3_path.exists() else []
    table4_rows = pd.read_csv(t4_path).to_dict("records") if t4_path.exists() else []
    done_models = {r["model"] for r in table3_rows}

    for model_name, (model_cls, weights) in MODELS.items():
        cm_check = out_dir / f"{model_name}_test" / "confusion_matrix_raw.csv"
        pt_check = out_dir / model_name / "weights" / "best.pt"
        if model_name in done_models and cm_check.exists() and pt_check.exists():
            print(f"[skip] {model_name} already completed.")
            continue

        print(f"\n{'=' * 60}\nTraining and evaluating: {model_name} ({weights})\n{'=' * 60}")
        model = model_cls(weights)

        train_res = model.train(
            data=str(dataset_yaml),
            epochs=epochs,
            imgsz=imgsz,
            patience=0,
            batch=batch,
            seed=seed,
            project=str(out_dir),
            name=model_name,
            exist_ok=True,
        )

        best_pt = Path(train_res.save_dir) / "weights" / "best.pt"
        best_model = model_cls(str(best_pt))
        params_m, flops_g = get_params_and_flops(best_model, imgsz=imgsz)

        test_res = best_model.val(
            data=str(dataset_yaml),
            split="test",
            imgsz=imgsz,
            batch=1,
            project=str(out_dir),
            name=f"{model_name}_test",
            exist_ok=True,
            plots=True,
        )

        test_dir = Path(test_res.save_dir)
        cm = test_res.confusion_matrix.matrix
        cls_names = [test_res.names[i] for i in sorted(test_res.names.keys())] + ["background"]
        pd.DataFrame(cm, index=cls_names, columns=cls_names).to_csv(test_dir / "confusion_matrix_raw.csv")

        curves_data = {}
        for attr in ("px", "p_curve", "r_curve", "f1_curve", "prec_values"):
            val = getattr(test_res.box, attr, None)
            if val is not None:
                curves_data[attr] = np.array(val)
        if curves_data:
            np.savez(test_dir / "curves_data.npz", **curves_data)

        mp, mr = float(test_res.box.mp), float(test_res.box.mr)
        f1_arr = getattr(test_res.box, "f1", [])
        f1_mean = float(np.mean(f1_arr)) if len(f1_arr) else (2 * mp * mr / max(mp + mr, 1e-9))
        speed = test_res.speed

        table3_rows = [r for r in table3_rows if r["model"] != model_name]
        table4_rows = [r for r in table4_rows if r["model"] != model_name]

        table3_rows.append({
            "model": model_name,
            "params_M": params_m,
            "GFLOPs": flops_g,
            "Precision": round(mp, 4),
            "Recall": round(mr, 4),
            "F1_max": round(f1_mean, 4),
            "mAP50": round(float(test_res.box.map50), 4),
            "mAP50_95": round(float(test_res.box.map), 4),
            "preprocess_ms": round(speed.get("preprocess", 0), 2),
            "inference_ms": round(speed.get("inference", 0), 2),
            "postprocess_ms": round(speed.get("postprocess", 0), 2),
            "total_ms": round(
                speed.get("preprocess", 0) + speed.get("inference", 0) + speed.get("postprocess", 0), 2
            ),
        })

        for i, cname in sorted(test_res.names.items()):
            p_i, r_i, ap50_i, ap_i = test_res.box.class_result(i)
            table4_rows.append({
                "model": model_name,
                "class": cname,
                "Precision": round(float(p_i), 4),
                "Recall": round(float(r_i), 4),
                "F1": round(float(f1_arr[i]), 4) if i < len(f1_arr) else None,
                "mAP50": round(float(ap50_i), 4),
                "mAP50_95": round(float(ap_i), 4),
            })

        pd.DataFrame(table3_rows).to_csv(t3_path, index=False)
        pd.DataFrame(table4_rows).to_csv(t4_path, index=False)
        done_models.add(model_name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return table3_rows


def run_leakage_ablation(
    dataset_dir: Path, out_dir: Path, table3_rows: list, epochs: int, batch: int, imgsz: int, seed: int
):
    abl_json_path = out_dir / "ablation_leakage.json"
    if abl_json_path.exists():
        print("\n[skip] Leakage ablation already completed.")
        return

    print(f"\n{'=' * 60}\nLeakage ablation: random frame-level split (YOLOv8s)\n{'=' * 60}")
    dataset_yaml = dataset_dir / "data_clean.yaml"

    with tempfile.TemporaryDirectory(prefix="ablation_frame_split_") as tmp_dir:
        abl_dir = Path(tmp_dir)
        for s in ("train", "val", "test"):
            (abl_dir / "images" / s).mkdir(parents=True, exist_ok=True)
            (abl_dir / "labels" / s).mkdir(parents=True, exist_ok=True)

        all_imgs = sorted(p for p in (dataset_dir / "images").rglob("*") if p.is_file())
        rng = random.Random(seed)
        rng.shuffle(all_imgs)

        n_te = len(list((dataset_dir / "images" / "test").glob("*")))
        n_va = len(list((dataset_dir / "images" / "val").glob("*")))

        for idx, img_p in enumerate(all_imgs):
            sp = "test" if idx < n_te else ("val" if idx < n_te + n_va else "train")
            lbl_p = dataset_dir / "labels" / img_p.parent.name / f"{img_p.stem}.txt"
            shutil.copy2(img_p, abl_dir / "images" / sp / img_p.name)
            if lbl_p.exists():
                shutil.copy2(lbl_p, abl_dir / "labels" / sp / lbl_p.name)

        abl_yaml = abl_dir / "data_ablation.yaml"
        with open(dataset_yaml, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)
        base_cfg["path"] = str(abl_dir)
        with open(abl_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(base_cfg, f, sort_keys=False, allow_unicode=True)

        abl_model = YOLO("yolov8s.pt")
        abl_train = abl_model.train(
            data=str(abl_yaml),
            epochs=epochs,
            imgsz=imgsz,
            patience=0,
            batch=batch,
            seed=seed,
            project=str(out_dir),
            name="Ablation_YOLOv8s_frame_split",
            exist_ok=True,
        )
        abl_best = YOLO(str(Path(abl_train.save_dir) / "weights" / "best.pt"))
        abl_test = abl_best.val(
            data=str(abl_yaml),
            split="test",
            imgsz=imgsz,
            batch=1,
            project=str(out_dir),
            name="Ablation_YOLOv8s_frame_split_test",
            exist_ok=True,
            plots=False,
        )

    v8s_row = next(r for r in table3_rows if r["model"] == "YOLOv8s")
    abl_mp, abl_mr = float(abl_test.box.mp), float(abl_test.box.mr)
    abl_f1_arr = getattr(abl_test.box, "f1", [])
    abl_f1 = float(np.mean(abl_f1_arr)) if len(abl_f1_arr) else (2 * abl_mp * abl_mr / max(abl_mp + abl_mr, 1e-9))

    ablation_summary = {
        "model": "YOLOv8s",
        "video_level_test": {k: v8s_row[k] for k in ("Precision", "Recall", "F1_max", "mAP50", "mAP50_95")},
        "frame_level_test": {
            "Precision": round(abl_mp, 4),
            "Recall": round(abl_mr, 4),
            "F1_max": round(abl_f1, 4),
            "mAP50": round(float(abl_test.box.map50), 4),
            "mAP50_95": round(float(abl_test.box.map), 4),
        },
    }
    abl_json_path.write_text(json.dumps(ablation_summary, indent=2), encoding="utf-8")
    print("Ablation summary:", json.dumps(ablation_summary, indent=2))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Benchmark guitar type detectors and run leakage ablation.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Directory containing data_clean.yaml")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save runs and summary tables")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ablation", action="store_true", help="Skip frame-level leakage ablation study")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("Environment:", save_env_info(args.out_dir))

    table3_rows = run_benchmark(args.dataset_dir, args.out_dir, args.epochs, args.batch, args.imgsz, args.seed)
    if not args.skip_ablation:
        run_leakage_ablation(args.dataset_dir, args.out_dir, table3_rows, args.epochs, args.batch, args.imgsz, args.seed)

    print("\nTest benchmark summary:")
    print(pd.read_csv(args.out_dir / "table3_models_test.csv").to_string(index=False))


if __name__ == "__main__":
    main()