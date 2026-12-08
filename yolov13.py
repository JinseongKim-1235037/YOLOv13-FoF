import os
import io
import json
import time
import shutil
import contextlib
from pathlib import Path
import statistics as stats
import csv


import torch
from ultralytics import YOLO
import ultralytics


def count_params_torch(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

def try_compute_gflops_with_thop(model_module, imgsz=640):
    try:
        from thop import profile
        m = model_module
        dev = next(m.parameters()).device
        dummy = torch.zeros(1, 3, imgsz, imgsz, device=dev)
        m.eval()
        with torch.no_grad():
            macs, _ = profile(m, inputs=(dummy,), verbose=False)
        return macs / 1e9
    except Exception as e:
        print(f"[warn] GFLOPs 계산(thop) 실패: {e}")
        return None

def capture_model_info_text(model, imgsz=640):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            model.info(detailed=True, verbose=True, imgsz=imgsz)
        except TypeError:
            model.info(detailed=True, verbose=True)
    return buf.getvalue()

def gpu_env_summary():
    info = {
        "torch_version": torch.__version__,
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "devices": []
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            info["devices"].append({
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "capability": torch.cuda.get_device_capability(i)
            })
    return info




model_cfg = "yolov13s.yaml"
data_yaml = "coco.yaml"


#MS COCO and VOC
'''
#n
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=256,
    imgsz=640,
    scale=0.5,
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.1,
    device="0,1,2,3",
)
'''


#s
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=256,
    imgsz=640,
    scale=0.9,
    mosaic=1.0,
    mixup=0.05,
    copy_paste=0.15,
    device="0,1,2,3",
)


'''
#l
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=128,
    imgsz=640,
    scale=0.9,
    mosaic=1.0,
    mixup=0.15,
    copy_paste=0.5,
    device="0,1,2,3",
)
'''

'''
#x
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=64,
    imgsz=640,
    scale=0.9,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.6,
    device="0,1,2,3",
)
'''

#VisDrone
'''
#n
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=64,
    imgsz=1280,
    scale=0.5,
    mosaic=1.0,
    mixup=0.0,        # COCO 동일
    copy_paste=0.0,   # COCO 0.1 → 0
    device="0,1,2,3",
)
'''
'''
#s
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=32,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.05 → 0
    copy_paste=0.0,   # COCO 0.15 → 0
    device="0,1,2,3",
)
'''

'''
#l
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=16,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.15 → 0
    copy_paste=0.0,   # COCO 0.5 → 0
    device="0,1,2,3",
)
'''

'''
#x
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=8,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.2 → 0
    copy_paste=0.0,   # COCO 0.6 → 0
    device="0,1,2,3",
)
'''

#SKU-110K
'''
#n
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=64,
    imgsz=1280,
    scale=0.5,
    mosaic=1.0,
    mixup=0.0,        # COCO 동일
    copy_paste=0.0,   # COCO 0.1 → 0 (밀집 장면)
    device="0,1,2,3",
)
'''
'''
#s
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=32,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.05 → 0
    copy_paste=0.0,   # COCO 0.15 → 0
    device="0,1,2,3",
)
'''

'''
#l
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=16,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.15 → 0
    copy_paste=0.0,   # COCO 0.5 → 0
    device="0,1,2,3",
)
'''

'''
#x
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=8,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.2 → 0
    copy_paste=0.0,   # COCO 0.6 → 0
    device="0,1,2,3",
)
'''

'''
# Checkpoint 파일을 사용해 재시작 해야한다면 해당 코드를 실행
CHECKPOINT_PATH = "yolov13-main/runs/detect/train/weights/last.pt" #경로는 개인 설정

model_cfg = "yolov13l.yaml"
data_yaml = "SKU-110K.yaml"
train_args = dict(
    data=data_yaml,
    epochs=600,
    batch=16,
    imgsz=1280,
    scale=0.9,
    mosaic=1.0,
    mixup=0.0,        # COCO 0.15 → 0
    copy_paste=0.0,   # COCO 0.5 → 0
    device="0,1,2,3",
)


checkpoint_info = None
is_resumed = False


checkpoint_file = Path(CHECKPOINT_PATH)
if checkpoint_file.exists():
    print(f"\n{'='*60}")
    print(f"[INFO] Checkpoint 파일 발견: {CHECKPOINT_PATH}")
    print(f"{'='*60}")

    try:
        ckpt = torch.load(CHECKPOINT_PATH, map_location='cpu')
        checkpoint_info = {
            "epoch": ckpt.get('epoch', -1),
            "best_fitness": ckpt.get('best_fitness', None),
            "date": ckpt.get('date', 'unknown')
        }
        print(f"  - 이전 Epoch: {checkpoint_info['epoch']}")
        print(f"  - Best Fitness: {checkpoint_info['best_fitness']}")
        print(f"  - 저장 날짜: {checkpoint_info['date']}")
    except Exception as e:
        print(f"  - Checkpoint 정보 읽기 실패 (훈련은 계속됨): {e}")

    print(f"{'='*60}")
    print("[INFO] Checkpoint로부터 훈련을 재개합니다...")
    print()


    model = YOLO(CHECKPOINT_PATH)

    # resume 플래그 설정 - 이전 훈련 상태(optimizer, scheduler 등)도 복원
    train_args['resume'] = True
    is_resumed = True

else:
    print(f"\n{'='*60}")
    print(f"[INFO] Checkpoint 파일이 없습니다: {CHECKPOINT_PATH}")
    print(f"[INFO] 새로운 모델로 훈련을 시작합니다: {model_cfg}")
    print(f"{'='*60}\n")

    model = YOLO(model_cfg)
    train_args['resume'] = False
'''



model = YOLO(model_cfg)
core = model.model if hasattr(model, "model") else model



param_count = count_params_torch(core)
gflops_numeric = try_compute_gflops_with_thop(core, imgsz=train_args["imgsz"])
model_info_txt = capture_model_info_text(model, imgsz=train_args["imgsz"])
env_info = gpu_env_summary()


epoch_times = []
_epoch_t0 = {"t": None}

def on_train_epoch_start(trainer):
    _epoch_t0["t"] = time.time()

def on_train_epoch_end(trainer):
    t0 = _epoch_t0["t"]
    if t0 is None:
        return
    sec = float(time.time() - t0)

    epoch_idx = int(trainer.epoch) + 1
    epoch_times.append({"epoch": epoch_idx, "seconds": sec})


if hasattr(model, "add_callback"):
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)


wall_t0 = time.time()
results = model.train(**train_args)
total_train_sec = float(time.time() - wall_t0)


run_dir = Path(str(model.trainer.save_dir))
run_dir.mkdir(parents=True, exist_ok=True)


metrics = model.val(data=data_yaml)


meta = {
    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    "project_dir": str(run_dir),
    "model_cfg": model_cfg,
    "data_yaml": data_yaml,
    "hyperparams": train_args,
    "environment": env_info,
    "model": {
        "param_count": int(param_count),
        f"gflops_{train_args['imgsz']}": gflops_numeric,
    },
    "train_time": {
        "total_seconds": total_train_sec,
        "total_hms": time.strftime("%H:%M:%S", time.gmtime(total_train_sec)),
        "per_epoch_seconds_mean": (stats.mean([e["seconds"] for e in epoch_times])
                                   if epoch_times else None),
        "per_epoch_seconds_median": (stats.median([e["seconds"] for e in epoch_times])
                                     if epoch_times else None),
        "num_epochs_measured": len(epoch_times),
    },
    "val_metrics": getattr(metrics, "results_dict", None)
}
with open(run_dir / "meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)


with open(run_dir / "model_info.txt", "w", encoding="utf-8") as f:
    f.write(model_info_txt)


if getattr(metrics, "results_dict", None) is not None:
    with open(run_dir / "val_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics.results_dict, f, ensure_ascii=False, indent=2)


results_csv = run_dir / "results.csv"
if results_csv.exists():
    shutil.copy2(results_csv, run_dir / "history.csv")


if epoch_times:
    with open(run_dir / "epoch_times.csv", "w", encoding="utf-8") as f:
        f.write("epoch,seconds\n")
        for r in epoch_times:
            f.write(f"{r['epoch']},{r['seconds']:.6f}\n")
    with open(run_dir / "epoch_times.json", "w", encoding="utf-8") as f:
        json.dump(epoch_times, f, ensure_ascii=False, indent=2)

vm = (getattr(metrics, "results_dict", {}) or {})
row = {
    "run_dir": str(run_dir),
    "model_cfg": model_cfg,
    "data_yaml": data_yaml,
    "epochs": train_args["epochs"],
    "batch": train_args["batch"],
    "imgsz": train_args["imgsz"],
    "scale": train_args["scale"],
    "mosaic": train_args["mosaic"],
    "mixup": train_args["mixup"],
    "copy_paste": train_args["copy_paste"],
    "device": train_args["device"],
    "params": int(param_count),
    f"gflops_{train_args['imgsz']}": gflops_numeric if gflops_numeric is not None else "",
    "total_train_sec": round(total_train_sec, 3),
    "per_epoch_sec_mean": round(stats.mean([e["seconds"] for e in epoch_times]), 3) if epoch_times else "",
    # 밑의 키 이름은 Ultralytics 버전에 따라 다를 수 있어 두 가지를 모두 시도
    "mAP50-95": vm.get("metrics/mAP50-95(B)") or vm.get("metrics/mAP50-95") or "",
    "mAP50": vm.get("metrics/mAP50(B)") or vm.get("metrics/mAP50") or "",
    "precision": vm.get("metrics/precision(B)") or vm.get("metrics/precision") or "",
    "recall": vm.get("metrics/recall(B)") or vm.get("metrics/recall") or "",
}

summary_csv = run_dir / "experiment_summary.csv"
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    writer.writeheader()
    writer.writerow(row)

print(f"[saved] {summary_csv}")


print("\n=== Summary ===")
print(f"Run dir                : {run_dir}")
print(f"Params (#)             : {param_count:,}")
print(f"GFLOPs (numeric)       : {gflops_numeric if gflops_numeric is not None else 'see model_info.txt'}")
print(f"Total train time (sec) : {total_train_sec:.2f}  ({time.strftime('%H:%M:%S', time.gmtime(total_train_sec))})")
print(f"Epoch times saved      : {run_dir / 'epoch_times.csv'}")
print(f"History CSV            : {results_csv if results_csv.exists() else 'results.csv not found'}")
print(f"Val metrics            : {getattr(metrics, 'results_dict', None)}")
