# Smoke test pe o clasă: PaDiM, PatchCore, Dinomaly (Kaggle, un singur GPU T4).
# Instalare, într-o celulă separată:  !pip install -q anomalib==2.7.1
import gc, json, time
from pathlib import Path

import torch
import anomalib.models.components.sampling.k_center_greedy as kcg
from anomalib.data import MVTecAD
from anomalib.engine import Engine
from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Score
from anomalib.models import Dinomaly, Padim, Patchcore

# PaDiM: backend-ul implicit (MAGMA) a dat eroare CUDA la inversarea matricelor
torch.backends.cuda.preferred_linalg_library("cusolver")

# PatchCore: bara tqdm produce RecursionError în notebook; se dezactivează doar afișarea
kcg.tqdm = lambda it, *args, **kwargs: it

CATEGORY = "bottle"
INPUT_DIR = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working")
DINO_STEPS = 500   # doar pentru test; rezultatele finale cer mai mulți pași


def find_root():
    """Caută folderul care conține bottle/train/good."""
    for p in INPUT_DIR.rglob(f"{CATEGORY}/train/good"):
        return p.parents[2]
    raise FileNotFoundError("Nu găsesc MVTec AD. Atașați datasetul cu Add Input.")


def make_evaluator():
    """Aceleași metrici pentru toate modelele, inclusiv AUPRO (lipsește implicit)."""
    return Evaluator(test_metrics=[
        AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
        F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
        AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
        AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
    ])


def run(name, model_cls, model_args, batch_size, engine_args):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    datamodule = MVTecAD(
        root=find_root(), category=CATEGORY,
        train_batch_size=batch_size, eval_batch_size=batch_size, num_workers=2,
        # pragul se stabilește pe 10% imagini normale din train, nu pe test
        val_split_mode="from_train", val_split_ratio=0.1, seed=42,
    )
    model = model_cls(**model_args, evaluator=make_evaluator(), visualizer=False)
    engine = Engine(accelerator="gpu", devices=1, logger=False,
                    default_root_dir=OUT_DIR / f"smoke_{name}", **engine_args)

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    t1 = time.perf_counter()
    metrics = engine.test(model=model, datamodule=datamodule)
    t2 = time.perf_counter()

    result = {
        "model": name,
        "fit_sec": round(t1 - t0, 1),
        "test_sec": round(t2 - t1, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        **{k: round(float(v), 4) for k, v in metrics[0].items()},
    }
    print(result)
    with open(OUT_DIR / "smoke_results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0))
    run("padim_r18", Padim, {"backbone": "resnet18"}, 32, {})
    run("patchcore_1pct", Patchcore, {"coreset_sampling_ratio": 0.01}, 16, {})
    run("dinomaly_vits", Dinomaly,
        {"encoder_name": "vit_small_patch14_reg4_dinov2"}, 8,
        # validare o singură dată, la final, ca timpul de antrenare să fie realist
        {"max_steps": DINO_STEPS, "val_check_interval": DINO_STEPS,
         "check_val_every_n_epoch": None})
