import csv
import io
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUT_FIG_DIR = BASE_DIR / "figures_saptamana_2"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

METRICS = ["image_AUROC", "image_F1Score", "pixel_AUROC", "pixel_AUPRO"]
METRIC_LABELS = {
    "image_AUROC": "Image AUROC",
    "image_F1Score": "Image F1",
    "pixel_AUROC": "Pixel AUROC",
    "pixel_AUPRO": "Pixel AUPRO",
}


def find_results_file(candidates: list[str]) -> Path:
    for name in candidates:
        p = BASE_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Nu am găsit niciun fișier dintre: {candidates} în {BASE_DIR}")


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rows[obj["category"]] = obj
    return rows


def save_csv_tables(padim: dict[str, dict], patchcore: dict[str, dict]):
    categories = sorted(set(padim.keys()) | set(patchcore.keys()))
    per_cat_path = BASE_DIR / "comparison_mvtec_15cls.csv"

    fieldnames = [
        "category",
        "padim_fit_sec", "patchcore_fit_sec",
        "padim_test_sec", "patchcore_test_sec",
        "padim_vram_gb", "patchcore_vram_gb",
    ]
    for m in METRICS:
        fieldnames.extend([f"padim_{m}", f"patchcore_{m}", f"diff_{m}"])

    with open(per_cat_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cat in categories:
            p_row = padim.get(cat, {})
            c_row = patchcore.get(cat, {})
            rec = {
                "category": cat,
                "padim_fit_sec": p_row.get("fit_sec"),
                "patchcore_fit_sec": c_row.get("fit_sec"),
                "padim_test_sec": p_row.get("test_sec"),
                "patchcore_test_sec": c_row.get("test_sec"),
                "padim_vram_gb": p_row.get("peak_vram_gb"),
                "patchcore_vram_gb": c_row.get("peak_vram_gb"),
            }
            for m in METRICS:
                pv = p_row.get(m)
                cv = c_row.get(m)
                rec[f"padim_{m}"] = pv
                rec[f"patchcore_{m}"] = cv
                rec[f"diff_{m}"] = round(cv - pv, 4) if (pv is not None and cv is not None) else None
            writer.writerow(rec)

    summary_path = BASE_DIR / "comparison_mvtec_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "padim_mean", "patchcore_mean", "diff_pc_minus_padim"])
        writer.writeheader()
        for m in METRICS:
            p_vals = [padim[c][m] for c in categories if c in padim and m in padim[c]]
            c_vals = [patchcore[c][m] for c in categories if c in patchcore and m in patchcore[c]]
            pm = round(float(np.mean(p_vals)), 4) if p_vals else None
            cm = round(float(np.mean(c_vals)), 4) if c_vals else None
            writer.writerow({
                "metric": m,
                "padim_mean": pm,
                "patchcore_mean": cm,
                "diff_pc_minus_padim": round(cm - pm, 4) if (pm is not None and cm is not None) else None,
            })

    print(f"[OK] Tabele salvate: {per_cat_path.name} și {summary_path.name}")


def plot_per_category_metrics(padim: dict[str, dict], patchcore: dict[str, dict]):
    categories = sorted(set(padim.keys()) | set(patchcore.keys()))
    x = np.arange(len(categories))
    width = 0.38

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    axes = axes.flatten()

    for ax, m in zip(axes, METRICS):
        p_vals = [padim.get(c, {}).get(m, np.nan) for c in categories]
        c_vals = [patchcore.get(c, {}).get(m, np.nan) for c in categories]

        ax.bar(x - width / 2, p_vals, width, label="PaDiM (ResNet18)", color="#4C78A8")
        ax.bar(x + width / 2, c_vals, width, label="PatchCore (1%)", color="#F58518")

        ax.set_title(METRIC_LABELS[m], fontsize=12, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True)

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(categories, rotation=35, ha="right")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(categories, rotation=35, ha="right")

    fig.suptitle("MVTec AD (15 clase): PaDiM (ResNet18) vs. PatchCore (1% coreset)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_file = OUT_FIG_DIR / "fig1_metrics_per_category.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[OK] Salvat {out_file.name}")


def plot_summary_and_resources(padim: dict[str, dict], patchcore: dict[str, dict]):
    categories = sorted(set(padim.keys()) | set(patchcore.keys()))
    x = np.arange(len(categories))
    width = 0.38

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.2))

    # 1) Medii globale
    m_keys = METRICS
    m_names = [METRIC_LABELS[k] for k in m_keys]
    p_means = [float(np.mean([padim[c][k] for c in categories if c in padim])) for k in m_keys]
    c_means = [float(np.mean([patchcore[c][k] for c in categories if c in patchcore])) for k in m_keys]
    mx = np.arange(len(m_names))
    ax1.bar(mx - 0.18, p_means, 0.36, label="PaDiM", color="#4C78A8")
    ax1.bar(mx + 0.18, c_means, 0.36, label="PatchCore 1%", color="#F58518")
    ax1.set_xticks(mx)
    ax1.set_xticklabels(m_names, rotation=20, ha="right")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("Media pe cele 15 clase", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right")

    # 2) Timp total (fit + test) per clasă
    p_tot_t = [padim.get(c, {}).get("fit_sec", 0.0) + padim.get(c, {}).get("test_sec", 0.0) for c in categories]
    c_tot_t = [patchcore.get(c, {}).get("fit_sec", 0.0) + patchcore.get(c, {}).get("test_sec", 0.0) for c in categories]
    ax2.bar(x - width / 2, p_tot_t, width, label="PaDiM", color="#4C78A8")
    ax2.bar(x + width / 2, c_tot_t, width, label="PatchCore 1%", color="#F58518")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Secunde (fit + test)")
    ax2.set_title("Durată rulare per clasă", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    # 3) Peak VRAM per clasă
    p_vram = [padim.get(c, {}).get("peak_vram_gb", np.nan) for c in categories]
    c_vram = [patchcore.get(c, {}).get("peak_vram_gb", np.nan) for c in categories]
    ax3.bar(x - width / 2, p_vram, width, label="PaDiM", color="#4C78A8")
    ax3.bar(x + width / 2, c_vram, width, label="PatchCore 1%", color="#F58518")
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax3.set_ylabel("Peak VRAM (GB)")
    ax3.set_title("Consum maxim VRAM per clasă", fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend()

    fig.tight_layout()
    out_file = OUT_FIG_DIR / "fig2_summary_and_resources.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[OK] Salvat {out_file.name}")


def load_npy_from_zip(zf: zipfile.ZipFile, rel_suffix: str) -> np.ndarray | None:
    for name in zf.namelist():
        if name.endswith(rel_suffix):
            return np.load(io.BytesIO(zf.read(name)))
    return None


def plot_qualitative_maps():
    p_zip_path = BASE_DIR / "maps_padim_r18.zip"
    c_zip_path = BASE_DIR / "maps_patchcore_1pct.zip"
    if not (p_zip_path.exists() and c_zip_path.exists()):
        print("[INFO] Lipsesc arhivele .zip — sar peste figura calitativă.")
        return

    sample_cats = ["bottle", "cable", "hazelnut", "pill", "carpet", "zipper"]
    fig, axes = plt.subplots(len(sample_cats), 2, figsize=(10, 15))

    with zipfile.ZipFile(p_zip_path, "r") as zp, zipfile.ZipFile(c_zip_path, "r") as zc:
        p_maps = sorted(n for n in zp.namelist() if n.endswith("__map.npy"))
        c_maps = sorted(n for n in zc.namelist() if n.endswith("__map.npy"))

        for row_idx, cat in enumerate(sample_cats):
            p_match = next((n for n in p_maps if f"/{cat}/" in n and "/good__" not in n), None) or next(
                (n for n in p_maps if f"/{cat}/" in n), None
            )
            c_match = next((n for n in c_maps if f"/{cat}/" in n and "/good__" not in n), None) or next(
                (n for n in c_maps if f"/{cat}/" in n), None
            )

            ax_p, ax_c = axes[row_idx, 0], axes[row_idx, 1]
            if p_match:
                arr_p = np.load(io.BytesIO(zp.read(p_match))).squeeze()
                im_p = ax_p.imshow(arr_p, cmap="jet")
                ax_p.set_title(f"PaDiM | {Path(p_match).name}", fontsize=9)
                plt.colorbar(im_p, ax=ax_p, fraction=0.046, pad=0.04)
            else:
                ax_p.set_title(f"PaDiM | {cat} (negăsit)", fontsize=9)
            ax_p.axis("off")

            if c_match:
                arr_c = np.load(io.BytesIO(zc.read(c_match))).squeeze()
                im_c = ax_c.imshow(arr_c, cmap="jet")
                ax_c.set_title(f"PatchCore 1% | {Path(c_match).name}", fontsize=9)
                plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)
            else:
                ax_c.set_title(f"PatchCore 1% | {cat} (negăsit)", fontsize=9)
            ax_c.axis("off")

    fig.suptitle("Hărți de anomalie (.npy): PaDiM vs. PatchCore (1% coreset)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_file = OUT_FIG_DIR / "fig3_qualitative_maps_grid.png"
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[OK] Salvat {out_file.name}")


def main():
    padim_file = find_results_file(["mvtec_padim_r18.jsonl", "mvtec_padim_r18.json"])
    patchcore_file = find_results_file(["mvtec_patchcore_1pct.jsonl", "mvtec_patchcore_1pct.json"])

    padim = load_jsonl(padim_file)
    patchcore = load_jsonl(patchcore_file)

    save_csv_tables(padim, patchcore)
    plot_per_category_metrics(padim, patchcore)
    plot_summary_and_resources(padim, patchcore)
    plot_qualitative_maps()


if __name__ == "__main__":
    main()