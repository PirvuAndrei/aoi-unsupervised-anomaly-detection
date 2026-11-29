# Detecția și localizarea anomaliilor fără defecte etichetate

PaDiM, PatchCore și Dinomaly pe MVTec AD și VisA.
Echipa: Pirvu Andrei-Cătălin, Cercelaru Constantin-Cătălin.

## Stadiu: Săptămâna 1 (test de fezabilitate)

| Fișier | Conținut |
|---|---|
| `smoke_test_kaggle.py` | PaDiM, PatchCore și Dinomaly pe clasa `bottle` |
| `smoke_results.jsonl` | rezultatele testului |
| `eda_datasets.py` | numărul de imagini și rezoluțiile pe clase |
| `eda_datasets.csv` | rezultatul analizei |
| `02-prepare-visa-1cls.ipynb` | pregătirea VisA și analiza datelor (Kaggle) |

## Mediu

Kaggle Notebooks, GPU NVIDIA Tesla T4 (o placă per rulare), Python 3.13, `anomalib==2.7.1`.

## Date

- MVTec AD, copie Kaggle `ipythonx/mvtec-ad`. Sursa oficială: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- VisA, split oficial `1cls`: https://github.com/amazon-science/spot-diff
  (reorganizat cu `prepare_data/prepare_visa.py` din repo-ul Dinomaly).

| Set | Clase | Train normale | Test normale | Test defecte |
|---|---|---|---|---|
| MVTec AD | 15 | 3629 | 467 | 1258 |
| VisA | 12 | 8659 | 962 | 1200 |

## Rulare pe Kaggle

1. Notebook cu GPU T4, Internet pornit, MVTec AD atașat cu Add Input.
2. `!pip install -q anomalib==2.7.1`
3. Rulați conținutul `smoke_test_kaggle.py` într-o celulă.

Analiza datelor:

    python eda_datasets.py --mvtec <folder_MVTec> --visa <folder_visa_pytorch> --out eda_datasets.csv

## Setări

| Model | Backbone | Intrare | Antrenare |
|---|---|---|---|
| PaDiM | ResNet18 | redimensionare 256x256 | o trecere, batch 32 |
| PatchCore | WideResNet50-2, coreset 1% | redimensionare 256x256 | o trecere, batch 16 |
| Dinomaly (anomalib) | DINOv2 ViT-Small | 448x448, decupare 392x392 | 500 pași, batch 8 |

Pragul pentru F1 este scorul maxim pe 10% imagini normale puse deoparte din train (seed 42).

## Rezultate pe `bottle`

| Model | Image-AUROC | Image-F1 | Pixel-AUROC | AUPRO | Antrenare (s) | Test (s) | VRAM (GB) |
|---|---|---|---|---|---|---|---|
| PaDiM | 0.9929 | 0.9760 | 0.9721 | 0.9123 | 13.9 | 6.1 | 0.92 |
| PatchCore | 1.0000 | 1.0000 | 0.9839 | 0.9390 | 12.6 | 4.7 | 3.64 |
| Dinomaly | 1.0000 | 0.9844 | 0.9805 | 0.9612 | 237.3 | 6.2 | 3.52 |

**Limitări:** o singură clasă și o singură rulare; Dinomaly antrenat doar 500 de pași;
preprocesarea diferă între modele, deci comparația nu este strict echivalentă.
Timpul de antrenare include și etapa de validare.

## Modificări necesare

- PaDiM: eroare CUDA în MAGMA la inversarea matricelor; se folosește backend-ul `cusolver`.
- PatchCore: `RecursionError` în notebook; bara de progres `tqdm` este dezactivată (calculul nu se schimbă).

## Repo oficial Dinomaly

Test de compatibilitate pe Kaggle cu `guojiajeremy/Dinomaly` (instalat suplimentar `ptflops`):
ViT-Small, toate cele 15 clase MVTec AD (3629 imagini), 20 de iterații finalizate
(loss 0.5853). Nu s-au calculat metrici.


