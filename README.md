# Detecția și localizarea anomaliilor fără defecte etichetate

PaDiM, PatchCore și Dinomaly pe MVTec AD și VisA.  
Echipa: Pirvu Andrei-Cătălin, Cercelaru Constantin-Cătălin.

---

## Stadiu: Săptămâna 1 (test de fezabilitate)

| Fișier | Conținut |
|---|---|
| `smoke_test_kaggle.py` | PaDiM, PatchCore și Dinomaly pe clasa `bottle` |
| `smoke_results.jsonl` | rezultatele testului |
| `eda_datasets.py` | numărul de imagini și rezoluțiile pe clase |
| `eda_datasets.csv` | rezultatul analizei |
| `02-prepare-visa-1cls.ipynb` | pregătirea VisA și analiza datelor (Kaggle) |

### Mediu

Kaggle Notebooks, GPU NVIDIA Tesla T4 (o placă per rulare), Python 3.13, `anomalib==2.7.1`.

### Date

- MVTec AD, copie Kaggle `ipythonx/mvtec-ad`. Sursa oficială: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- VisA, split oficial `1cls`: https://github.com/amazon-science/spot-diff  
  (reorganizat cu `prepare_data/prepare_visa.py` din repo-ul Dinomaly).

| Set | Clase | Train normale | Test normale | Test defecte |
|---|---|---|---|---|
| MVTec AD | 15 | 3629 | 467 | 1258 |
| VisA | 12 | 8659 | 962 | 1200 |

### Rulare pe Kaggle

1. Notebook cu GPU T4, Internet pornit, MVTec AD atașat cu Add Input.
2. `!pip install -q anomalib==2.7.1`
3. Rulați conținutul `smoke_test_kaggle.py` într-o celulă.

Analiza datelor:

    python eda_datasets.py --mvtec <folder_MVTec> --visa <folder_visa_pytorch> --out eda_datasets.csv

### Setări (Săptămâna 1, `bottle`)

| Model | Backbone | Intrare | Antrenare |
|---|---|---|---|
| PaDiM | ResNet18 | redimensionare 256x256 | o trecere, batch 32 |
| PatchCore | WideResNet50-2, coreset 1% | redimensionare 256x256 | o trecere, batch 16 |
| Dinomaly (`anomalib`) | DINOv2 ViT-Small | 448x448, decupare 392x392 | 500 pași, batch 8 |

Pragul pentru F1 este scorul maxim pe 10% imagini normale puse deoparte din train (seed 42).

### Rezultate pe `bottle` (Săptămâna 1)

| Model | Image-AUROC | Image-F1 | Pixel-AUROC | AUPRO | Antrenare (s) | Test (s) | VRAM (GB) |
|---|---|---|---|---|---|---|---|
| PaDiM | 0.9929 | 0.9760 | 0.9721 | 0.9123 | 13.9 | 6.1 | 0.92 |
| PatchCore | 1.0000 | 1.0000 | 0.9839 | 0.9390 | 12.6 | 4.7 | 3.64 |
| Dinomaly | 1.0000 | 0.9844 | 0.9805 | 0.9612 | 237.3 | 6.2 | 3.52 |

**Limitări:** o singură clasă și o singură rulare; Dinomaly antrenat doar 500 de pași; preprocesarea diferă între modele, deci comparația nu este strict echivalentă. Timpul de antrenare include și etapa de validare.

### Modificări necesare

- PaDiM: eroare CUDA în MAGMA la inversarea matricelor; se folosește backend-ul `cusolver`.
- PatchCore: `RecursionError` în notebook; bara de progres `tqdm` este dezactivată (calculul nu se schimbă).

### Repo oficial Dinomaly (Săptămâna 1)

Test de compatibilitate pe Kaggle cu `guojiajeremy/Dinomaly` (instalat suplimentar `ptflops`): ViT-Small, toate cele 15 clase MVTec AD (3629 imagini), 20 de iterații finalizate (loss `0.5853`). Nu s-au calculat metrici. Rularea completă (`10.000` de iterații) este descrisă mai jos, la Săptămâna 3.

---

## Stadiu: Săptămâna 2 (evaluare completă MVTec AD — PaDiM și PatchCore)

Evaluarea completă pe toate cele 15 clase din MVTec AD (`anomalib==2.7.1`, seed 42, un model separat per clasă) pentru **PaDiM (ResNet18, 100 de canale)** și **PatchCore (WideResNet50-2, coreset 1%)**.

- **Rezultate comparative:** Pe media celor 15 clase, PatchCore a depășit PaDiM (100 de canale) la toate metricile: Image-AUROC (`0.959` față de `0.835`), Image-F1 (`0.910` față de `0.689`), Pixel-AUROC (`0.978` față de `0.783`) și AUPRO (`0.920` față de `0.620`). PaDiM a avut AUPRO mai bun doar pe `carpet`, `leather` și `toothbrush`, dar a scăzut puternic pe `pill`, `screw`, `cable`, `tile` și `hazelnut` — comportament investigat în Săptămâna 3.
- **Resurse (orientativ, sesiuni T4 separate):** PaDiM a avut fit total `259.3 s`, test `143.5 s` și `1.17 GB` VRAM maxim; PatchCore a avut fit `377.4 s`, test `191.8 s` și `4.22 GB` VRAM maxim. VRAM-ul este cel alocat de PyTorch (nu consumul total al procesului), iar timpii variază cu ~20% între rulări ale aceluiași cod (notebook-ul PatchCore din repo, rulat ulterior, afișează `319.8 s` și `146.1 s`).

### Fișiere (Săptămâna 2)

| Fișier | Conținut |
|---|---|
| `saptamana 2/03-mvtec-padim.ipynb` | notebook Kaggle PaDiM (ResNet18, 100 de canale), 15 clase |
| `saptamana 2/04-mvtec-patchcore.ipynb` | notebook Kaggle PatchCore (coreset 1%), 15 clase |
| `saptamana 2/mvtec_padim_r18.json` | metricile brute PaDiM cu 100 de canale, 15 clase |
| `saptamana 2/mvtec_patchcore_1pct.jsonl` | metricile brute PatchCore (coreset 1%), 15 clase |
| `saptamana 2/comparison_mvtec_15cls.csv` | comparație per clasă (PaDiM-100 vs. PatchCore): metrici, timp, VRAM |
| `saptamana 2/comparison_mvtec_summary.csv` | mediile celor 4 metrici |
| `saptamana 2/generate_comparison_and_figs.py` | script generare tabele CSV și grafice comparative |
| `saptamana 2/figures_saptamana_2/` | grafice comparative și grilă calitativă a hărților de anomalie |

---

## Stadiu: Săptămâna 3 (diagnostic PaDiM-448 și evaluare multi-clasă Dinomaly)

PaDiM, PatchCore și Dinomaly au fost rulate pe toate cele 15 clase MVTec AD. VisA urmează.

### Rezultate pe MVTec AD, toate cele 15 clase

Medii pe cele 15 clase:

| Model | Image-AUROC | Image-F1 | Pixel-AUROC | AUPRO |
|---|---|---|---|---|
| PaDiM (100 canale) | 0.835 | 0.689 | 0.783 | 0.620 |
| PaDiM (448 canale) | 0.912 | 0.787 | 0.914 | 0.836 |
| PatchCore (coreset 1%) | 0.959 | 0.910 | 0.978 | 0.920 |
| Dinomaly (ViT-Small, 10.000 iterații) | 0.993 | 0.987 | 0.980 | 0.943 |

Dinomaly are cele mai bune valori la Image-AUROC și AUPRO. La Pixel-AUROC diferența față de PatchCore (`0.980` față de `0.978`) este prea mică pentru a fi considerată un câștig.

Image-F1 pentru Dinomaly nu este comparabil cu celelalte rânduri: repo-ul oficial alege pragul optim direct pe imaginile de test, iar PaDiM și PatchCore folosesc un prag stabilit pe imagini normale din train. În plus, Dinomaly antrenează un singur model pentru toate clasele, iar celelalte câte un model per clasă.

Tabelul pe clase pentru PaDiM (448 canale), PatchCore și Dinomaly este în `saptamana 3/comparison_mvtec_3models.csv`. PaDiM (100 canale) pe clase: `saptamana 2/comparison_mvtec_15cls.csv`.

### Resurse (orientativ, sesiuni separate, GPU T4)

| Model | Timp de antrenare (fit), 15 clase | VRAM maxim |
|---|---|---|
| PaDiM (100 canale) | ~4 min | ~1.2 GB |
| PaDiM (448 canale) | ~13 min | 11.6 GB |
| PatchCore (coreset 1%) | ~6 min | 4.2 GB |
| Dinomaly | ~147 min (8.808 s, valoarea raportată la finalul rulării) | – |

Dinomaly antrenează un singur model pentru toate clasele, iar PaDiM și PatchCore se potrivesc separat pe fiecare clasă, deci timpii nu sunt măsurați pe același criteriu.

### Diagnostic PaDiM (`bottle`, `pill`, `screw`, `tile`)

Șapte configurații (`padim_diagnostic.jsonl`). Inversarea matricelor pe CPU sau pe GPU dă aceleași scoruri. Cu 100 de canale, schimbarea seed-ului modifică semnificativ rezultatele: la `screw`, Pixel-AUROC variază între `0.583` și `0.865`. Cu toate cele 448 de canale, Pixel-AUROC pe seed 42 este `0.982` (`bottle`), `0.870` (`pill`), `0.959` (`screw`) și `0.716` (`tile`), clasa `tile` rămânând slabă.

### Fișiere (Săptămâna 3)

| Fișier | Conținut |
|---|---|
| `saptamana 3/03b-mvtec-padim44f.ipynb`, `mvtec_padim_r18_448f.jsonl` | PaDiM cu 448 de canale, 15 clase |
| `saptamana 3/05-padim-diagnostic.ipynb`, `padim_diagnostic.jsonl` | diagnostic PaDiM, 7 configurații |
| `saptamana 3/06-mvtec-dinomaly.ipynb`, `dinomaly_mvtec_results.txt` | Dinomaly (repo oficial), 15 clase |
| `saptamana 3/dinomaly_bench200.log` | cronometrare pe 200 de iterații (`0.865` s/iterație) |
| `saptamana 3/comparison_mvtec_3models.csv` | comparația pe clase (PaDiM-448, PatchCore 1%, Dinomaly) |

### Note despre Dinomaly

- Notebook-ul salvat conține output de antrenare doar până la iterația 4294 (sesiunea s-a oprit înainte de salvare). Rezultatele finale au fost transcrise din capturile de ecran ale sesiunii și sunt în `dinomaly_mvtec_results.txt`. Logul original și modelul `.pth` nu s-au păstrat.
- Se folosește repo-ul oficial `guojiajeremy/Dinomaly`, ViT-Small, 10.000 de iterații, un singur model pentru toate cele 15 clase (nu varianta din `anomalib` de la Săptămâna 1).
- La rulare, `utils.py` din repo este corectat (`DataFrame.append` → `pd.concat`), pentru compatibilitate cu `pandas` 2.x.
- Notebook-ul nu atașează datasetul. Cine îl rulează trebuie să pornească GPU și Internet și să adauge MVTec AD cu **Add Input**.

