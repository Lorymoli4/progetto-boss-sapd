# Progetto BOSS - SAPD
> Toolkit modulare di etichettatura assistita e Active Learning per il rilevamento ostacoli nella navigazione assistiva.

Repository ufficiale del **Gruppo 46** per il corso di **Software Architecture and Pattern Design**.  
Autore: **Lorenzo Moliterni**  
Branch attivo: `main` | Tag di rilascio: `m1`, `m2`

---

## Architettura Software (Milestone 2)

Il sistema implementa una pipeline **Pipes-and-Filters** organizzata a strati (*Layered Architecture*) secondo il paradigma **Teacher-Student** con *Human-in-the-Loop*:

- **Strategy Pattern (`BaseAnnotator` - RF2):**  
  L'interfaccia astratta `BaseAnnotator` definisce il contratto unificato `predict(image_path, text_prompts)` ed è specializzata in due implementazioni concrete su modelli neurali reali:
  - `YOLOWorldAnnotator`: modello *open-vocabulary* (Teacher, `yolov8s-world.pt`) per la scoperta zero-shot di ostacoli non standard tramite prompt testuali.
  - `TraditionalYOLOAnnotator`: modello *closed-set* di riferimento (`yolov8n.pt` su COCO-80) utilizzato come baseline comparativa.
- **Adapter Pattern (`COCODatasetAdapter` & `DatasetExporter` - RF1, RF6):**  
  Disaccoppia il formato interno normalizzato (`boss.perception/0.1`) dai formati esterni standard **MS-COCO** e **YOLO**, mascherando la *ground truth* (`hidden_ground_truth`) in fase di ingestione e preservando i metadati di *data provenance* in fase di esportazione.
- **Active Learning Engine & Oracle Simulator (`ActiveLearningStrategies` - RF4, RF5):**  
  Implementa tre strategie di selezione *pool-based* (**Random**, **Uncertainty Sampling**, **Diversity Sampling**) con budget fisso ($K=5$) e simula la convalida dell'Oracolo per mitigare il *label noise* prima dell'esportazione.
- **Configurazione Semantica Esterna (RF3):**  
  Le categorie target e i prompt testuali risiedono esternamente nel file dichiarativo `config/vocabulary.json`.
- **Riproducibilità Deterministica e Containerizzazione (RNF1):**  
  Fissaggio centralizzato dei generatori pseudo-casuali (`seed=42`) e isolamento completo dell'ambiente tramite `Dockerfile` e `docker-compose.yaml`.

---

## Struttura del Repository

```text
progetto-boss-sapd/
│
├── config/
│   └── vocabulary.json                       # Configurazione categorie e prompt semantici
│
├── data/
│   └── homeobjects_3k/                       # Subset locale MS-COCO per test e validazione
│       ├── data/                             # Immagini campionate
│       ├── annotations.json                  # Annotazioni ground truth
│       └── labels.json                       # Mappatura etichette
│
├── docs/                                     # Documentazione tecnica e relazioni (M1, M2, Design)
│
├── output/
│   └── m2_results/
│       ├── yolo_world/                       # Risultati benchmark Teacher (yolov8s-world)
│       │   ├── diversity/                    # Anteprime visive strategia Diversity (embedding HSV)
│       │   ├── random/                       # Anteprime visive strategia Random
│       │   ├── uncertainty/                  # Anteprime visive strategia Uncertainty
│       │   ├── standard_exports/             # Dataset convalidati (JSON COCO e labels YOLO)
│       │   ├── benchmark_metrics_report.json # Report metriche (Precision, Recall, Conf. e ms/img)
│       │   ├── incremental_dataset_diversity.json
│       │   ├── incremental_dataset_random.json
│       │   └── incremental_dataset_uncertainty.json
│       └── traditional_yolo/                 # Risultati benchmark Baseline (yolov8n-traditional)
│           ├── diversity/
│           ├── random/
│           ├── uncertainty/
│           ├── standard_exports/
│           ├── benchmark_metrics_report.json
│           ├── incremental_dataset_diversity.json
│           ├── incremental_dataset_random.json
│           └── incremental_dataset_uncertainty.json
│
├── src/
│   ├── active_learning/
│   │   └── strategies.py                     # Strategie Random, Uncertainty e Diversity
│   ├── adapters/
│   │   ├── dataset_adapter.py                # Adapter COCO e schema boss.perception/0.1
│   │   └── dataset_exporter.py               # Esportatore standard MS-COCO e YOLO
│   ├── annotators/
│   │   ├── base_annotator.py                 # Interfaccia astratta (Strategy Pattern)
│   │   ├── traditional_yolo_annotator.py     # Annotatore closed-set (Baseline)
│   │   └── yolo_world_annotator.py           # Annotatore open-vocabulary (Teacher)
│   ├── evaluation/
│   │   └── metrics.py                        # Calcolo metriche IoU, Precision, Recall e mAP
│   └── utils/
│       └── utils.py                          # Funzioni di utilità e gestione seed (RNF1)
│
├── tests/                                    # Suite di test automatici
├── weights/                                  # Pesi dei modelli neurali (yolov8s-world, yolov8n)
│
├── download_dataset.py                       # Script di download e campionamento COCO via FiftyOne
├── main.py                                   # Entry-point pipeline M2 (benchmark deterministico ed export)
├── Dockerfile                                # Definizione immagine container riproducibile
├── docker-compose.yaml                       # Orchestrazione ambiente di esecuzione
├── .dockerignore
├── requirements.txt                          # Dipendenze Python di progetto
├── LICENSE                                   # Licenza del repository
└── README.md                                 # Documentazione formale del repository

## Esecuzione e Riproducibilità

Prerequisito Dati: Poiché i dataset locali (data/) sono esclusi dal controllo di versione (.gitignore), è necessario scaricare e campionare il pool di immagini eseguendo download_dataset.py prima di avviare la pipeline principale (main.py)
### 1. Esecuzione Locale
```bash
# Installazione delle dipendenze
pip install -r requirements.txt

# Step 1: Download e preparazione del dataset locale in data/homeobjects_3k/
python download_dataset.py

# Step 2: Esecuzione della pipeline completa Milestone 2
python main.py


### 2. Esecuzione tramite Docker
```bash
# Step 1: Costruzione dell'immagine e download del dataset (se non ancora presente localmente)
docker compose run --rm --build boss-core python download_dataset.py

# Step 2: Esecuzione della pipeline principale (genera i risultati per l'etichettatore selezionato in main.py)
docker compose up


Al termine dell'esecuzione, i dataset convalidati dall'Oracolo vengono esportati automaticamente in `output/m2_results/<annotator>/standard_exports/` (dove `<annotator>` è `yolo_world` oppure `traditional_yolo`) nei formati interoperabili MS-COCO (`annotations_v1_<strategia>.json`) e YOLO (`labels/*.txt`, mappati sulla macro-classe unificata `0: obstacle`), accompagnati dal rispettivo report comparativo `output/m2_results/<annotator>/benchmark_metrics_report.json`.