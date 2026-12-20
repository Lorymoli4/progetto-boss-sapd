# Progetto BOSS - SAPD
> Toolkit modulare di etichettatura assistita e Active Learning per il rilevamento ostacoli nella navigazione assistiva.

Repository ufficiale del **Gruppo 46** per il corso di **Software Architecture and Pattern Design**.  
Autore: **Lorenzo Moliterni**  
Branch attivo: `main` | Tag di rilascio: `m1`, `m2`, `m3`, `final`

---

## Architettura Software e Design Pattern

Il sistema implementa una pipeline **Pipes-and-Filters** organizzata a strati (*Layered Architecture*) secondo il paradigma **Teacher-Student** con *Human-in-the-Loop*, integrando **7 Design Pattern** nelle tre categorie *Gang of Four* (GoF):

- **Factory Method Pattern (`AnnotatorFactory` - RF2):**  
  Centralizza e incapsula l'istanziazione dei rilevatori (`yolo_world`, `traditional`, `composite`) a partire dai parametri di configurazione, eliminando dipendenze dirette in `main.py`.
- **Composite Pattern (`BaseAnnotator` & `CompositeAnnotator` - RF2):**  
  Permette alla pipeline di trattare in modo uniforme sia un singolo rilevatore sia un *ensemble* multi-modello che aggrega le predizioni di `YOLOWorldAnnotator` (*open-vocabulary*, `yolov8s-world.pt`) e `TraditionalYOLOAnnotator` (*closed-set*, `yolov8n.pt`) tramite *Non-Maximum Suppression* (NMS, $\text{IoU}=0.50$).
- **Adapter Pattern (`COCODatasetAdapter` & `DatasetExporter` - RF1, RF6):**  
  Disaccoppia il formato interno normalizzato (`boss.perception/0.1`) dai formati esterni standard **MS-COCO** (`.json`) e **Ultralytics YOLO** (`.txt`), mascherando la *ground truth* (`hidden_ground_truth`) in fase di ingestione e preservando i metadati di *data provenance* in fase di esportazione.
- **Repository Pattern (`DatasetRepository` - RF6):**  
  Astrae la persistenza versionata dei dataset (`v1`, `v2`, ...), gestendo la deduplicazione degli `image_id`, il tracciamento completo della *provenance* e l'esportazione automatica tramite `DatasetExporter`.
- **Strategy Pattern (`ActiveLearningStrategies` - RF4):**  
  Incapsula le tre politiche intercambiabili di campionamento attivo *pool-based* (**Random**, **Uncertainty Sampling**, **Diversity Sampling** con *Greedy K-Center* su istogrammi HSV a 128 bin) con budget fisso ($K=10$).
- **Observer Pattern (`CycleObserver` & `ExperimentLoggerObserver` - RF5, RF7):**  
  Disaccoppia l'esecuzione dei cicli dal logging su console, dal monitoraggio delle correzioni dell'Oracolo simulato e dalla serializzazione JSON delle *learning curves*.
- **Template Method Pattern (`ActiveLearningPipeline` & `StudentTrainingPipeline` - RF7):**  
  Fissa nella superclasse lo scheletro invariante del ciclo iterativo di Active Learning delegando alle sottoclassi gli *hook* di selezione del batch e di fine-tuning dello Student (`YOLOv8n`).
- **Configurazione Semantica Esterna e Riproducibilità (RF3, RNF1):**  
  Le categorie target (`door`, `pole`, `bench`) e i prompt testuali multipli risiedono esternamente in `config/vocabulary.json`; il determinismo (`seed=42`) e l'isolamento dell'ambiente sono garantiti tramite `Dockerfile` e `docker-compose.yaml`.

---

## Struttura del Repository

```text
progetto-boss-sapd/
│
├── config/
│   └── vocabulary.json                         # Configurazione categorie e prompt semantici
│
├── data/
│   └── multidomain_dataset/                    # Dataset locale unificato (90 frame: 72 pool + 18 test)
│       ├── data/                               # Frame HomeObjects-3K (door) + MS-COCO val2017 (pole, bench)
│       ├── annotations.json                    # Annotazioni ground truth
│       └── labels.json                         # Mappatura etichette canoniche
│
├── docs/                                       # Documentazione tecnica e relazione finale
│
├── output/
│   └── final_results/                          # Risultati finali AL multi-classe + Student fine-tuning
│       ├── diversity/                          # Artefatti strategia Diversity (HSV K-Center)
│       │   ├── standard_exports/
│       │   │   ├── coco/                       # v1_diversity/, v2_diversity/ (annotations.json)
│       │   │   └── yolo/                       # v1_diversity/, v2_diversity/ (data.yaml, labels/*.txt)
│       │   ├── versions/                       # dataset_v1_diversity.json, dataset_v2_diversity.json
│       │   └── learning_curve_diversity.json   # Metriche per ciclo della strategia Diversity
│       ├── random/                             # Artefatti strategia Random (stessa struttura di diversity/)
│       │   ├── standard_exports/               # coco/ e yolo/ (v1_random, v2_random)
│       │   ├── versions/                       # dataset_v1_random.json, dataset_v2_random.json
│       │   └── learning_curve_random.json
│       ├── uncertainty/                        # Artefatti strategia Uncertainty (stessa struttura di diversity/)
│       │   ├── standard_exports/               # coco/ e yolo/ (v1_uncertainty, v2_uncertainty)
│       │   ├── versions/                       # dataset_v1_uncertainty.json, dataset_v2_uncertainty.json
│       │   └── learning_curve_uncertainty.json
│       ├── fixed_test_set/                     # Test Set fisso e disgiunto (18 immagini, labels/, data.yaml)
│       ├── training_runs/                      # Log e pesi fine-tuning YOLOv8n (cycle_1, cycle_2)
│       ├── prelabel_sensitivity_report.json    # Analisi di sensibilità Single vs Multi-Prompt (0.35 / 0.55 / 0.70)
│       └── final_learning_curves_report.json   # Report comparativo aggregato (Baseline, Ciclo 1 e Ciclo 2)
│
├── src/
│   ├── active_learning/
│   │   └── strategies.py                       # Strategy Pattern: Random, Uncertainty e Diversity
│   ├── adapters/
│   │   ├── dataset_adapter.py                  # Adapter COCO -> boss.perception/0.1
│   │   └── dataset_exporter.py                 # Adapter boss.perception/0.1 -> MS-COCO e YOLO (nc=3)
│   ├── annotators/
│   │   ├── base_annotator.py                   # Interfaccia astratta BaseAnnotator
│   │   ├── traditional_yolo_annotator.py       # Annotatore closed-set (Baseline)
│   │   ├── yolo_world_annotator.py             # Annotatore open-vocabulary (Teacher)
│   │   ├── composite_annotator.py              # Composite Pattern: ensemble + fusione NMS
│   │   └── annotator_factory.py                # Factory Method: creazione centralizzata annotatori
│   ├── evaluation/
│   │   └── metrics.py                          # Calcolo metriche IoU, Precision, Recall e mAP
│   ├── observers/
│   │   └── experiment_observer.py              # Observer Pattern: CycleObserver & ExperimentLoggerObserver
│   ├── pipelines/
│   │   ├── al_pipeline.py                      # Template Method: ActiveLearningPipeline
│   │   └── student_pipeline.py                 # Sottoclasse concreta: StudentTrainingPipeline (YOLOv8n)
│   ├── repositories/
│   │   └── dataset_repository.py               # Repository Pattern: versioning incrementale e provenance
│   └── utils/
│       └── utils.py                            # Funzioni di utilità e gestione seed (RNF1)
│
├── test/                                       # Suite di test automatici pytest (9/9 test passati)
├── weights/                                    # Pesi dei modelli neurali (yolov8s-world.pt, yolov8n.pt)
│
├── download_dataset.py                         # Pipeline in puro Python per download e unificazione multi-dominio
├── main.py                                     # Entry-point pipeline finale (cicli AL, training Student ed export)
├── Dockerfile                                  # Definizione immagine container riproducibile
├── docker-compose.yaml                         # Orchestrazione ambiente di esecuzione
├── .dockerignore
├── requirements.txt                            # Dipendenze Python di progetto
├── LICENSE                                     # Licenza del repository
└── README.md                                   # Documentazione formale del repository

Esecuzione e Riproducibilità
Prerequisito Dati: Poiché i dataset locali (data/) sono esclusi dal controllo di versione (.gitignore), è necessario scaricare e preparare il dataset multi-dominio in puro Python (urllib, zipfile, json, PIL, numpy, senza dipendenze da MongoDB/FiftyOne) eseguendo download_dataset.py prima di avviare la pipeline principale (main.py).

Esecuzione locale (Python)
# Installazione delle dipendenze
pip install -r requirements.txt

# Step 1: Download e preparazione del dataset multi-dominio (90 immagini: 72 pool + 18 test)
python download_dataset.py

# Step 2: Esecuzione dei test unitari e di integrazione (9/9 PASS)
pytest -v

# Step 3: Esecuzione della pipeline completa (2 cicli AL, K=10 + fine-tuning Student YOLOv8n)
python main.py

Esecuzione tramite Docker
# Step 1: Costruzione dell'immagine e download del dataset (se non ancora presente localmente)
docker compose run --rm --build boss-core python download_dataset.py

# Step 2: Esecuzione della suite di test nel container
docker compose run --rm boss-core pytest -v

# Step 3: Esecuzione della pipeline principale
docker compose up

Al termine dell'esecuzione, per ciascuna strategia (diversity, random, uncertainty), i dataset convalidati dall'Oracolo vengono consolidati in output/final_results/<strategia>/versions/ ed esportati automaticamente in output/final_results/<strategia>/standard_exports/ nei formati interoperabili MS-COCO (coco/v{k}_{strategia}/annotations.json) e YOLO multi-classe (yolo/v{k}_{strategia}/labels/*.txt, nc=3: 0: door, 1: pole, 2: bench), accompagnati dai log di addestramento dello Student in output/final_results/training_runs/ e dai report comparativi aggregati (prelabel_sensitivity_report.json, final_learning_curves_report.json).

Licenze
I dataset utilizzati (HomeObjects-3K e MS-COCO val2017) e i modelli Ultralytics (AGPL-3.0) sono impiegati esclusivamente per finalità di ricerca accademica (Research Only).