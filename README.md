# Progetto BOSS - SAPD
> Toolkit modulare di etichettatura assistita e Active Learning per il rilevamento ostacoli nella navigazione assistiva.

Repository ufficiale del **Gruppo 46** per il corso di **Software Architecture and Pattern Design**.  
Autore: **Lorenzo Moliterni**  
Branch attivo: `main` | Tag di rilascio: `m1`, `m2`, `m3`

---

## Architettura Software e Design Pattern (Milestone 3)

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
  Incapsula le tre politiche intercambiabili di campionamento attivo *pool-based* (**Random**, **Uncertainty Sampling**, **Diversity Sampling** con *Greedy K-Center* su istogrammi HSV a 128 bin) con budget fisso ($K=5$).
- **Observer Pattern (`CycleObserver` & `ExperimentLoggerObserver` - RF5, RF7):**  
  Disaccoppia l'esecuzione dei cicli dal logging su console, dal monitoraggio delle correzioni dell'Oracolo simulato e dalla serializzazione JSON delle *learning curves*.
- **Template Method Pattern (`ActiveLearningPipeline` & `StudentTrainingPipeline` - RF7):**  
  Fissa nella superclasse lo scheletro invariante del ciclo iterativo di Active Learning delegando alle sottoclassi gli *hook* di selezione del batch e di fine-tuning dello Student (`YOLOv8n`).
- **Configurazione Semantica Esterna e Riproducibilità (RF3, RNF1):**  
  Le categorie target e i prompt testuali multipli risiedono esternamente in `config/vocabulary.json`; il determinismo (`seed=42`) e l'isolamento dell'ambiente sono garantiti tramite `Dockerfile` e `docker-compose.yaml`.

---

## Struttura del Repository

```text
progetto-boss-sapd/
│
├── config/
│   └── vocabulary.json                         # Configurazione categorie e prompt semantici
│
├── data/
│   └── homeobjects_3k/                         # Subset locale MS-COCO per test e validazione (100 frame)
│       ├── data/                               # Immagini campionate (80 pool + 20 test)
│       ├── annotations.json                    # Annotazioni ground truth
│       └── labels.json                         # Mappatura etichette
│
├── docs/                                       # Documentazione tecnica e relazioni (M1, M2, M3, Design Pattern)
│
├── output/
│   ├── m2_results/                             # Risultati benchmark singola iterazione (Milestone 2)
│   └── m3_results/                             # Risultati cicli iterativi AL + Student fine-tuning (Milestone 3)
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
│       ├── fixed_test_set/                     # Test Set fisso e disgiunto (20 immagini, labels/, data.yaml)
│       ├── training_runs/                      # Log e pesi fine-tuning YOLOv8n (diversity/random/uncertainty -> cycle_1, cycle_2)
│       └── m3_learning_curves_report.json      # Report comparativo aggregato (Baseline, Ciclo 1 e Ciclo 2)
│
├── src/
│   ├── active_learning/
│   │   └── strategies.py                       # Strategy Pattern: Random, Uncertainty e Diversity
│   ├── adapters/
│   │   ├── dataset_adapter.py                  # Adapter COCO -> boss.perception/0.1
│   │   └── dataset_exporter.py               # Adapter boss.perception/0.1 -> MS-COCO e YOLO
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
├── tests/                                      # Suite di test automatici pytest (9/9 test passati)
├── weights/                                    # Pesi dei modelli neurali (yolov8s-world.pt, yolov8n.pt)
│
├── download_dataset.py                         # Script di download e campionamento COCO via FiftyOne
├── main.py                                     # Entry-point pipeline M3 (cicli AL, training Student ed export)
├── Dockerfile                                  # Definizione immagine container riproducibile
├── docker-compose.yaml                         # Orchestrazione ambiente di esecuzione
├── .dockerignore
├── requirements.txt                            # Dipendenze Python di progetto
├── LICENSE                                     # Licenza del repository
└── README.md                                   # Documentazione formale del repository
## Esecuzione e Riproducibilità

Prerequisito Dati: Poiché i dataset locali (data/) sono esclusi dal controllo di versione (.gitignore), è necessario scaricare e campionare il pool di immagini eseguendo download_dataset.py prima di avviare la pipeline principale (main.py)
# Installazione delle dipendenze
pip install -r requirements.txt

# Step 1: Download e preparazione del dataset locale in data/homeobjects_3k/
python download_dataset.py

# Step 2: Esecuzione dei test unitari (verifica architettura e pattern)
pytest -v

# Step 3: Esecuzione della pipeline completa Milestone 3 (2 cicli AL + fine-tuning Student)
python main.py

# Step 1: Costruzione dell'immagine e download del dataset (se non ancora presente localmente)
docker compose run --rm --build boss-core python download_dataset.py

# Step 2: Esecuzione della suite di test unitari nel container
docker compose run --rm boss-core pytest -v

# Step 3: Esecuzione della pipeline principale Milestone 3
docker compose up

Al termine dell'esecuzione, per ciascuna strategia (diversity, random, uncertainty), i dataset convalidati dall'Oracolo vengono consolidati in output/m3_results/<strategia>/versions/ ed esportati automaticamente in output/m3_results/<strategia>/standard_exports/ nei formati interoperabili MS-COCO (coco/v{k}_{strategia}/annotations.json) e YOLO (yolo/v{k}_{strategia}/labels/*.txt, mappati sulla macro-classe unificata 0: obstacle), accompagnati dai log di addestramento dello Student in output/m3_results/training_runs/ e dal report comparativo aggregato output/m3_results/m3_learning_curves_report.json