import json
import os
from abc import ABC, abstractmethod
from typing import Dict, Any, List


class CycleObserver(ABC):
    """
    Observer Pattern (RF5, RNF1): interfaccia per il monitoraggio disaccoppiato
    degli eventi lungo i cicli iterativi di Active Learning.
    """

    @abstractmethod
    def on_cycle_start(self, cycle_idx: int, strategy_name: str, pool_size: int) -> None:
        pass

    @abstractmethod
    def on_oracle_validation(
        self,
        cycle_idx: int,
        strategy_name: str,
        oracle_stats: Dict[str, Any],
    ) -> None:
        pass

    @abstractmethod
    def on_cycle_end(
        self,
        cycle_idx: int,
        strategy_name: str,
        cycle_report: Dict[str, Any],
    ) -> None:
        pass


class ExperimentLoggerObserver(CycleObserver):
    """
    Osservatore concreto che registra su console e su file JSON l'andamento
    delle metriche per ciclo, le correzioni dell'Oracolo e le curve di apprendimento.
    """

    def __init__(self, output_dir: str, strategy_name: str):
        self.output_dir = output_dir
        self.strategy_name = strategy_name
        os.makedirs(self.output_dir, exist_ok=True)
        self.history: List[Dict[str, Any]] = []

    def on_cycle_start(self, cycle_idx: int, strategy_name: str, pool_size: int) -> None:
        print(
            f"\n[{strategy_name.upper()} | Ciclo {cycle_idx}] "
            f"Avvio ciclo su pool residuo di {pool_size} immagini..."
        )

    def on_oracle_validation(
        self,
        cycle_idx: int,
        strategy_name: str,
        oracle_stats: Dict[str, Any],
    ) -> None:
        print(
            f"[{strategy_name.upper()} | Ciclo {cycle_idx}] Oracolo: "
            f"Confermati={oracle_stats['confirmed_tp']}, "
            f"Rimossi (FP)={oracle_stats['removed_fp']}, "
            f"Aggiunti (FN)={oracle_stats['added_fn']} | "
            f"Precision pre-label={oracle_stats['prelabel_precision']:.4f}, "
            f"Recall pre-label={oracle_stats['prelabel_recall']:.4f}"
        )

    def on_cycle_end(
        self,
        cycle_idx: int,
        strategy_name: str,
        cycle_report: Dict[str, Any],
    ) -> None:
        self.history.append(cycle_report)
        test_metrics = cycle_report.get("student_test_metrics", {})
        print(
            f"[{strategy_name.upper()} | Ciclo {cycle_idx}] Valutazione Student su Test Set: "
            f"Precision={test_metrics.get('precision', 0.0):.4f}, "
            f"Recall={test_metrics.get('recall', 0.0):.4f}, "
            f"mAP@0.50={test_metrics.get('map50', 0.0):.4f}"
        )
        self.save_report()

    def save_report(self) -> str:
        report_path = os.path.join(
            self.output_dir, f"learning_curve_{self.strategy_name}.json"
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "strategy": self.strategy_name,
                    "cycles": self.history,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        return report_path