import random
import numpy as np
from typing import List, Dict, Any


class ActiveLearningStrategies:
    """
    Modulo contenente le strategie di selezione attiva (RF4)
    per il ciclo di etichettatura del progetto BOSS.
    """

    @staticmethod
    def random_sampling(unlabeled_pool: List[Dict[str, Any]], batch_size: int) -> List[Dict[str, Any]]:
        """
        Strategia 1: Campionamento casuale (Baseline).
        Seleziona un batch di immagini in modo totalmente casuale dal pool.
        """
        if len(unlabeled_pool) <= batch_size:
            return unlabeled_pool
        return random.sample(unlabeled_pool, batch_size)

    @staticmethod
    def uncertainty_sampling(pool_predictions: List[Dict[str, Any]], batch_size: int) -> List[Dict[str, Any]]:
        """
        Strategia 2: Campionamento per Incertezza (Uncertainty Sampling).
        Seleziona le immagini in cui il modello ha la confidenza media più bassa
        (maggiore incertezza nelle predizioni).

        Args:
            pool_predictions: Lista di elementi contenenti i metadati dell'immagine e le relative 'detections' con 'score'.
        """
        scored_pool = []
        for item in pool_predictions:
            detections = item.get("detections", [])

            if not detections:
                # Se il modello non rileva nulla, consideriamo l'incertezza massima (o gestibile)
                uncertainty = 1.0
            else:
                # Calcoliamo la confidenza media dei rilevamenti in questa immagine
                confidences = [det.get("score", 0.0) for det in detections]
                mean_conf = sum(confidences) / len(confidences)
                # L'incertezza è inversamente proporzionale alla confidenza
                uncertainty = 1.0 - mean_conf

            scored_pool.append((uncertainty, item))

        # Ordiniamo in ordine decrescente di incertezza (i più incerti in cima)
        scored_pool.sort(key=lambda x: x[0], reverse=True)

        # Selezioniamo i top `batch_size` elementi
        selected = [item for _, item in scored_pool[:batch_size]]
        return selected

    @staticmethod
    def diversity_sampling(pool_items: List[Dict[str, Any]], batch_size: int) -> List[Dict[str, Any]]:
        """
        Strategia 3: Campionamento per Diversità (Diversity Sampling).
        Seleziona un sottoinsieme che massimizza la distanza nello spazio delle feature
        (utilizzando vettori di embedding associati alle immagini, se disponibili).
        """
        if len(pool_items) <= batch_size:
            return pool_items

        # Verifichiamo se abbiamo vettori di embedding associati agli elementi
        has_embeddings = all("embedding" in item for item in pool_items)

        if not has_embeddings:
            # Fallback intelligente: se mancano gli embedding, facciamo un campionamento rappresentativo
            print(
                "-> [Avviso] Embedding non trovati per Diversity Sampling. Utilizzo un fallback casuale stratificato.")
            return random.sample(pool_items, batch_size)

        # Algoritmo Greedy K-Center / Max-Min Distance per la diversità
        selected = [pool_items.pop(0)]  # Inizzializziamo con il primo elemento

        while len(selected) < batch_size and pool_items:
            best_candidate_idx = -1
            max_min_distance = -1.0

            for i, candidate in enumerate(pool_items):
                cand_emb = np.array(candidate["embedding"])

                # Calcoliamo la distanza minima del candidato rispetto a tutti quelli già selezionati
                min_dist_to_selected = min(
                    np.linalg.norm(cand_emb - np.array(s["embedding"]))
                    for s in selected
                )

                # Vogliamo massimizzare questa distanza minima (trovare il punto più "lontano/diverso")
                if min_dist_to_selected > max_min_distance:
                    max_min_distance = min_dist_to_selected
                    best_candidate_idx = i

            if best_candidate_idx != -1:
                selected.append(pool_items.pop(best_candidate_idx))
            else:
                break

        return selected