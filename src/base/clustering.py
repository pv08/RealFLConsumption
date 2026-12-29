import numpy as np
import pandas as pd
import heapq
from logging import INFO, WARNING
from collections import defaultdict
from src.utils.logger import log
from typing import Optional, Callable
from argparse import ArgumentParser
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.spatial.distance import cosine, canberra
from scipy.special import rel_entr
from sklearn.utils import resample
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment



def hassanat_distance(p1: np.ndarray, p2: np.ndarray):
    r"""Distancia de Hassanat, com o ramo para valores NEGATIVOS.

    A definicao tem dois casos:
        min >= 0:  d = 1 - (1 + min) / (1 + max)
        min <  0:  d = 1 - (1 + min + |min|) / (1 + max + |min|)
    O deslocamento por |min| existe justamente para manter o quociente em (0, 1] quando a
    coordenada e negativa. Sem ele, `1 + min` fica negativo enquanto `1 + max` continua
    positivo, o quociente passa de 1 e a "distancia" sai NEGATIVA — o que quebra a metrica
    (e, no sweep, faz esta metrica vencer qualquer criterio de minimizacao). Importa aqui
    porque as assinaturas latentes sao `z_mean`, sem restricao de sinal.
    """
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    shift = np.where(lo >= 0, 0.0, -lo)
    d = (1 + lo + shift) / (1 + hi + shift)
    return float(np.sum(1 - d))

def hassanat_distance_legacy(p1: np.ndarray, p2: np.ndarray):
    """Versao anterior da `hassanat_distance`, SEM o ramo para valores negativos.

    Pode devolver valores negativos quando as coordenadas sao sinalizadas (o caso das
    assinaturas `z_mean`), o que a desqualifica como metrica. Mantida apenas para o modo
    `legacy_stability`, que existe para reproduzir o comportamento antigo como braco de
    ablacao. Nao use em codigo novo.
    """
    d = (1 + np.minimum(p1, p2)) / (1 + np.maximum(p1, p2))
    return np.sum(1 - d)


def minkowski_distance(p1: np.ndarray, p2: np.ndarray, p: int = 3) -> float:
    r"""
    Calculate the euclidian distance.

    Follows the equation: $$d\left(x, y\right)=\left|\sum^{n}_{i\gets1}\left(x_i-y_i\right|^p\right)^{\frac{1}{p}}$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2
        p (int): Sensitive point. Default = 3

    Returns:
        float: The distance
    """
    return np.power(np.sum(np.power(np.abs(p1 - p2), p)), 1 / p)



def euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the euclidian distance.

    Follows the equation: $$d\left(x, y\right)=\sqrt{\sum^{n}_{i\gets1}\left(x_i-y_i\right)^2}$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance
    """
    return np.sqrt(np.sum((p1 - p2) ** 2))



def squared_euclidean_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the squared euclidian distance.

    Follows the equation: $$d\left(x, y\right)=\sum^{n}_{i\gets1}\left(x_i-y_i\right)^2$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance
    """
    return np.sqrt(np.sum((p1 - p2) ** 2)) ** 2



def manhattan(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the Manhattan distance

    Follows the equation: $$d\left(x, y\right)=\sum^{n}_{i\gets1}\left|x_i-y_i\right|$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance

    """
    return np.sum(np.abs(p1 - p2))



def cosine_similarity(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the Cosine distance

    Follows the equation: $$d\left(x, y\right)=1 - \frac{x\cdot y}{\left|x\right|\left|y\right|}$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance

    """
    return 1 - cosine(p1, p2)


def cosine_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the Cosine DISTANCE.

    Follows the equation: $$d\left(x, y\right)=1 - \frac{x\cdot y}{\left|x\right|\left|y\right|}$$

    `scipy.spatial.distance.cosine` JA devolve essa distancia. A `cosine_similarity` acima faz
    `1 - cosine(...)`, ou seja, devolve a SIMILARIDADE — usada como `distance_fn` ela inverte a
    escolha do medoide em `get_representatives` e o roubo de membros em `_enforce_min_cluster_size`.
    Mantida apenas para o modo de compatibilidade (`legacy_stability`).

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance
    """
    return cosine(p1, p2)


def chebyshev_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    r"""
    Calculate the Cosine distance

    Follows the equation: $$d\left(x, y\right)=1 - \text{max}\left(\left|x-y\right|\right)$$

    Args:
        p1 (float): Point 1.
        p2 (float): Point 2

    Returns:
        float: The distance

    """

    return np.max(np.abs(p1 - p2))


def jensen_shannon_divergence(p1: np.ndarray, p2: np.ndarray) -> float:
    M = 0.5 * (p1 + p2)
    return np.sqrt(0.5 * (rel_entr(p1, M).sum() + rel_entr(p2, M).sum()))


def canberra_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    return canberra(p1, p2)


CLUSTERING_METHODS = ("agglomerative", "kmedoids", "balanced_kmedoids")

# Distancias sob as quais o ward faz sentido: ele agrupa pela variancia euclidiana das
# COORDENADAS (nao aceita matriz pre-computada), entao so e coerente com a familia euclidiana.
WARD_DISTANCES = (euclidean_distance, squared_euclidean_distance)


def _medoid(D: np.ndarray, members: np.ndarray) -> int:
    """Indice (global) do membro de menor soma de distancias aos demais do grupo."""
    return int(members[D[np.ix_(members, members)].sum(axis=1).argmin()])


def kmedoids(D: np.ndarray, n_clusters: int, n_init: int = 20, max_iter: int = 100,
             random_state: int = 0, capacity: Optional[int] = None):
    """k-medoids por alternancia (Park & Jun, 2009) sobre a matriz de distancias `D`.

    Alterna: (1) atribui cada ponto ao medoide mais proximo; (2) troca o medoide de cada grupo
    pelo membro de menor soma de distancias. Repete ate os medoides pararem; fica com a melhor
    de `n_init` inicializacoes (menor custo total).

    `capacity` (k-medoids BALANCEADO): no maximo `capacity` pontos por grupo. A etapa (1) vira um
    problema de atribuicao resolvido pelo hungaro (`linear_sum_assignment`) sobre o custo com
    cada medoide replicado `capacity` vezes — e o otimo exato da atribuicao com capacidade.

    Devolve (labels, medoides). Pontos repetidos (reamostragem bootstrap) sao tratados: os
    medoides iniciais sao sorteados entre pontos DISTINTOS, e um grupo que esvazie mantem o
    medoide anterior."""
    n = len(D)
    if not 1 <= n_clusters <= n:
        raise ValueError(f"n_clusters={n_clusters} fora de [1, {n}]")
    if capacity is not None and capacity * n_clusters < n:
        raise ValueError(f"capacity={capacity} x n_clusters={n_clusters} < {n} pontos")
    # Representante de cada grupo de pontos identicos (distancia 0 entre si).
    distinct = [i for i in range(n) if not np.any(D[i, :i] == 0)]
    if len(distinct) < n_clusters:
        raise ValueError(f"So {len(distinct)} pontos distintos para {n_clusters} grupos")
    rng = np.random.RandomState(random_state)
    best = None
    for _ in range(n_init):
        medoids = list(rng.choice(distinct, n_clusters, replace=False))
        for _ in range(max_iter):
            if capacity is None:
                labels = D[:, medoids].argmin(axis=1)
            else:
                cost = np.repeat(D[:, medoids], capacity, axis=1)
                rows, cols = linear_sum_assignment(cost)
                labels = np.empty(n, dtype=int)
                labels[rows] = cols // capacity
            new = [_medoid(D, np.where(labels == k)[0]) if np.any(labels == k) else medoids[k]
                   for k in range(n_clusters)]
            if new == medoids:
                break
            medoids = new
        total = float(D[np.arange(n), np.asarray(medoids)[labels]].sum())
        if best is None or total < best[0]:
            best = (total, labels.copy(), list(medoids))
    return best[1], best[2]


class BaseClustering(BaseEstimator, ClusterMixin):
    """Clustering de clientes sobre a matriz de distancias de `distance_fn`.

    `method`:
      - `agglomerative` (padrao, o da referencia): `AgglomerativeClustering` com `linkage`
        average/complete/single sobre a matriz pre-computada; `ward` usa as coordenadas e so
        vale com distancia euclidiana ou euclidiana-quadrada (os rotulos sao os mesmos nas duas;
        a distancia ainda define o custo de estabilidade, os representantes e a silhueta).
      - `kmedoids`: k-medoids sobre a matriz; `linkage` e ignorado.
      - `balanced_kmedoids`: k-medoids com no maximo ceil(n/k) membros por grupo.
    Em todos, `_enforce_min_cluster_size` roda depois (no balanceado ele so age se ceil(n/k)
    deixar algum grupo abaixo do minimo). `random_state` so afeta os k-medoids."""

    def __init__(self, n_clusters: int, distance_fn: Callable[[float, float], float], linkage: str='average',
                 min_cluster_size: int=3, method: str='agglomerative', random_state: int=0):
        if method not in CLUSTERING_METHODS:
            raise ValueError(f"method '{method}' invalido. Opcoes: {CLUSTERING_METHODS}")
        if method == "agglomerative" and linkage == "ward" and distance_fn not in WARD_DISTANCES:
            raise ValueError("linkage 'ward' exige distancia euclidiana ou euclidiana-quadrada")
        self.n_clusters = n_clusters
        self.distance_fn = distance_fn
        self.linkage = linkage
        self.min_cluster_size = min_cluster_size
        self.method = method
        self.random_state = random_state
        self.labels_ = None
        self.X_ = None

    def _compute_distance_matrix(self, X: np.ndarray):
        n_samples = X.shape[0]
        dist_matrix = np.zeros( (n_samples, n_samples) )
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                dist = self.distance_fn(X[i], X[j])
                dist_matrix[i, j] = dist_matrix[j, i] = dist
        return dist_matrix


    def fit(self, X: np.ndarray, y: Optional[np.ndarray]=None):
        self.X_ = X
        dist_matrix =self._compute_distance_matrix(X)
        if self.method == "kmedoids":
            labels, _ = kmedoids(dist_matrix, self.n_clusters, random_state=self.random_state)
        elif self.method == "balanced_kmedoids":
            capacity = int(np.ceil(len(X) / self.n_clusters))
            labels, _ = kmedoids(dist_matrix, self.n_clusters, random_state=self.random_state,
                                 capacity=capacity)
        elif self.linkage == "ward":
            labels = AgglomerativeClustering(n_clusters=self.n_clusters,
                                             linkage="ward").fit_predict(X)
        else:
            model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                metric='precomputed',
                linkage=self.linkage
            )
            labels = model.fit_predict(dist_matrix)
        self.labels_ = self._enforce_min_cluster_size(labels)
        return self

    def fit_predict(self, X: np.ndarray, y: Optional[np.ndarray]=None, **kwargs):
        self.fit(X)
        return self.labels_

    def _enforce_min_cluster_size(self, labels):
        # Copia: o metodo reatribui rotulos in-place e `labels` vem direto do
        # AgglomerativeClustering do chamador — mutar o array dele e devolver o mesmo objeto
        # tornava `fit` nao-idempotente sobre o resultado bruto.
        labels = np.asarray(labels).copy()
        n_clients = len(labels)
        cluster_map = defaultdict(list)
        for idx, label in enumerate(labels):
            cluster_map[label].append(idx)

        reassigned = set()

        for label in sorted(cluster_map):
            indices = cluster_map[label]

            if len(indices) >= self.min_cluster_size:
                continue

            needed = self.min_cluster_size - len(indices)

            # Compute centroid of the current cluster (if not empty)
            if len(indices) == 0:
                print(f"[Warning] Cluster {label} is empty. Seeding from largest cluster.")
                cluster_centroid = None
            else:
                cluster_centroid = np.mean(self.X_[indices], axis=0)

            for _ in range(needed):
                # Find donor cluster with most clients (excluding self)
                donor_label = max(
                    (l for l in cluster_map if l != label and len(cluster_map[l]) > self.min_cluster_size),
                    key=lambda l: len(cluster_map[l]),
                    default=None
                )

                if donor_label is None:
                    raise ValueError("No valid donor cluster found with enough clients to steal from.")

                donor_indices = cluster_map[donor_label]

                # Select best candidate client from donor cluster
                if cluster_centroid is None:
                    donor_client = donor_indices[0]
                else:
                    donor_client = min(
                        donor_indices,
                        key=lambda idx: self.distance_fn(self.X_[idx], cluster_centroid)
                    )

                # Reassign client
                labels[donor_client] = label
                cluster_map[donor_label].remove(donor_client)
                cluster_map[label].append(donor_client)
                reassigned.add(donor_client)

                # Update centroid if needed
                if cluster_centroid is not None:
                    indices.append(donor_client)
                    cluster_centroid = np.mean(self.X_[indices], axis=0)

        return labels

    def get_representatives(self):
        if self.labels_ is None:
            raise RuntimeError(f"You need to fit first...")

        representatives = []
        for cluster_idx in range(self.n_clusters):
            indices = np.where(self.labels_ == cluster_idx)[0]
            if len(indices) == 0:
                # Sem a guarda, `min()` sobre uma sequencia vazia levanta ValueError e o sweep
                # inteiro cai no fallback aleatorio — por causa de UM cluster vazio.
                log(WARNING, f"Cluster {cluster_idx} vazio: nenhum representante extraido dele.")
                continue
            cluster_points = self.X_[indices]

            centroid = np.mean(cluster_points, axis=0)

            closest_idx = min(indices, key=lambda idx: self.distance_fn(self.X_[idx], centroid))
            representatives.append(closest_idx)
        return np.array(representatives)

    def _compute_centroids(self, X, labels):
        """Helper to compute centroids of clusters."""
        centroids = []
        for cluster_idx in range(self.n_clusters):
            indices = np.where(labels == cluster_idx)[0]
            if len(indices) > 0:
                centroids.append(np.mean(X[indices], axis=0))
            else:
                centroids.append(None)
        return centroids

    def _pairwise_cost(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Matriz de custos entre dois conjuntos de centroides sob `self.distance_fn`."""
        cost = np.zeros((len(A), len(B)))
        for i in range(len(A)):
            for j in range(len(B)):
                cost[i, j] = self.distance_fn(A[i], B[j])
        return cost

    def dispersion(self, X: np.ndarray) -> float:
        """Distancia media par-a-par de X sob `self.distance_fn`: a escala do espaco NESTA metrica.

        E o que torna o custo de deslocamento comparavel entre metricas — manhattan, canberra e
        euclidean-squared vivem em escalas numericas diferentes, entao comparar o custo cru entre
        elas e comparar unidades diferentes."""
        n = len(X)
        if n < 2:
            return 0.0
        d = self._compute_distance_matrix(X)
        return float(d[np.triu_indices(n, k=1)].mean())

    def centroid_stability(self, X, n_bootstrap=50, random_state=0, legacy: bool=False):
        """
        Evaluate centroid stability via bootstrapping.

        O escore e o CUSTO MEDIO DE DESLOCAMENTO dos centroides entre a clusterizacao base e a de
        cada reamostragem, apos o matching hungaro: **menor = mais estavel**. Quem escolhe a
        metrica tem de MINIMIZAR `normalized_cost` (ver `selection_strategy`).

        `legacy=True` reproduz o comportamento antigo: custo euclidiano (`cdist`) qualquer que
        seja `self.distance_fn`, e sem normalizacao.

        Returns dict with base centroids, per-bootstrap costs, mean/std, the metric scale and the
        normalized cost.
        """
        rng = np.random.RandomState(random_state)

        # Fit on original data
        base_labels = self.fit_predict(X)
        base_centroids = self._compute_centroids(X, base_labels)

        bootstrap_centroids = []

        for b in range(n_bootstrap):
            X_resampled = resample(X, replace=True, random_state=rng.randint(0, 1e6))
            labels = self.fit_predict(X_resampled)
            centroids = self._compute_centroids(X_resampled, labels)
            bootstrap_centroids.append(centroids)

        stability_scores = []
        valid_base_centroids = np.vstack([c for c in base_centroids if c is not None])

        for centroids in bootstrap_centroids:
            valid_centroids = np.vstack([c for c in centroids if c is not None])
            cost_matrix = (cdist(valid_base_centroids, valid_centroids) if legacy
                           else self._pairwise_cost(valid_base_centroids, valid_centroids))
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            stability_scores.append(cost_matrix[row_ind, col_ind].mean())

        mean_cost = float(np.mean(stability_scores))
        scale = 1.0 if legacy else self.dispersion(X)
        normalized_cost = mean_cost / scale if scale > 0 else np.inf

        return {
            "base_centroids": base_centroids,
            "stability_scores": stability_scores,
            # Nome legado: sempre foi um custo, nunca uma "estabilidade" a maximizar.
            "mean_stability": mean_cost,
            "std_stability": float(np.std(stability_scores)),
            "mean_cost": mean_cost,
            "scale": scale,
            "normalized_cost": normalized_cost,
        }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--distance_fn', type=str, default='euclidian-squared', help="['hassanat', 'euclidean', 'manhattan', 'cosine', 'minkowski', 'chebyshev', 'euclidian-squared','canberra']")
    parser.add_argument('--location', type=str, default='austin',help="['austin', 'newyork', 'california', 'puertorico']")
    parser.add_argument('--latent_path', type=str, default='etc/TimeVAE/austin/results/clusters/client_latents_by_dim_austin.json')

    args =parser.parse_args()
    log(INFO, args)
    available_distance_fn = {'hassanat': hassanat_distance, 'euclidian': euclidean_distance,
                             'manhattan': manhattan,
                             'cosine': cosine_distance,
                             'minkowski': minkowski_distance,
                             'chebyshev': chebyshev_distance,
                             'euclidian-squared': squared_euclidean_distance,
                             'canberra': canberra_distance}

    assert args.distance_fn in available_distance_fn, f"{args.distance_fn} distance function not available. Select one of the following: {available_distance_fn.keys()}."
    distance_fn = available_distance_fn[args.distance_fn]

    client_generators = np.load(args.latent_path, allow_pickle=True)[0]
    logs = []
    for k, v in client_generators.items():
        cids = np.array(list(v.keys()))
        latents = np.array([client['latents'] for client in v.values()])
        client_generators[k]['latents'] = latents

        custom_clustering = BaseClustering(n_clusters=5, distance_fn=distance_fn)
        results = custom_clustering.centroid_stability(latents, n_bootstrap=100)

        print(f"Mean centroid stability - Latent dim. {k}:", results["mean_stability"])
        print(f"Std of stability - Latent dim. {k}:", results["std_stability"])

        custom_kmeans_labels = custom_clustering.fit_predict(latents)
        representative_idxs = custom_clustering.get_representatives()
        silh_score = silhouette_score(latents, custom_kmeans_labels, metric=distance_fn)
        cali_score = calinski_harabasz_score(latents, custom_kmeans_labels)
        davies_score = davies_bouldin_score(latents, custom_kmeans_labels)
        metrics = {
            'latent_dim': k,
            'distance_fn': args.distance_fn,
            'mean_stability': results["mean_stability"],
            'std_stability': results["std_stability"],
            'clusters': custom_kmeans_labels,
            'representatives': cids[representative_idxs],
            'silhouette_score': silh_score,
            'calinski_harabasz_score': cali_score,
            'davies_bouldin_score': davies_score
        }
        logs.append(metrics)
        log(INFO, metrics)

    results = pd.DataFrame(logs)
    results.to_csv(f'etc/TimeVAE/{args.location}/results/clusters/latent_dimensions_evaluation_{args.distance_fn}.csv', index_label=False, index=False)

