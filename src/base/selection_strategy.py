import json
import os
import random
import numpy as np
from abc import ABC, abstractmethod
from src.utils.logger import log
from logging import INFO, WARNING
from src.base.clustering import (
    BaseClustering,
    euclidean_distance,
    squared_euclidean_distance,
    manhattan,
    cosine_similarity,
    cosine_distance,
    hassanat_distance,
    hassanat_distance_legacy,
    minkowski_distance,
    chebyshev_distance,
    canberra_distance
)


# As 8 metricas varridas a cada re-clusterizacao. `cosine` usa a DISTANCIA de cosseno; o modo
# legado troca por `cosine_similarity` (que devolve similaridade) para reproduzir o comportamento
# antigo bit a bit — ver `cosine_distance` em clustering.py.
DISTANCE_FUNCTIONS = {
    'euclidean': euclidean_distance,
    'euclidean-squared': squared_euclidean_distance,
    'manhattan': manhattan,
    'cosine': cosine_distance,
    'hassanat': hassanat_distance,
    'minkowski': minkowski_distance,
    'chebyshev': chebyshev_distance,
    'canberra': canberra_distance
}

# O modo legado reproduz o codigo antigo inteiro: a chave 'cosine-similarity' (similaridade
# usada como distancia) e a hassanat sem o ramo negativo. Sob o criterio antigo (argmax de um
# custo) a hassanat quebrada era inerte, porque produzia custos negativos.
LEGACY_DISTANCE_FUNCTIONS = dict(DISTANCE_FUNCTIONS)
del LEGACY_DISTANCE_FUNCTIONS['cosine']
LEGACY_DISTANCE_FUNCTIONS['hassanat'] = hassanat_distance_legacy
LEGACY_DISTANCE_FUNCTIONS['cosine-similarity'] = cosine_similarity


class BaseSelectionStrategy(ABC):
    @abstractmethod
    def select(self, registered_clients, num_required, client_metadata=None):
        pass


class _BaseRepresentativeSelection(BaseSelectionStrategy):
    """Nucleo comum das estrategias baseadas na assinatura latente do TimeVAE.

    As duas subclasses (comite fixo e comite semanal) diferiam so na CHAVE usada para ler o
    latente de cada cliente e na politica de cache; o sweep de metricas, a clusterizacao e a
    extracao dos medoides eram ~70 linhas duplicadas. Aqui isso vive uma vez so.

    Escolha da metrica: `BaseClustering.centroid_stability` devolve o CUSTO medio de deslocamento
    dos centroides entre bootstraps, entao a metrica boa e a de MENOR custo. O codigo antigo
    guardava o maior, ou seja, escolhia a metrica menos estavel; `legacy_stability=True`
    reproduz aquele comportamento para servir de braco de ablacao.
    """

    def __init__(self, min_cluster_size: int=1, n_bootstrap: int=50, distance_fn: str=None,
                 legacy_stability: bool=False, seed: int=0):
        self.min_cluster_size = min_cluster_size
        self.n_bootstrap = n_bootstrap
        self.legacy_stability = legacy_stability
        self.seed = seed
        self._rng = random.Random(seed)

        self.round_counter = 0
        self.cached_representatives = None
        # Uma entrada por chamada de select(): metrica vencedora, custo, rotulos e comite.
        # O servidor persiste isso em <run_dir>/logs/<Model>/selection_log.jsonl.
        self.selection_log = []

        available = LEGACY_DISTANCE_FUNCTIONS if legacy_stability else DISTANCE_FUNCTIONS
        if distance_fn:
            if distance_fn not in available:
                raise KeyError(f"distance_fn '{distance_fn}' invalida. Opcoes: {sorted(available)}")
            # Metrica fixada: pula o sweep (8 metricas x n_bootstrap clusterizacoes por rodada).
            available = {distance_fn: available[distance_fn]}
        self.available_distances = dict(available)

    # ------------------------------------------------------------------ latentes
    def _collect_latents(self, registered_clients, week_key=None):
        """(latentes, cids) dos clientes que tem assinatura utilizavel nesta janela.

        `week_key=None` le o vetor plano (comite fixo); com chave, le `latent_space[week_key]`
        (comite semanal). Cliente sem a chave e pulado com aviso."""
        latents, valid_cids = [], []
        for cid in registered_clients:
            latent = registered_clients[cid].get('latent_space')
            if latent is None:
                log(WARNING, f"Cliente {cid} ignorado: 'latent_space' ausente.")
                continue
            if week_key is None:
                latents.append(latent)
                valid_cids.append(cid)
            elif isinstance(latent, dict) and week_key in latent:
                latents.append(latent[week_key])
                valid_cids.append(cid)
            else:
                log(WARNING, f"Cliente {cid} nao possui dados latentes para {week_key} ou formato incorreto.")
        return latents, valid_cids

    # ------------------------------------------------------------------ sweep
    def _pick_metric(self, X_latents, num_required):
        """Varre as metricas disponiveis e devolve (nome, fn, resultado) da melhor, ou None."""
        best = None
        for metric_name, dist_fn in self.available_distances.items():
            try:
                clustering_model = BaseClustering(
                    n_clusters=num_required, distance_fn=dist_fn, min_cluster_size=self.min_cluster_size
                )
                results = clustering_model.centroid_stability(
                    X_latents, n_bootstrap=self.n_bootstrap, legacy=self.legacy_stability
                )
            except Exception as exc:
                # Antes era `except Exception: pass`, o que engolia em silencio o ValueError de
                # _enforce_min_cluster_size ("No valid donor cluster...") e degradava para random.
                log(WARNING, f"Metrica '{metric_name}' descartada no sweep: "
                             f"{type(exc).__name__}: {exc}")
                continue

            if not self.legacy_stability and not np.isfinite(results["normalized_cost"]):
                log(WARNING, f"Metrica '{metric_name}' descartada: custo normalizado nao finito "
                             f"({results['normalized_cost']}).")
                continue
            if not self.legacy_stability and results["normalized_cost"] < 0:
                # Custo negativo so acontece se a `distance_fn` nao for uma distancia de verdade;
                # num argmin ela venceria sempre. Melhor descartar alto do que clusterizar por lixo.
                log(WARNING, f"Metrica '{metric_name}' descartada: custo normalizado negativo "
                             f"({results['normalized_cost']:.4f}) — a funcao nao e uma distancia.")
                continue

            score = results["mean_stability"] if self.legacy_stability else -results["normalized_cost"]
            if best is None or score > best[0]:
                best = (score, metric_name, dist_fn, results)
        return best

    # ------------------------------------------------------------------ log
    def _log_entry(self, week_key, metric, results, representatives, valid_cids,
                   labels=None, fallback=None):
        entry = {
            "round": self.round_counter,
            "week_key": week_key,
            "metric": metric,
            "mean_cost": None if results is None else float(results["mean_cost"]),
            "scale": None if results is None else float(results["scale"]),
            "normalized_cost": None if results is None else float(results["normalized_cost"]),
            "representatives": [str(c) for c in representatives],
            "n_valid": len(valid_cids),
            "labels": None if labels is None else {str(c): int(l) for c, l in zip(valid_cids, labels)},
            "fallback": fallback,
            "legacy_stability": self.legacy_stability,
        }
        self.selection_log.append(entry)
        return entry

    # ------------------------------------------------------------------ nucleo
    def _cluster_and_select(self, registered_clients, num_required, week_key=None):
        """Clusteriza os latentes desta janela e devolve (comite, entrada_de_log).

        `entrada['fallback'] is None` significa que a clusterizacao teve exito — so nesse caso o
        chamador deve cachear o comite."""
        latents, valid_cids = self._collect_latents(registered_clients, week_key)

        if len(valid_cids) <= num_required:
            entry = self._log_entry(week_key, None, None, valid_cids, valid_cids,
                                    fallback="insufficient-latents")
            return valid_cids, entry

        X_latents = np.array(latents)
        best = self._pick_metric(X_latents, num_required)

        if best is None:
            log(WARNING, "Falha na clusterizacao em todas as metricas. Retornando randomico.")
            selected = self._rng.sample(sorted(valid_cids), num_required)
            entry = self._log_entry(week_key, None, None, selected, valid_cids,
                                    fallback="all-metrics-failed")
            return selected, entry

        _, best_metric_name, best_dist_fn, results = best
        log(INFO, f"Metrica otima selecionada: {best_metric_name} "
                  f"(custo normalizado: {results['normalized_cost']:.4f}, "
                  f"custo bruto: {results['mean_cost']:.4f}, escala: {results['scale']:.4f})")

        final_clustering = BaseClustering(
            n_clusters=num_required, distance_fn=best_dist_fn, min_cluster_size=self.min_cluster_size
        )
        labels = final_clustering.fit_predict(X_latents)
        representative_idxs = final_clustering.get_representatives()
        selected_clients = [valid_cids[idx] for idx in representative_idxs]

        entry = self._log_entry(week_key, best_metric_name, results, selected_clients,
                                valid_cids, labels=labels)
        return selected_clients, entry


class TimeVAE(_BaseRepresentativeSelection):
    """Comite representativo FIXO: clusteriza uma vez e cacheia o comite para sempre."""

    def select(self, registered_clients, num_required, client_metadata=None):
        available_cids = list(registered_clients.keys())
        if len(available_cids) <= num_required:
            return available_cids

        self.round_counter += 1

        if self.cached_representatives is not None:
            log(INFO, "Usando comite de representantes em cache (Fixo).")
            return self.cached_representatives

        log(INFO, "Primeira execucao: Calculando clientes representativos baseados no espaco latente global...")
        selected, entry = self._cluster_and_select(registered_clients, num_required)
        if entry["fallback"] is None:
            self.cached_representatives = selected
        return selected

    def __repr__(self):
        return "TimeVAE Fixed Representative Selection"


class TimeVAEWeeklyRepresentativeSelection(_BaseRepresentativeSelection):
    """Comite representativo SEMANAL: re-clusteriza quando a janela semanal muda."""

    def __init__(self, rounds_per_week: int=10, **kwargs):
        super().__init__(**kwargs)
        self.rounds_per_week = rounds_per_week
        self.cached_week_key = None

    @staticmethod
    def _max_week_idx(registered_clients):
        """Maior indice de semana efetivamente presente nas assinaturas dos clientes."""
        max_week_idx = 0
        for cid in registered_clients:
            latent = registered_clients[cid].get('latent_space')
            if isinstance(latent, dict):
                for key in latent:
                    try:
                        max_week_idx = max(max_week_idx, int(key.split('_')[1]))
                    except (IndexError, ValueError):
                        continue
        return max_week_idx

    def select(self, registered_clients, num_required, client_metadata=None):
        available_cids = list(registered_clients.keys())
        if len(available_cids) <= num_required:
            return available_cids

        self.round_counter += 1

        # Descobre qual e a semana atual baseada na rodada
        week_idx = ((self.round_counter - 1) // self.rounds_per_week) + 1

        # Limita o indice a maior semana efetivamente disponivel entre os clientes: em rodadas
        # altas (week_idx > no de semanas dos dados) todos seriam pulados e cairiamos em random.
        # Ao saturar na ultima semana, seguimos re-clusterizando com o dado mais recente.
        max_week_idx = self._max_week_idx(registered_clients)
        if max_week_idx > 0:
            week_idx = min(week_idx, max_week_idx)

        current_week_key = f"week_{week_idx}"

        if self.cached_representatives is not None and self.cached_week_key == current_week_key:
            log(INFO, f"Usando representantes em cache da {current_week_key}. (Rodada {self.round_counter})")
            return self.cached_representatives

        log(INFO, f"Nova janela detectada ({current_week_key}). "
                  f"Calculando clusters para a rodada {self.round_counter}...")

        selected, entry = self._cluster_and_select(registered_clients, num_required,
                                                   week_key=current_week_key)
        if entry["fallback"] is None:
            self.cached_representatives = selected
            self.cached_week_key = current_week_key
        return selected

    def __repr__(self):
        return f"TimeVAE Weekly Representative Selection (Rounds/Week: {self.rounds_per_week})"


class CommitteeError(ValueError):
    """Comite incompativel com a simulacao. O loop do servidor relanca esta excecao (as demais
    so fecham a conexao do cliente), para o servidor cair em vez de ficar parado esperando."""


class CommitteeSelection(BaseSelectionStrategy):
    """Comite FIXO lido do JSON do `cluster_latents.py`; o mesmo em todas as rodadas.

    O clustering acontece fora da simulacao (offline, sobre os latentes dos geradores), entao o
    servidor nao pede latente a ninguem: o nome da classe nao contem "TimeVAE", que e o que
    `FLServerState.check_task` usa para ligar `req_latent_space`. Nao ha re-clusterizacao nem
    verificacao dos representantes durante a simulacao (decidido em 2026-12-19).

    Formato do arquivo: `{"meta": {...}, "clients": {cid: {"cluster", "cluster_representative"}}}`
    (`cluster_latents.committee_payload`). Os cids sao comparados como texto: o cliente manda
    `--filter_bs` como string e o JSON tem chaves string.
    """

    def __init__(self, committee_file: str):
        if not committee_file:
            raise CommitteeError("--client_strategy committee exige --committee_file.")
        if not os.path.isfile(committee_file):
            raise FileNotFoundError(f"Arquivo do comite nao encontrado: {committee_file}")
        with open(committee_file) as f:
            payload = json.load(f)
        if "clients" not in payload:
            raise CommitteeError(f"{committee_file}: sem a chave 'clients' (esperado o JSON do cluster_latents.py).")
        self.committee_file = committee_file
        self.meta = payload.get("meta", {})
        self.labels = {str(cid): int(v["cluster"]) for cid, v in payload["clients"].items()}
        self.representatives = sorted(str(cid) for cid, v in payload["clients"].items()
                                      if v.get("cluster_representative"))
        if not self.representatives:
            raise CommitteeError(f"{committee_file}: nenhum cliente marcado como cluster_representative.")
        self.selection_log = []
        self.round_counter = 0
        self._checked = False

    def validate(self, clients_per_round: int):
        """Checagem de partida: o comite define quantos treinam por rodada."""
        if clients_per_round != len(self.representatives):
            raise CommitteeError(f"--clients_per_round {clients_per_round} difere do numero de representantes "
                             f"do comite ({len(self.representatives)}) em {self.committee_file}.")

    def _check_registered(self, registered_clients):
        registered = {str(c) for c in registered_clients}
        missing = sorted(set(self.representatives) - registered)
        if missing:
            raise CommitteeError(f"Representantes do comite ausentes da simulacao: {missing} "
                             f"({self.committee_file}).")
        outside = sorted(registered - set(self.labels))
        if outside:
            raise CommitteeError(f"Clientes da simulacao fora do comite: {outside} ({self.committee_file}). "
                             f"O arquivo e de outra regiao ou de outra lista de clientes?")
        self._checked = True

    def select(self, registered_clients, num_required, client_metadata=None):
        if not self._checked:
            self._check_registered(registered_clients)
        self.round_counter += 1
        # Devolve os cids com o MESMO tipo das chaves de registered_clients (o servidor compara
        # `client_id in self.selected_clients`).
        by_str = {str(c): c for c in registered_clients}
        selected = [by_str[c] for c in self.representatives]
        self.selection_log.append({
            "round": self.round_counter, "week_key": None,
            "metric": self.meta.get("distance_fn"),
            "mean_cost": None, "scale": None,
            "normalized_cost": self.meta.get("normalized_cost"),
            "representatives": list(self.representatives), "n_valid": len(registered_clients),
            "labels": {c: self.labels[c] for c in sorted(by_str)}, "fallback": None,
            "legacy_stability": bool(self.meta.get("legacy_stability", False)),
            "committee_file": self.committee_file,
            "latent_dim": self.meta.get("latent_dim"),
            "signature": self.meta.get("signature"),
        })
        return selected

    def __repr__(self):
        return (f"Fixed Committee Selection ({os.path.basename(self.committee_file)}: "
                f"{self.representatives})")


class RandomSelection(BaseSelectionStrategy):
    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)
        self.selection_log = []
        self.round_counter = 0

    def select(self, registered_clients, num_required, client_metadata=None):
        # Ordena para que a amostra dependa so de (seed, clientes registrados),
        # nao da ordem de conexao TCP (que e uma condicao de corrida entre processos)
        self.round_counter += 1
        available = sorted(registered_clients)
        selected = available if len(available) < num_required else self._rng.sample(available, num_required)
        self.selection_log.append({
            "round": self.round_counter, "week_key": None, "metric": None,
            "mean_cost": None, "scale": None, "normalized_cost": None,
            "representatives": [str(c) for c in selected], "n_valid": len(available),
            "labels": None, "fallback": None, "legacy_stability": False,
        })
        return selected

    def __repr__(self):
        return "Random Selection"


class AllSelection(BaseSelectionStrategy):
    """Todos os clientes registrados treinam em toda rodada (FL sem selecao).

    Exige `clients_per_round == required_clients` (`validate`, no inicio do servidor): com menos,
    o rotulo "all" mentiria sobre o que rodou. Sem sorteio, entao nao depende de semente."""

    def __init__(self):
        self.selection_log = []
        self.round_counter = 0

    def validate(self, clients_per_round: int, required_clients: int):
        if clients_per_round != required_clients:
            raise ValueError(f"--client_strategy all exige --clients_per_round == --required_clients "
                             f"({clients_per_round} != {required_clients}).")

    def select(self, registered_clients, num_required, client_metadata=None):
        self.round_counter += 1
        selected = sorted(registered_clients)
        self.selection_log.append({
            "round": self.round_counter, "week_key": None, "metric": None,
            "mean_cost": None, "scale": None, "normalized_cost": None,
            "representatives": [str(c) for c in selected], "n_valid": len(selected),
            "labels": None, "fallback": None, "legacy_stability": False,
        })
        return selected

    def __repr__(self):
        return "All Clients (no selection)"


class PerformanceError(ValueError):
    """Selecao por performance sem os dados de que precisa. Fatal no loop do servidor, como o
    `CommitteeError`: as demais excecoes so fecham a conexao e o servidor ficaria parado."""


class PerformanceSelection(BaseSelectionStrategy):
    """Treinam os `num_required` clientes em que o modelo global vai PIOR (top-k guloso).

    Porta do `PerformanceBasedClientManager` do repo de referencia (branch
    `performance-based-selection`), com uma diferenca deliberada: o sinal e a loss de VALIDACAO
    que cada cliente devolve ao avaliar o modelo global (INITIAL_EVAL para a 1a rodada,
    GLOBAL_EVAL da rodada anterior para as seguintes), nao a de teste — a referencia ranqueava
    pelo teste, o que deixava o teste guiar o treino. `FLServerState.receive_metrics` grava esse
    valor em `registered_clients[cid]["last_eval_loss"]`.

    Deterministico: sem sorteio e sem exploracao; empate resolvido pelo cid (texto). Loss
    NaN/inf conta como a pior (um cliente divergido e selecionado), com WARNING.
    """

    LOSS_KEY = "last_eval_loss"

    def __init__(self):
        self.selection_log = []
        self.round_counter = 0

    def validate(self, clients_per_round: int, required_clients: int):
        """Checagem de partida (no inicio do servidor)."""
        if not 1 <= clients_per_round <= required_clients:
            raise PerformanceError(f"--client_strategy performance exige 1 <= --clients_per_round <= "
                                   f"--required_clients ({clients_per_round}, {required_clients}).")

    def select(self, registered_clients, num_required, client_metadata=None):
        if num_required > len(registered_clients):
            raise PerformanceError(f"--clients_per_round {num_required} maior que o numero de clientes "
                                   f"registrados ({len(registered_clients)}).")
        missing = sorted(str(c) for c, info in registered_clients.items()
                         if not isinstance(info, dict) or info.get(self.LOSS_KEY) is None)
        if missing:
            raise PerformanceError(f"Clientes sem loss de avaliacao para o ranking: {missing}.")

        self.round_counter += 1
        losses = {c: float(registered_clients[c][self.LOSS_KEY]) for c in registered_clients}
        non_finite = sorted(str(c) for c, v in losses.items() if not np.isfinite(v))
        if non_finite:
            log(WARNING, f"Loss nao finita para {non_finite}: contam como os piores no ranking.")
        rank_key = lambda c: (-losses[c] if np.isfinite(losses[c]) else -np.inf, str(c))
        ranking = sorted(registered_clients, key=rank_key)
        selected = ranking[:num_required]
        self.selection_log.append({
            "round": self.round_counter, "week_key": None, "metric": None,
            "mean_cost": None, "scale": None, "normalized_cost": None,
            "representatives": [str(c) for c in selected], "n_valid": len(ranking),
            "labels": None, "fallback": None, "legacy_stability": False,
            "ranking": {str(c): losses[c] for c in ranking},
            "order": "worst",
        })
        log(INFO, f"Selecao por performance (piores primeiro): "
                  f"{ {str(c): round(losses[c], 6) for c in selected} }")
        return selected

    def __repr__(self):
        return "Performance-based Selection (worst validation loss first)"


class RoundRobinSelection(BaseSelectionStrategy):
    def __init__(self):
        self.last_index = 0

    def select(self, registered_clients, num_required, client_metadata=None):
        available = sorted(list(registered_clients))
        total = len(available)
        if total == 0: return []

        selected = []
        for _ in range(num_required):
            client = available[self.last_index % total]
            selected.append(client)
            self.last_index += 1

        return list(set(selected))  # Remove duplicatas se num_required > total

    def __repr__(self):
        return "Robin Selection"
