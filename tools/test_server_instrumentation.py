"""E2 — verificacao da instrumentacao do servidor de FL.

Dirige um `FLServerState` de verdade na CPU (sem sockets e sem dataset) com clientes falsos,
e checa o que a analise do artigo precisa que exista depois de uma simulacao:
  1. `selection_log.jsonl` com uma linha por rodada, com metrica/janela/custo/rotulos;
  2. `client_latents.pkl` com as assinaturas que a selecao de fato usou;
  3. `latent_space` sai de `metrics` sempre — inclusive quando vem None (antes vazava para
     `evaluations_received`) e inclusive quando a chave nem vem (antes era KeyError).
"""
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.base.aggregation_strategy import Aggregator
from src.base.selection_strategy import RandomSelection, TimeVAEWeeklyRepresentativeSelection
from src.fl_manager import FLServerState

LATENT_DIM, N_CLIENTS, PER_ROUND, MAX_ROUNDS, N_WEEKS = 8, 6, 2, 3, 3

fails = []
def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond: fails.append(name)


def make_state(strategy, tmp):
    os.chdir(tmp)
    return FLServerState(selection_strategy=strategy, aggr_strategy=Aggregator(aggregation_alg="fedavg"),
                         required_clients=N_CLIENTS, clients_per_round=PER_ROUND,
                         max_rounds=MAX_ROUNDS, optimize_clients=False,
                         disable_blockchain=True, seed=0, loc="austin", epochs=1)


def checkin(state, cid):
    state.register_client(cid, {"device": "cpu", "model_name": "lstm",
                                "input_dim": 4, "output_dim": 1, "lags": 8})


def send_metrics(state, cid, latent_space, include_key=True):
    """Reproduz o payload de `app-client.py`: {instances, loss, metrics, latent_space}."""
    metrics = {"instances": 10, "loss": 0.5, "metrics": {"MSE": 0.5}}
    if include_key:
        metrics["latent_space"] = latent_space
    state.receive_metrics(cid, metrics)
    return metrics


# --------------------------------------------------------------- 1. estrategia semanal
print("1) Estrategia semanal: selection_log.jsonl e client_latents.pkl")
tmp = tempfile.mkdtemp(prefix="e2-weekly-")
origin = os.getcwd()
try:
    rng = np.random.RandomState(0)
    centers = rng.normal(0, 1, size=(PER_ROUND, LATENT_DIM)) * 6.0
    latents = {}
    for i in range(N_CLIENTS):
        latents[f"c{i}"] = {f"week_{w}": centers[(i + w) % PER_ROUND] + rng.normal(0, .2, LATENT_DIM)
                            for w in range(1, N_WEEKS + 1)}

    strategy = TimeVAEWeeklyRepresentativeSelection(rounds_per_week=1, min_cluster_size=1,
                                                    n_bootstrap=10, seed=0)
    state = make_state(strategy, tmp)
    for i in range(N_CLIENTS):
        checkin(state, f"c{i}")
    check("fase vira INITIAL_EVAL apos o quorum", state.phase == "INITIAL_EVAL")

    # INITIAL_EVAL: todos avaliam e devolvem a assinatura latente
    leftovers = [send_metrics(state, f"c{i}", latents[f"c{i}"]) for i in range(N_CLIENTS)]
    check("latent_space removido de metrics em todos os casos",
          all("latent_space" not in m for m in leftovers))
    check("latent_space nao vazou para evaluations_received",
          all("latent_space" not in v for v in state.evaluations_received.values()) or not state.evaluations_received)

    model = state.model_name
    lat_path = f"etc/fl/logs/{model}/client_latents.pkl"
    check("client_latents.pkl escrito", os.path.exists(lat_path), lat_path)
    dump = pickle.load(open(lat_path, "rb"))
    check("dump traz os latentes dos N clientes", len(dump["latents"]) == N_CLIENTS,
          f"{len(dump['latents'])} clientes, seed={dump['seed']}, strategy={dump['strategy']!r}")
    check("dump preserva a estrutura semanal",
          sorted(dump["latents"]["c0"]) == [f"week_{w}" for w in range(1, N_WEEKS + 1)])

    # rodadas seguintes: GLOBAL_EVAL -> nova selecao
    for _ in range(MAX_ROUNDS - 1):
        state.phase = "GLOBAL_EVAL"
        state.evaluations_received = {}
        for i in range(N_CLIENTS):
            send_metrics(state, f"c{i}", None)

    log_path = f"etc/fl/logs/{model}/selection_log.jsonl"
    check("selection_log.jsonl escrito", os.path.exists(log_path), log_path)
    lines = [json.loads(l) for l in open(log_path)]
    check("uma linha por rodada", len(lines) == MAX_ROUNDS, f"{len(lines)} linhas / {MAX_ROUNDS} rodadas")
    check("janela avanca a cada rodada",
          [l["week_key"] for l in lines] == [f"week_{w}" for w in range(1, MAX_ROUNDS + 1)],
          str([l["week_key"] for l in lines]))
    check("cada linha traz metrica, custo e rotulos",
          all(l["metric"] and l["normalized_cost"] is not None and l["labels"] for l in lines),
          f"metricas={[l['metric'] for l in lines]}")
    check("rotulos cobrem todos os clientes", all(len(l["labels"]) == N_CLIENTS for l in lines))
    check("comite registrado tem clients_per_round membros",
          all(len(l["representatives"]) == PER_ROUND for l in lines))
    check("fl_round anexado a cada linha", all("fl_round" in l for l in lines),
          str([l["fl_round"] for l in lines]))
    check("history['client_selection'] carrega a entrada de selecao",
          all(h["selection"] is not None for h in state.history["client_selection"]))
finally:
    os.chdir(origin); shutil.rmtree(tmp, ignore_errors=True)

# --------------------------------------------------------------- 2. random / sem latente
print("\n2) Estrategia random: latent_space None e chave ausente")
tmp = tempfile.mkdtemp(prefix="e2-random-")
try:
    state = make_state(RandomSelection(seed=0), tmp)
    for i in range(N_CLIENTS):
        checkin(state, f"c{i}")
    # metade manda None, metade nem manda a chave (o KeyError antigo)
    left = []
    for i in range(N_CLIENTS):
        left.append(send_metrics(state, f"c{i}", None, include_key=(i % 2 == 0)))
    check("nenhum KeyError com a chave ausente", True)
    check("nenhum None vazou para evaluations_received",
          all("latent_space" not in v for v in state.evaluations_received.values()))
    model = state.model_name
    check("sem latentes, nenhum client_latents.pkl e escrito",
          not os.path.exists(f"etc/fl/logs/{model}/client_latents.pkl"))
    lines = [json.loads(l) for l in open(f"etc/fl/logs/{model}/selection_log.jsonl")]
    check("random tambem registra a selecao", len(lines) == 1 and lines[0]["metric"] is None,
          f"representantes={lines[0]['representatives']}")
finally:
    os.chdir(origin); shutil.rmtree(tmp, ignore_errors=True)

print("\n" + ("TODAS AS VERIFICACOES PASSARAM" if not fails else f"FALHAS: {fails}"))
sys.exit(1 if fails else 0)
