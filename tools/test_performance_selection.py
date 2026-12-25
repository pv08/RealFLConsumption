"""Verificacao da selecao por performance (`--client_strategy performance`).

Dirige um `FLServerState` de verdade na CPU (sem sockets e sem dataset) com clientes falsos que
devolvem losses de avaliacao diferentes a cada fase, e checa:
  1. a 1a rodada treina os k clientes de maior loss no INITIAL_EVAL;
  2. cada rodada seguinte re-ranqueia pela loss do GLOBAL_EVAL anterior;
  3. os demais ficam em `defer`; ninguem recebe `req_latent_space`;
  4. selection_log.jsonl / history registram o ranking;
  5. empate pelo cid, NaN conta como o pior, e as checagens falham alto.
"""
import importlib.util
import json
import math
import os
import pickle
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.base.aggregation_strategy import Aggregator
from src.base.selection_strategy import PerformanceSelection, PerformanceError
from src.fl_manager import FLServerState

N_CLIENTS, K, MAX_ROUNDS = 6, 2, 3
CIDS = [str(1000 + i) for i in range(N_CLIENTS)]
# Loss de cada cliente em cada avaliacao: indice 0 = INITIAL_EVAL, r+1 = GLOBAL_EVAL da rodada r.
# A ultima avaliacao (GLOBAL_EVAL da ultima rodada) nao alimenta nenhuma selecao.
LOSSES = [
    {"1000": 0.1, "1001": 0.9, "1002": 0.3, "1003": 0.8, "1004": 0.2, "1005": 0.4},  # -> 1001, 1003
    {"1000": 0.7, "1001": 0.1, "1002": 0.6, "1003": 0.1, "1004": 0.2, "1005": 0.3},  # -> 1000, 1002
    {"1000": 0.1, "1001": 0.2, "1002": 0.1, "1003": 0.3, "1004": 0.5, "1005": 0.5},  # -> 1004, 1005 (empate)
    {c: 0.0 for c in CIDS},
]
EXPECTED = [["1001", "1003"], ["1000", "1002"], ["1004", "1005"]]

fails = []
def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


def expect_error(name, fn, exc_types=(PerformanceError,)):
    try:
        fn()
    except exc_types as e:
        check(name, True, f"{type(e).__name__}: {e}")
        return
    check(name, False, "nenhum erro levantado")


class FakeMsg:
    def __init__(self, cid):
        self.request = {"content": {"client_id": cid}}
        self.pushed = []

    def trigger_delayed_response(self, content):
        self.pushed.append(content)


def task(state, cid):
    return state.check_task(cid, FakeMsg(cid))


def checkin(state, cid):
    state.register_client(cid, {"device": "cpu", "model_name": "lstm",
                                "input_dim": 4, "output_dim": 1, "lags": 8})


def send_metrics(state, cid, loss):
    state.receive_metrics(cid, {"instances": 10, "loss": loss, "metrics": {"MSE": loss}})


def send_update(state, cid):
    params = [w.copy() for w in state.global_weights]
    res = (params, [0.4], 100, 0.4, {"MSE": 0.4}, [0.5], 20, 0.5, {"MSE": 0.5}, 1.0)
    return state.receive_update(cid, res)


origin = os.getcwd()
tmp = tempfile.mkdtemp(prefix="perf-selection-")
try:
    os.chdir(tmp)

    print("1) Simulacao com selecao por performance")
    strategy = PerformanceSelection()
    strategy.validate(K, N_CLIENTS)
    run_dir = "etc/fl/austin/performance/cseed0-sseed0"
    state = FLServerState(selection_strategy=strategy, aggr_strategy=Aggregator(aggregation_alg="fedavg"),
                          required_clients=N_CLIENTS, clients_per_round=K, max_rounds=MAX_ROUNDS,
                          optimize_clients=False, disable_blockchain=True, seed=0, loc="austin",
                          epochs=1, run_dir=run_dir)
    for c in CIDS:
        checkin(state, c)
    check("fase vira INITIAL_EVAL apos o quorum", state.phase == "INITIAL_EVAL")
    tasks = {c: task(state, c) for c in CIDS}
    check("todos recebem evaluate no INITIAL_EVAL", all(t == "evaluate" for t, _ in tasks.values()))
    check("ninguem recebe req_latent_space", not any(d["req_latent_space"] for _, d in tasks.values()))
    for c in CIDS:
        send_metrics(state, c, LOSSES[0][c])

    for r in range(MAX_ROUNDS):
        check(f"rodada {r}: fase TRAINING", state.phase == "TRAINING", state.phase)
        tasks = {c: task(state, c)[0] for c in CIDS}
        trained = sorted(c for c, t in tasks.items() if t == "train")
        check(f"rodada {r}: treinam os de maior loss da avaliacao anterior", trained == EXPECTED[r],
              f"{trained} (esperado {EXPECTED[r]})")
        check(f"rodada {r}: os demais ficam em defer",
              all(t == "defer" for c, t in tasks.items() if c not in trained))
        for c in trained:
            send_update(state, c)
        check(f"rodada {r}: agrega e vai para GLOBAL_EVAL", state.phase == "GLOBAL_EVAL", state.phase)
        for c in CIDS:
            send_metrics(state, c, LOSSES[r + 1][c])

    check("simulacao termina apos max_rounds", state.simulation_over, f"rodada {state.current_round}")
    for c in CIDS:
        state.receive_test(c, {"loss": 0.1})

    model = state.model_name
    hist = pickle.load(open(f"{run_dir}/logs/{model}/history_simulation.pkl", "rb"))
    check("history['client_selection'] com os selecionados de cada rodada",
          [sorted(h["clients"]) for h in hist["client_selection"]] == EXPECTED)
    lines = [json.loads(l) for l in open(f"{run_dir}/logs/{model}/selection_log.jsonl")]
    check("selection_log.jsonl: uma linha por rodada", len(lines) == MAX_ROUNDS, f"{len(lines)} linhas")
    check("selection_log.jsonl: ranking = losses da avaliacao anterior",
          all(l["ranking"] == LOSSES[i] for i, l in enumerate(lines)))
    check("selection_log.jsonl: ranking em ordem decrescente de loss",
          all(list(l["ranking"].values()) == sorted(l["ranking"].values(), reverse=True) for l in lines))

    print("\n2) Casos de borda")
    s = PerformanceSelection()
    reg = {c: {"last_eval_loss": 0.5} for c in CIDS}
    check("empate total resolvido pelo cid", s.select(reg, 2) == ["1000", "1001"])
    reg = {c: {"last_eval_loss": 0.5} for c in CIDS}
    reg["1004"]["last_eval_loss"] = math.nan
    reg["1002"]["last_eval_loss"] = math.inf
    check("NaN/inf contam como os piores", sorted(s.select(reg, 2)) == ["1002", "1004"])
    reg = {c: {"last_eval_loss": 0.5} for c in CIDS}
    del reg["1003"]["last_eval_loss"]
    expect_error("cliente sem loss", lambda: PerformanceSelection().select(reg, 2))
    expect_error("k maior que os registrados",
                 lambda: PerformanceSelection().select({c: {"last_eval_loss": 0.1} for c in CIDS}, N_CLIENTS + 1))
    expect_error("validate: clients_per_round > required_clients",
                 lambda: PerformanceSelection().validate(N_CLIENTS + 1, N_CLIENTS))
    expect_error("validate: clients_per_round 0", lambda: PerformanceSelection().validate(0, N_CLIENTS))
    check("PerformanceError e ValueError", issubclass(PerformanceError, ValueError))

    print("\n3) app-server.py")
    spec = importlib.util.spec_from_file_location("app_server", os.path.join(ROOT, "app-server.py"))
    app_server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_server)
    st = app_server.get_select_strategy("performance", cluster_size=2)
    check("get_select_strategy('performance') devolve PerformanceSelection", isinstance(st, PerformanceSelection))
    check("PerformanceSelection nao aciona o pedido de latente", "TimeVAE" not in type(st).__name__)
finally:
    os.chdir(origin)
    shutil.rmtree(tmp, ignore_errors=True)

print("\n" + ("TODAS AS VERIFICACOES PASSARAM" if not fails else f"FALHAS: {fails}"))
sys.exit(1 if fails else 0)
