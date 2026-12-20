"""E4.1: verificacao da selecao por comite fixo (`--client_strategy committee`).

Dirige um `FLServerState` de verdade na CPU (sem sockets e sem dataset) com clientes falsos e
um JSON de comite no formato do `cluster_latents.py`, e checa:
  1. nenhum cliente recebe `req_latent_space` no INITIAL_EVAL;
  2. so os representantes recebem `train`, em TODAS as rodadas; os demais ficam em `defer`;
  3. todos avaliam e a simulacao para depois de `max_rounds`;
  4. as saidas vao para `--run_dir` e o history registra o comite e o meta;
  5. as checagens de partida falham alto (arquivo ausente, clients_per_round errado,
     representante fora da simulacao, cliente fora do comite).
"""
import importlib.util
import json
import os
import pickle
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.base.aggregation_strategy import Aggregator
from src.base.selection_strategy import CommitteeSelection
from src.fl_manager import FLServerState

N_CLIENTS, MAX_ROUNDS = 7, 3
CIDS = [str(1000 + i) for i in range(N_CLIENTS)]
REPS = ["1001", "1004"]
LABELS = {c: (0 if i < 4 else 1) for i, c in enumerate(CIDS)}
META = {"loc": "austin", "latent_dim": 2, "signature": "test_curve",
        "distance_fn": "euclidean-squared", "normalized_cost": 0.09, "legacy_stability": False}

fails = []
def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


def write_committee(path, reps=REPS, cids=CIDS):
    payload = {"meta": META,
               "clients": {c: {"cluster": LABELS.get(c, 0), "cluster_representative": c in reps}
                           for c in cids}}
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def expect_error(name, fn, exc_types=(ValueError, FileNotFoundError)):
    try:
        fn()
    except exc_types as e:
        check(name, True, f"{type(e).__name__}: {e}")
        return
    check(name, False, "nenhum erro levantado")


class FakeMsg:
    """Conexao estacionada em long-polling: guarda o que o servidor empurrar depois."""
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


def send_metrics(state, cid):
    state.receive_metrics(cid, {"instances": 10, "loss": 0.5, "metrics": {"MSE": 0.5}})


def send_update(state, cid):
    params = [w.copy() for w in state.global_weights]
    res = (params, [0.4], 100, 0.4, {"MSE": 0.4}, [0.5], 20, 0.5, {"MSE": 0.5}, 1.0)
    return state.receive_update(cid, res)


origin = os.getcwd()
tmp = tempfile.mkdtemp(prefix="e4-committee-")
try:
    os.chdir(tmp)
    cfile = write_committee(os.path.join(tmp, "representative_in_2_clusters_ld2_euclidean-squared_test_curve.json"))

    # ----------------------------------------------------------- 1-4. simulacao completa
    print("1) Simulacao com comite fixo")
    strategy = CommitteeSelection(committee_file=cfile)
    strategy.validate(len(REPS))
    run_dir = "etc/fl/austin/committee_ld2_euclidean-squared_test_curve/cseed0-sseed0"
    state = FLServerState(selection_strategy=strategy, aggr_strategy=Aggregator(aggregation_alg="fedavg"),
                          required_clients=N_CLIENTS, clients_per_round=len(REPS), max_rounds=MAX_ROUNDS,
                          optimize_clients=False, disable_blockchain=True, seed=0, loc="austin",
                          epochs=1, run_dir=run_dir)
    for c in CIDS:
        checkin(state, c)
    check("fase vira INITIAL_EVAL apos o quorum", state.phase == "INITIAL_EVAL")

    tasks = {c: task(state, c) for c in CIDS}
    check("todos recebem evaluate no INITIAL_EVAL", all(t == "evaluate" for t, _ in tasks.values()))
    check("ninguem recebe req_latent_space", not any(d["req_latent_space"] for _, d in tasks.values()))

    for c in CIDS:
        send_metrics(state, c)

    trained_per_round = []
    for r in range(MAX_ROUNDS):
        check(f"rodada {r}: fase TRAINING", state.phase == "TRAINING", state.phase)
        tasks = {c: task(state, c)[0] for c in CIDS}
        trained = sorted(c for c, t in tasks.items() if t == "train")
        trained_per_round.append(trained)
        check(f"rodada {r}: so os representantes treinam", trained == REPS, str(trained))
        check(f"rodada {r}: os demais ficam em defer",
              all(t == "defer" for c, t in tasks.items() if c not in REPS))
        for c in REPS:
            send_update(state, c)
        check(f"rodada {r}: agrega e vai para GLOBAL_EVAL", state.phase == "GLOBAL_EVAL", state.phase)
        check(f"rodada {r}: todos avaliam o modelo agregado",
              all(task(state, c)[0] == "evaluate" for c in CIDS))
        for c in CIDS:
            send_metrics(state, c)

    check("simulacao termina apos max_rounds", state.simulation_over, f"rodada {state.current_round}")
    check("todos recebem stop", all(task(state, c)[0] == "stop" for c in CIDS))
    for c in CIDS:
        state.receive_test(c, {"loss": 0.1})

    model = state.model_name
    hist_path = f"{run_dir}/logs/{model}/history_simulation.pkl"
    check("history gravado dentro de --run_dir", os.path.exists(hist_path), hist_path)
    check("testes finais gravados dentro de --run_dir",
          os.path.exists(f"{run_dir}/results/{model}/global_model_cids_tests.pkl"))
    check("checkpoint global dentro de --run_dir", os.path.isdir(f"{run_dir}/server/ckpt/{model}"))
    check("nada escrito no layout antigo etc/fl/logs", not os.path.exists("etc/fl/logs"))
    hist = pickle.load(open(hist_path, "rb"))
    check("history['committee'] com arquivo, comite e meta",
          hist["committee"]["representatives"] == REPS and hist["committee"]["meta"]["latent_dim"] == 2
          and hist["committee"]["file"] == cfile)
    check("history['client_selection'] com o comite em toda rodada",
          [sorted(h["clients"]) for h in hist["client_selection"]] == [REPS] * MAX_ROUNDS)
    lines = [json.loads(l) for l in open(f"{run_dir}/logs/{model}/selection_log.jsonl")]
    check("selection_log.jsonl: uma linha por rodada com rotulos e ld",
          len(lines) == MAX_ROUNDS and all(l["labels"] == LABELS and l["latent_dim"] == 2 for l in lines),
          f"{len(lines)} linhas")

    # ----------------------------------------------------------- 5. checagens de partida
    print("\n2) Checagens de partida")
    expect_error("arquivo ausente", lambda: CommitteeSelection(os.path.join(tmp, "nao_existe.json")))
    expect_error("sem --committee_file", lambda: CommitteeSelection(None))
    expect_error("clients_per_round diferente do comite", lambda: CommitteeSelection(cfile).validate(5))
    empty = write_committee(os.path.join(tmp, "vazio.json"), reps=[])
    expect_error("comite sem representantes", lambda: CommitteeSelection(empty))
    s = CommitteeSelection(cfile)
    expect_error("representante ausente da simulacao",
                 lambda: s.select({c: {} for c in CIDS if c != "1004"}, 2))
    s = CommitteeSelection(cfile)
    expect_error("cliente da simulacao fora do comite",
                 lambda: s.select({**{c: {} for c in CIDS}, "9999": {}}, 2))

    # ----------------------------------------------------------- 6. CLI do servidor
    print("\n3) app-server.py")
    spec = importlib.util.spec_from_file_location("app_server", os.path.join(ROOT, "app-server.py"))
    app_server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_server)
    st = app_server.get_select_strategy("committee", cluster_size=3, committee_file=cfile)
    check("get_select_strategy('committee') devolve CommitteeSelection", isinstance(st, CommitteeSelection))
    check("CommitteeSelection nao aciona o pedido de latente",
          "TimeVAE" not in type(st).__name__)
finally:
    os.chdir(origin)
    shutil.rmtree(tmp, ignore_errors=True)

print("\n" + ("TODAS AS VERIFICACOES PASSARAM" if not fails else f"FALHAS: {fails}"))
sys.exit(1 if fails else 0)
