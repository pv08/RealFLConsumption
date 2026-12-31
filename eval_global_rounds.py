"""Teste offline dos modelos globais salvos por rodada de uma simulacao FL.

O servidor salva o modelo global de toda avaliacao em `<run_dir>/server/ckpt/<Model>/`
(`global_model_init.pth` e `global_model_round-<r>.pth`) e descreve cada um em `index.jsonl`
(perda/metricas ponderadas de validacao e `new_best`). Na simulacao, os clientes testam so o
modelo da ULTIMA rodada; este script testa, nos mesmos dados e pelo mesmo caminho do cliente
(`ClientLearning.test_model`), o modelo de qualquer rodada — em geral a melhor pela validacao.

Saidas em `<run_dir>/results/<Model>/offline/` (ou `--out_dir`), por rodada testada:
  - `global_model_cids_tests_<tag>.pkl` — mesmo formato de `global_model_cids_tests.pkl`
    (`{cid: {"results": ..., "inverted_results": ...}}`);
  - `global_model_cids_tests_<tag>.csv` — uma linha por cliente com as metricas escaladas e
    em kW (`inv_*`).
`<tag>` = `init` ou `round-<r>`.

Exemplos:
  python eval_global_rounds.py --run_dir etc/fl/austin/all/cseed520012-sseed0
  python eval_global_rounds.py --run_dir etc/fl/austin/all/cseed520012-sseed0 --rounds best last
  python eval_global_rounds.py --run_dir etc/fl/austin/all/cseed520012-sseed0 --rounds all

Runs anteriores a 2026-12-29 nao tem `index.jsonl` e sao recusados: os checkpoints deles
contem o modelo inicial, nao o agregado.
"""
import csv
import glob
import json
import os
import pickle
import sys
from argparse import ArgumentParser, Namespace

import numpy as np
import torch as T

from src.client_learning import ClientLearning
from src.utils.functions import get_available_clients_location, mkdir_if_not_exists

LOCATIONS = ("austin", "california", "newyork", "puertorico")
MODELS = ("rnn", "lstm", "gru", "cnn")
METRICS = ("mse", "rmse", "mae", "mape", "r2", "nrmse", "pinball")


def parse_args(argv=None):
    p = ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run_dir", required=True, help="Diretorio da simulacao (o --run_dir do servidor).")
    p.add_argument("--rounds", nargs="+", default=["best"],
                   help="best | last | init | all | numeros de rodada (0-based). Padrao: best.")
    p.add_argument("--loc", choices=LOCATIONS, default=None,
                   help="Localidade; inferida de <...>/fl/<loc>/... quando omitida.")
    p.add_argument("--model_name", choices=MODELS, default=None,
                   help="Arquitetura; inferida do unico diretorio em server/ckpt quando omitida.")
    p.add_argument("--filter_bs", nargs="+", default=None,
                   help="Clientes a testar (padrao: todos da localidade, como o generate_simulation.py).")
    p.add_argument("--data_path", default=None, help="Padrao: dataset/pecanstreet/15min/<loc>/train/")
    p.add_argument("--test_path", default=None, help="Padrao: dataset/pecanstreet/15min/<loc>/test/")
    p.add_argument("--num_lags", type=int, default=96)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if T.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default=None, help="Padrao: <run_dir>/results/<Model>/offline/")
    return p.parse_args(argv)


def infer_loc(run_dir):
    parts = os.path.normpath(os.path.abspath(run_dir)).split(os.sep)
    for i in range(len(parts) - 1):
        if parts[i] == "fl" and parts[i + 1] in LOCATIONS:
            return parts[i + 1]
    sys.exit(f"Nao consegui inferir a localidade de {run_dir}; passe --loc.")


def infer_model_dir(run_dir, model_name):
    dirs = sorted(d for d in glob.glob(f"{run_dir}/server/ckpt/*") if os.path.isdir(d))
    if model_name is not None:
        match = [d for d in dirs if os.path.basename(d).lower() == model_name]
        if not match:
            sys.exit(f"Nenhum server/ckpt/<Model> de {model_name} em {run_dir}.")
        return match[0]
    if len(dirs) != 1:
        sys.exit(f"{len(dirs)} diretorios em {run_dir}/server/ckpt; passe --model_name.")
    return dirs[0]


def read_index(ckpt_dir):
    path = f"{ckpt_dir}/index.jsonl"
    if not os.path.exists(path):
        sys.exit(f"{path} nao existe. Runs anteriores a 2026-12-29 salvavam so o modelo inicial "
                 f"(com o nome da rodada); nao ha o que testar neles.")
    entries = []
    with open(path, errors="replace") as f:
        for n, line in enumerate(f, 1):
            line = line.strip().strip("\x00")
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                # Simulacao interrompida no meio da escrita: a linha some, o resto vale.
                print(f"AVISO: index.jsonl linha {n} ilegivel (simulacao interrompida?); ignorada.")
    usable = []
    for e in entries:
        ckpt = f"{ckpt_dir}/{e['ckpt']}"
        if not os.path.exists(ckpt) or os.path.getsize(ckpt) == 0:
            print(f"AVISO: {e['ckpt']} ausente ou vazio; rodada ignorada.")
            continue
        usable.append(e)
    if not usable:
        sys.exit(f"Nenhum checkpoint utilizavel em {ckpt_dir}.")
    return usable


def resolve_rounds(requested, entries):
    """Devolve as linhas do indice a testar, sem repeticao, na ordem das rodadas."""
    trained = [e for e in entries if e["round"] is not None]
    by_round = {e["round"]: e for e in trained}
    chosen = []
    for r in requested:
        if r == "all":
            chosen += entries
        elif r == "init":
            init = [e for e in entries if e["round"] is None]
            if not init:
                sys.exit("O indice nao tem o modelo inicial.")
            chosen += init
        elif r == "best":
            best = [e for e in trained if e["new_best"]]
            if not best:
                sys.exit("Nenhuma rodada de treino no indice.")
            chosen.append(best[-1])
        elif r == "last":
            if not trained:
                sys.exit("Nenhuma rodada de treino no indice.")
            chosen.append(trained[-1])
        else:
            try:
                n = int(r)
            except ValueError:
                sys.exit(f"--rounds: valor invalido {r!r} (best | last | init | all | inteiro).")
            if n not in by_round:
                sys.exit(f"Rodada {n} nao esta no indice (ha {sorted(by_round)}).")
            chosen.append(by_round[n])
    seen, out = set(), []
    for e in sorted(chosen, key=lambda e: -1 if e["round"] is None else e["round"]):
        if e["ckpt"] not in seen:
            seen.add(e["ckpt"])
            out.append(e)
    return out


def tag_of(entry):
    return "init" if entry["round"] is None else f"round-{entry['round']}"


def client_args(args, cid):
    return Namespace(filter_bs=str(cid), data_path=args.data_path, test_path=args.test_path,
                     model_name=args.model_name, num_lags=args.num_lags,
                     num_workers=args.num_workers, device=args.device)


def main(argv=None):
    args = parse_args(argv)
    run_dir = args.run_dir.rstrip("/")
    args.loc = args.loc or infer_loc(run_dir)
    ckpt_dir = infer_model_dir(run_dir, args.model_name)
    model_dir_name = os.path.basename(ckpt_dir)
    args.model_name = args.model_name or model_dir_name.lower()
    args.data_path = args.data_path or f"dataset/pecanstreet/15min/{args.loc}/train/"
    args.test_path = args.test_path or f"dataset/pecanstreet/15min/{args.loc}/test/"
    out_dir = args.out_dir or f"{run_dir}/results/{model_dir_name}/offline"
    cids = args.filter_bs or [str(c) for c in get_available_clients_location(args.loc)]

    entries = read_index(ckpt_dir)
    targets = resolve_rounds(args.rounds, entries)
    print(f"run={run_dir} loc={args.loc} model={args.model_name} device={args.device} clientes={len(cids)}")
    bests = [e for e in entries if e["new_best"]]
    best_ckpt = bests[-1]["ckpt"] if bests else None
    for e in entries:
        mark = " <- melhor" if e["ckpt"] == best_ckpt else ""
        print(f"  {tag_of(e):>9}  val ponderada={e['weighted_loss']:.6g}{mark}")

    # Um ClientLearning por cliente, reaproveitado entre rodadas (carrega os dados uma vez).
    learners = {cid: ClientLearning(args=client_args(args, cid), cid=cid, seed=0) for cid in cids}
    mkdir_if_not_exists(out_dir)
    for e in targets:
        state = T.load(f"{ckpt_dir}/{e['ckpt']}", map_location="cpu")
        params = [v.numpy() for v in state.values()]
        tests = {}
        for cid, learner in learners.items():
            results, inverted = learner.test_model(params)
            learner.clean_up()
            tests[cid] = {"results": results, "inverted_results": inverted}
        tag = tag_of(e)
        with open(f"{out_dir}/global_model_cids_tests_{tag}.pkl", "wb") as f:
            pickle.dump(tests, f)
        with open(f"{out_dir}/global_model_cids_tests_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["round", "ckpt", "val_weighted_loss", "cid"] + list(METRICS) + [f"inv_{m}" for m in METRICS])
            for cid, t in tests.items():
                w.writerow([e["round"], e["ckpt"], e["weighted_loss"], cid]
                           + [t["results"][m] for m in METRICS]
                           + [t["inverted_results"][m] for m in METRICS])
        inv_rmse = np.mean([t["inverted_results"]["rmse"] for t in tests.values()])
        inv_mae = np.mean([t["inverted_results"]["mae"] for t in tests.values()])
        print(f"{tag}: media entre clientes no teste — RMSE {inv_rmse:.4f} kW, MAE {inv_mae:.4f} kW "
              f"-> {out_dir}/global_model_cids_tests_{tag}.pkl")


if __name__ == "__main__":
    main()
