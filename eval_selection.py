"""Avalia OFFLINE a qualidade do mecanismo de selecao, sem rodar nenhuma simulacao federada.

Le as assinaturas latentes produzidas por `pretrain_selection_vae.py` (ou o `client_latents.pkl`
despejado por uma simulacao) e, para cada janela semanal e cada metrica de distancia, mede o
quao bem os clientes se separam em `--clients_per_round` grupos e quem seriam os representantes.

Por que existe: sem isto, a unica forma de julgar a selecao e a loss global do FL, que mistura o
efeito da selecao com o do agregador, o do modelo e o do acaso da semente. Aqui da para comparar
`latent_dim`, metricas e regimes do VAE por poucos minutos de CPU, em vez de uma matriz inteira
de simulacoes.

    python eval_selection.py --loc austin --clients_per_round 5

Saida: etc/TimeVAE/<loc>/results/clusters/selection_quality_<tag>.csv, uma linha por
(semana, metrica), mais um resumo por semana da metrica vencedora e da rotatividade do comite.
"""
import glob
import os
import pickle
from argparse import ArgumentParser
from logging import INFO, WARNING

import numpy as np
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.base.clustering import BaseClustering
from src.base.selection_strategy import DISTANCE_FUNCTIONS, LEGACY_DISTANCE_FUNCTIONS
from src.utils.functions import mkdir_if_not_exists
from src.utils.logger import log


def load_signatures(args):
    """{cid: assinatura} a partir dos .pkl do pre-treino ou de um client_latents.pkl."""
    if args.latents_pkl:
        payload = pickle.load(open(args.latents_pkl, "rb"))
        return payload["latents"], os.path.basename(args.latents_pkl)

    pattern = f'etc/TimeVAE/{args.loc}/latents/*-{args.mode}-ld{args.latent_dim}-*.pkl'
    paths = sorted(glob.glob(pattern))
    if args.config_hash:
        paths = [p for p in paths if p.endswith(f"-{args.config_hash}.pkl")]
    if not paths:
        raise SystemExit(f"Nenhuma assinatura casou com {pattern}. Rode pretrain_selection_vae.py "
                         f"antes, ou passe --latents_pkl.")

    # Assinaturas de configuracoes diferentes nao sao comparaveis entre si: vivem em espacos
    # latentes de VAEs distintos. Se houver mais de um hash, exige que se escolha um.
    by_hash = {}
    for p in paths:
        by_hash.setdefault(os.path.basename(p).rsplit("-", 1)[1][:-4], []).append(p)
    if len(by_hash) > 1 and not args.config_hash:
        raise SystemExit(
            f"{len(by_hash)} configuracoes diferentes em etc/TimeVAE/{args.loc}/latents/: "
            f"{ {h: len(v) for h, v in by_hash.items()} }. Assinaturas de VAEs diferentes vivem em "
            f"espacos distintos e nao sao comparaveis. Escolha uma com --config_hash <hash>.")

    cfg_hash = args.config_hash or next(iter(by_hash))
    sigs = {}
    for p in by_hash[cfg_hash]:
        payload = pickle.load(open(p, "rb"))
        sigs[str(payload["client"])] = payload["latent_space"]
    return sigs, cfg_hash


def week_keys(signatures):
    """Janelas semanais presentes em TODOS os clientes, em ordem.

    So a intersecao e comparavel: uma semana que existe para parte dos clientes clusterizaria um
    subconjunto diferente, e a rotatividade do comite entre semanas deixaria de significar algo."""
    per_client = [set(v) for v in signatures.values() if isinstance(v, dict)]
    if not per_client:
        return [None]                      # modo fixed: uma unica janela, sem chave
    common = set.intersection(*per_client)
    dropped = set.union(*per_client) - common
    if dropped:
        log(WARNING, f"{len(dropped)} janela(s) descartada(s) por nao existirem em todos os "
                     f"clientes: {sorted(dropped, key=lambda k: int(k.split('_')[1]))[:5]}...")
    return sorted(common, key=lambda k: int(k.split("_")[1]))


def matrix(signatures, key):
    cids = sorted(signatures)
    X = np.array([signatures[c] if key is None else signatures[c][key] for c in cids])
    return X, cids


def score_metric(X, n_clusters, dist_fn, n_bootstrap, legacy):
    model = BaseClustering(n_clusters=n_clusters, distance_fn=dist_fn, min_cluster_size=1)
    stab = model.centroid_stability(X, n_bootstrap=n_bootstrap, legacy=legacy)

    final = BaseClustering(n_clusters=n_clusters, distance_fn=dist_fn, min_cluster_size=1)
    labels = final.fit_predict(X)
    reps = final.get_representatives()

    row = {"normalized_cost": stab["normalized_cost"], "mean_cost": stab["mean_cost"],
           "scale": stab["scale"], "silhouette": np.nan,
           "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    # Os tres indices internos exigem ao menos 2 grupos nao vazios e menos grupos que amostras.
    if 1 < len(set(labels)) < len(X):
        row["silhouette"] = float(silhouette_score(X, labels, metric=dist_fn))
        row["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        row["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    return row, labels, reps


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def main():
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--loc", type=str, default="austin")
    parser.add_argument("--mode", type=str, default="weekly", choices=["weekly", "fixed"])
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--config_hash", type=str, default=None,
                        help="Restringe a uma configuracao de VAE (o sufixo do nome do arquivo).")
    parser.add_argument("--latents_pkl", type=str, default=None,
                        help="Le de um client_latents.pkl de simulacao em vez do diretorio latents/.")
    parser.add_argument("--clients_per_round", type=int, default=5,
                        help="Numero de clusters = tamanho do comite, igual ao da simulacao.")
    parser.add_argument("--n_bootstrap", type=int, default=50)
    parser.add_argument("--legacy_stability", action="store_true",
                        help="Usa o criterio antigo (argmax do custo) e as distancias quebradas, "
                             "para quantificar o efeito da correcao.")
    parser.add_argument("--tag", type=str, default="", help="Sufixo do nome do CSV.")
    args = parser.parse_args()

    signatures, cfg_hash = load_signatures(args)
    distances = LEGACY_DISTANCE_FUNCTIONS if args.legacy_stability else DISTANCE_FUNCTIONS
    keys = week_keys(signatures) if args.mode == "weekly" else [None]
    log(INFO, f"{len(signatures)} clientes, {len(keys)} janela(s), {len(distances)} metricas, "
              f"config {cfg_hash}, comite de {args.clients_per_round}")

    rows, winners = [], []
    for key in keys:
        X, cids = matrix(signatures, key)
        if len(cids) <= args.clients_per_round:
            log(WARNING, f"{key}: {len(cids)} clientes <= comite de {args.clients_per_round}; pulando.")
            continue
        per_metric = {}
        for name, fn in distances.items():
            try:
                row, labels, reps = score_metric(X, args.clients_per_round, fn,
                                                 args.n_bootstrap, args.legacy_stability)
            except Exception as exc:
                log(WARNING, f"{key}/{name}: descartada ({type(exc).__name__}: {exc})")
                continue
            reps_cids = [cids[i] for i in reps]
            sizes = np.bincount(labels, minlength=args.clients_per_round).tolist()
            per_metric[name] = (row, reps_cids)
            rows.append({"loc": args.loc, "mode": args.mode, "latent_dim": args.latent_dim,
                         "config_hash": cfg_hash, "week": key or "all", "metric": name,
                         "n_clients": len(cids), "n_clusters": args.clients_per_round,
                         "cluster_sizes": "|".join(map(str, sizes)),
                         "representatives": "|".join(map(str, reps_cids)),
                         "legacy_stability": args.legacy_stability, **row})
        if not per_metric:
            continue
        # Mesmo criterio da simulacao (selection_strategy._pick_metric).
        best = (max if args.legacy_stability else min)(
            per_metric, key=lambda m: (per_metric[m][0]["mean_cost"] if args.legacy_stability
                                       else per_metric[m][0]["normalized_cost"]))
        winners.append({"week": key or "all", "metric": best,
                        "normalized_cost": per_metric[best][0]["normalized_cost"],
                        "silhouette": per_metric[best][0]["silhouette"],
                        "representatives": per_metric[best][1]})

    for i, w in enumerate(winners):
        w["jaccard_prev"] = np.nan if i == 0 else jaccard(winners[i - 1]["representatives"],
                                                          w["representatives"])
    chosen = {r for w in winners for r in w["representatives"]}
    for row in rows:
        row["winning_metric"] = next((w["metric"] for w in winners if w["week"] == row["week"]), None)
        row["is_winner"] = row["metric"] == row["winning_metric"]
        row["jaccard_prev"] = next((w["jaccard_prev"] for w in winners if w["week"] == row["week"]), np.nan)

    tag = args.tag or ("legacy" if args.legacy_stability else cfg_hash)
    out_dir = f'etc/TimeVAE/{args.loc}/results/clusters'
    mkdir_if_not_exists(out_dir)
    out = f'{out_dir}/selection_quality_{args.mode}_ld{args.latent_dim}_{tag}.csv'
    pd.DataFrame(rows).to_csv(out, index=False)

    print(f"\n{'janela':>10} {'metrica vencedora':>20} {'custo_norm':>11} {'silhueta':>9} "
          f"{'Jaccard c/ anterior':>20}  comite")
    for w in winners:
        j = "-" if np.isnan(w["jaccard_prev"]) else f"{w['jaccard_prev']:.2f}"
        print(f"{w['week']:>10} {w['metric']:>20} {w['normalized_cost']:11.4f} "
              f"{w['silhouette']:9.3f} {j:>20}  {','.join(map(str, sorted(w['representatives'])))}")
    if len(winners) > 1:
        js = [w["jaccard_prev"] for w in winners[1:]]
        counts = pd.Series([m["metric"] for m in winners]).value_counts()
        print(f"\nRotatividade do comite: Jaccard medio entre semanas consecutivas "
              f"{np.mean(js):.3f} (min {np.min(js):.2f}, max {np.max(js):.2f})")
        print(f"Cobertura: {len(chosen)}/{len(signatures)} clientes entram em algum comite")
        print(f"Metrica vencedora: {', '.join(f'{m} em {c}/{len(winners)} semanas' for m, c in counts.items())}")
    print(f"\nCSV: {out}  ({len(rows)} linhas)")


if __name__ == "__main__":
    main()
