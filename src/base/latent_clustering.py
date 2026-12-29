"""Clustering OFFLINE das assinaturas latentes dos clientes.

O fluxo de treino (eval_timevae.py / generate_timevae_experiments.py) só treina e extrai; o
clustering fica fora dele. O ponto de entrada é `cluster_latents.py` (raiz do repositório), que
reproduz os produtos do repositório de referência (FederatedLearning-Consumption-Forecasting:
`timevae_generate_latents.py` + `clustering.py` + notebooks) com `build_signatures`,
`evaluate_latent_dim` e `committee_payload`, abaixo. Uso das funções por janela semanal:

    from src.base import latent_clustering as lc
    payloads, config = lc.load_latents("austin", latent_dim=8)        # suffix="_h30" etc.
    sigs = {cid: p["weekly"] for cid, p in payloads.items()}
    rows, windows = lc.cluster_signatures(sigs, n_clusters=5)
    lc.print_report(windows, lc.summarize(windows, len(sigs)))

Lê as assinaturas que a fase `latent` do eval_timevae.py grava (`etc/TimeVAE/<loc>/latents/<cid>{sufixo}_ld<d>.pkl`)
ou o `client_latents.pkl` despejado por uma simulação. Para cada janela (cada semana do
calendário, ou a assinatura fixa) varre as métricas de distância, escolhe a mais estável pelo
MESMO critério da simulação (`selection_strategy._pick_metric`: menor custo normalizado de
deslocamento dos centroides entre bootstraps), e registra os grupos e os representantes (medoides).

Por que existe: sem isto, a única forma de julgar a seleção é a loss global do FL, que mistura o
efeito da seleção com o do agregador, o do modelo e o do acaso da semente.

RESSALVA (medida em 2026-12-14): cada cliente treina o SEU TimeVAE, então as assinaturas vivem em
espaços latentes distintos — o prior N(0, I) é invariante a rotação e os eixos de cada modelo são
arbitrários. No teste com ld8, o mesmo cliente com outra semente ficou mais longe de si mesmo
(0,586) do que de outro cliente (0,334). Os grupos daqui refletem em parte a inicialização, não só
o cliente. Ver CLAUDE.md.

Veio do antigo `eval_selection.py` (removido); a lógica de varredura e escolha é a mesma.
"""
import glob
import json
import os
import pickle
import re
from logging import INFO, WARNING

import numpy as np
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.base.clustering import BaseClustering
from src.base.selection_strategy import DISTANCE_FUNCTIONS, LEGACY_DISTANCE_FUNCTIONS
from src.utils.functions import mkdir_if_not_exists
from src.utils.logger import log


# ----------------------------------------------------------------------
# Leitura
# ----------------------------------------------------------------------
def load_latents(loc, latent_dim, suffix=""):
    """{cid: payload} das assinaturas de uma execução, mais a config comum dos geradores.

    O nome é casado EXATAMENTE (`<cid>{suffix}_ld<d>.pkl`): um glob solto em `*_ld8.pkl` também
    pegaria `<cid>_opt_ld8.pkl` e misturaria o gerador base com o otimizado.

    Falha alto se os geradores foram treinados com configs diferentes (épocas, semente, loss...).
    Era o que o hash no nome garantia no `eval_selection.py`; aqui a comparação é feita pelo
    `config` gravado em cada `.pkl`, que é o próprio `-config.json` do checkpoint."""
    tail = re.escape(f"{suffix}_ld{latent_dim}.pkl")
    pattern = re.compile(rf"^([^_]+){tail}$")
    payloads = {}
    for path in sorted(glob.glob(f"etc/TimeVAE/{loc}/latents/*.pkl")):
        m = pattern.match(os.path.basename(path))
        if m:
            with open(path, "rb") as f:
                payloads[m.group(1)] = pickle.load(f)
    if not payloads:
        raise SystemExit(f"Nenhuma assinatura em etc/TimeVAE/{loc}/latents/ casou com "
                         f"<cid>{suffix}_ld{latent_dim}.pkl. Rode antes o eval_timevae.py com "
                         f"--mode TSTR|both|latent para cada cliente.")

    reference_cid = next(iter(payloads))
    reference = payloads[reference_cid]["config"]
    for cid, payload in payloads.items():
        cfg = payload["config"]
        if cfg != reference:
            diff = sorted(k for k in set(cfg) | set(reference) if cfg.get(k) != reference.get(k))
            raise SystemExit(
                f"Os geradores de {reference_cid} e {cid} foram treinados com configs diferentes "
                f"(diferem em {diff}). Assinaturas de configurações diferentes não são comparáveis; "
                f"retreine os clientes com as mesmas flags antes de clusterizar.")
    return payloads, reference


def load_simulation_latents(path):
    """{cid: assinatura} de um `client_latents.pkl` de simulação (ver fl_manager._dump_client_latents)."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return {str(cid): sig for cid, sig in payload["latents"].items()}


# ----------------------------------------------------------------------
# Clustering
# ----------------------------------------------------------------------
def week_keys(signatures):
    """Semanas presentes em TODOS os clientes, em ordem.

    Só a interseção é comparável: uma semana que existe para parte dos clientes clusterizaria um
    subconjunto diferente, e a rotatividade do comitê entre semanas deixaria de significar algo."""
    per_client = [set(v) for v in signatures.values() if isinstance(v, dict)]
    if not per_client:
        return [None]                      # assinatura fixa: uma única janela, sem chave
    common = set.intersection(*per_client)
    dropped = set.union(*per_client) - common
    if dropped:
        log(WARNING, f"{len(dropped)} semana(s) descartada(s) por não existirem em todos os "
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
    # Os três índices internos exigem ao menos 2 grupos não vazios e menos grupos que amostras.
    if 1 < len(set(labels)) < len(X):
        row["silhouette"] = float(silhouette_score(X, labels, metric=dist_fn))
        row["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        row["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    return row, labels, reps


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def cluster_signatures(signatures, n_clusters, n_bootstrap=50, legacy=False):
    """Varre métricas por janela e escolhe a vencedora pelo critério da simulação.

    Devolve `(rows, windows)`: `rows` tem uma linha por (janela, métrica) para o CSV de qualidade;
    `windows` tem, por janela, a métrica vencedora, os grupos (`labels {cid: grupo}`), os
    representantes e o Jaccard com a janela anterior — o comitê que a seleção usaria."""
    distances = LEGACY_DISTANCE_FUNCTIONS if legacy else DISTANCE_FUNCTIONS
    keys = week_keys(signatures)
    rows, windows = [], []
    for key in keys:
        X, cids = matrix(signatures, key)
        if len(cids) <= n_clusters:
            log(WARNING, f"{key or 'fixed'}: {len(cids)} clientes <= {n_clusters} grupos; pulando.")
            continue
        per_metric = {}
        for name, fn in distances.items():
            try:
                row, labels, reps = score_metric(X, n_clusters, fn, n_bootstrap, legacy)
            except Exception as exc:
                log(WARNING, f"{key or 'fixed'}/{name}: descartada ({type(exc).__name__}: {exc})")
                continue
            reps_cids = [cids[i] for i in reps]
            sizes = np.bincount(labels, minlength=n_clusters).tolist()
            per_metric[name] = (row, labels, reps_cids)
            rows.append({"week": key or "all", "metric": name, "n_clients": len(cids),
                         "n_clusters": n_clusters, "cluster_sizes": "|".join(map(str, sizes)),
                         "representatives": "|".join(map(str, reps_cids)),
                         "legacy_stability": legacy, **row})
        if not per_metric:
            continue
        # Mesmo critério da simulação (selection_strategy._pick_metric).
        cost = "mean_cost" if legacy else "normalized_cost"
        best = (max if legacy else min)(per_metric, key=lambda m: per_metric[m][0][cost])
        row, labels, reps_cids = per_metric[best]
        windows.append({"week": key or "all", "metric": best,
                        "normalized_cost": row["normalized_cost"], "silhouette": row["silhouette"],
                        "labels": {c: int(l) for c, l in zip(cids, labels)},
                        "representatives": reps_cids})

    for i, w in enumerate(windows):
        w["jaccard_prev"] = None if i == 0 else jaccard(windows[i - 1]["representatives"],
                                                        w["representatives"])
    for row in rows:
        win = next((w for w in windows if w["week"] == row["week"]), None)
        row["winning_metric"] = win["metric"] if win else None
        row["is_winner"] = row["metric"] == row["winning_metric"]
        row["jaccard_prev"] = np.nan if win is None or win["jaccard_prev"] is None else win["jaccard_prev"]
    return rows, windows


def summarize(windows, n_clients):
    """Rotatividade do comitê, cobertura e métricas vencedoras."""
    js = [w["jaccard_prev"] for w in windows if w["jaccard_prev"] is not None]
    chosen = {r for w in windows for r in w["representatives"]}
    counts = pd.Series([w["metric"] for w in windows]).value_counts().to_dict() if windows else {}
    return {"n_windows": len(windows),
            "jaccard_mean": float(np.mean(js)) if js else None,
            "jaccard_min": float(np.min(js)) if js else None,
            "jaccard_max": float(np.max(js)) if js else None,
            "coverage": len(chosen), "n_clients": n_clients,
            "winning_metrics": {k: int(v) for k, v in counts.items()}}


def print_report(windows, summary):
    print(f"\n{'janela':>10} {'métrica vencedora':>20} {'custo_norm':>11} {'silhueta':>9} "
          f"{'Jaccard c/ anterior':>20}  comitê")
    for w in windows:
        j = "-" if w["jaccard_prev"] is None else f"{w['jaccard_prev']:.2f}"
        print(f"{w['week']:>10} {w['metric']:>20} {w['normalized_cost']:11.4f} "
              f"{w['silhouette']:9.3f} {j:>20}  {','.join(sorted(w['representatives']))}")
    if summary["jaccard_mean"] is not None:
        print(f"\nRotatividade do comitê: Jaccard médio entre semanas consecutivas "
              f"{summary['jaccard_mean']:.3f} (min {summary['jaccard_min']:.2f}, "
              f"max {summary['jaccard_max']:.2f})")
    print(f"Cobertura: {summary['coverage']}/{summary['n_clients']} clientes entram em algum comitê")
    print("Métrica vencedora: " + ", ".join(f"{m} em {c}/{summary['n_windows']} janela(s)"
                                           for m, c in summary["winning_metrics"].items()))


def save_outputs(loc, mode, tag, rows, windows, summary, meta):
    """CSV de qualidade (uma linha por janela × métrica) e JSON dos comitês (insumo da seleção)."""
    out_dir = f"etc/TimeVAE/{loc}/results/clusters"
    mkdir_if_not_exists(out_dir)
    csv_path = f"{out_dir}/selection_quality_{mode}{tag}.csv"
    pd.DataFrame([{"loc": loc, "mode": mode, **r} for r in rows]).to_csv(csv_path, index=False)
    json_path = f"{out_dir}/committees_{mode}{tag}.json"
    with open(json_path, "w") as f:
        json.dump({**meta, "mode": mode, "summary": summary, "windows": windows}, f, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return csv_path, json_path


# ----------------------------------------------------------------------
# Clustering fixo à moda do repositório de referência (ver cluster_latents.py)
# ----------------------------------------------------------------------
# Campos do .pkl da fase `latent` que cada assinatura exige (os `test_*` só existem em .pkl
# gravados depois de 19/12/2026; os antigos precisam de `eval_timevae.py --mode latent`).
SIGNATURE_FIELDS = {
    "test_curve": ("test_z_mean",),
    "test_full": ("test_z_mean",),
    "weekly_concat": ("weekly",),
    "fixed": ("fixed",),
}


def build_signatures(payloads, kind):
    """{cid: vetor} da assinatura `kind`, mais {cid: motivo} dos clientes descartados.

    - `test_curve` (a da referência): z_mean das janelas do DIA DE TESTE, codificadas pelo gerador
      de treino, com média sobre as dimensões latentes — um escalar por janela, ~95 valores. A
      referência fazia `z.mean(dim=1)` sobre o z AMOSTRADO; aqui é o z_mean (determinístico).
    - `test_full`: as mesmas janelas sem a média sobre as dimensões (95 × d valores).
    - `weekly_concat`: médias semanais (dados de treino) concatenadas, nas semanas comuns a todos.
    - `fixed`: média global de z_mean (≈0 por causa do KL — ver CLAUDE.md).

    Cliente com NaN/inf é descartado (o `failed_cids` da referência). Comprimentos diferentes
    entre clientes (dias de teste de tamanhos distintos) abortam: não há distância entre eles."""
    if kind not in SIGNATURE_FIELDS:
        raise ValueError(f"Assinatura '{kind}' desconhecida. Opções: {sorted(SIGNATURE_FIELDS)}")
    failed = {}
    usable = {}
    for cid, p in payloads.items():
        missing = [f for f in SIGNATURE_FIELDS[kind] if f not in p]
        if missing:
            failed[cid] = (f"campos {missing} ausentes no .pkl (gravado antes da E1) — rode "
                           f"eval_timevae.py --mode latent para este cliente")
        else:
            usable[cid] = p

    sigs = {}
    if kind == "weekly_concat" and usable:
        keys = week_keys({c: p["weekly"] for c, p in usable.items()})
        for cid, p in usable.items():
            sigs[cid] = np.concatenate([np.asarray(p["weekly"][k]) for k in keys])
    else:
        for cid, p in usable.items():
            if kind == "test_curve":
                sigs[cid] = np.asarray(p["test_z_mean"]).mean(axis=1)
            elif kind == "test_full":
                sigs[cid] = np.asarray(p["test_z_mean"]).ravel()
            else:
                sigs[cid] = np.asarray(p["fixed"])

    for cid in list(sigs):
        if not np.all(np.isfinite(sigs[cid])):
            failed[cid] = "assinatura com NaN/inf"
            del sigs[cid]
    lengths = {len(v) for v in sigs.values()}
    if len(lengths) > 1:
        by_len = {}
        for cid, v in sigs.items():
            by_len.setdefault(len(v), []).append(cid)
        raise ValueError(f"Assinaturas '{kind}' com comprimentos diferentes entre clientes "
                         f"({by_len}); não são comparáveis.")
    return {c: sigs[c].astype(np.float64) for c in sorted(sigs)}, failed


SIGNATURE_NORMS = ("none", "zcli", "zfeat")

# Mesma definição das métricas de `eval_timevae.run_latent` (coluna `active_units`).
ACTIVE_VAR_THRESHOLD = 0.01


def active_units(z_mean, threshold=ACTIVE_VAR_THRESHOLD):
    """Dimensões latentes ativas: var(z_mean) sobre as janelas de TREINO acima de `threshold`."""
    return int((np.asarray(z_mean).var(axis=0) > threshold).sum())


def collapsed_clients(payloads, cids, min_active_units=1, threshold=ACTIVE_VAR_THRESHOLD):
    """{cid: motivo} dos clientes com menos de `min_active_units` dimensões ativas.

    Um gerador em colapso posterior tem z_mean ≈ constante: a assinatura dele fica perto de zero
    e o cliente cai no grupo dos demais colapsados por artefato, não por semelhança de consumo.
    Conta pelas janelas de treino gravadas no .pkl (`z_mean`), a mesma conta das métricas
    `results/latent/*_LATENT_metrics`."""
    out = {}
    for cid in cids:
        z = payloads[cid].get("z_mean")
        if z is None:
            raise ValueError(f"{cid}: .pkl sem 'z_mean' — não dá para contar as dimensões ativas")
        n = active_units(z, threshold)
        if n < min_active_units:
            out[cid] = (f"colapso posterior: {n}/{np.asarray(z).shape[1]} dimensões ativas "
                        f"(var(z_mean) > {threshold}) < --min_active_units {min_active_units}")
    return out


def normalize_signatures(signatures, how):
    """Padroniza as assinaturas antes do clustering; devolve ({cid: vetor}, {cid: motivo}).

    - `none`: sem mudança.
    - `zcli`: cada assinatura pelo PRÓPRIO vetor (subtrai a média, divide pelo desvio). Sobra só
      a forma: o nível e a escala, que dependem dos eixos arbitrários de cada VAE, saem. Um vetor
      constante fica indefinido e o cliente é descartado. Num cliente colapsado, o z_mean quase
      constante vira ruído em escala cheia; por isso use com --exclude_collapsed.
    - `zfeat`: cada coordenada sobre os clientes (média e desvio da população presente); uma
      coordenada constante fica em 0."""
    if how not in SIGNATURE_NORMS:
        raise ValueError(f"Normalização '{how}' desconhecida. Opções: {SIGNATURE_NORMS}")
    if how == "none" or not signatures:
        return dict(signatures), {}
    failed = {}
    if how == "zcli":
        out = {}
        for cid, v in signatures.items():
            sd = v.std()
            if not sd > 0:
                failed[cid] = "assinatura constante: normalização zcli indefinida"
                continue
            out[cid] = (v - v.mean()) / sd
        return out, failed
    cids = sorted(signatures)
    X = np.array([signatures[c] for c in cids])
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return {c: Z[i] for i, c in enumerate(cids)}, failed


def evaluate_latent_dim(signatures, distances, n_clusters, min_cluster_size=3, n_bootstrap=100,
                        linkage="average", legacy=False, seed=0, method="agglomerative"):
    """Uma linha por distância, no formato de `latent_dimensions_evaluation_<dist>.csv` da
    referência (estabilidade μ/σ, grupos, representantes, silhueta, CH, DB), mais o custo
    normalizado (critério do branch) e a ordem dos clientes (`cids`), sem a qual os rótulos de
    `clusters` não dizem a quem pertencem.

    Falhas por distância (ex.: `_enforce_min_cluster_size` sem doador numa reamostragem) viram
    uma linha com `error`, em vez de derrubar a varredura."""
    X, cids = matrix(signatures, None)
    rows = []
    for name, fn in distances.items():
        row = {"distance_fn": name, "n_clients": len(cids), "cids": list(cids), "error": None}
        try:
            model = BaseClustering(n_clusters=n_clusters, distance_fn=fn, linkage=linkage,
                                   min_cluster_size=min_cluster_size, method=method,
                                   random_state=seed)
            stab = model.centroid_stability(X, n_bootstrap=n_bootstrap, random_state=seed,
                                            legacy=legacy)
            final = BaseClustering(n_clusters=n_clusters, distance_fn=fn, linkage=linkage,
                                   min_cluster_size=min_cluster_size, method=method,
                                   random_state=seed)
            labels = final.fit_predict(X)
            reps = final.get_representatives()
            row.update({"mean_stability": stab["mean_stability"],
                        "std_stability": stab["std_stability"],
                        "normalized_cost": stab["normalized_cost"], "scale": stab["scale"],
                        "clusters": [int(l) for l in labels],
                        "representatives": [cids[i] for i in reps],
                        "cluster_sizes": np.bincount(labels, minlength=n_clusters).tolist(),
                        "silhouette_score": np.nan, "calinski_harabasz_score": np.nan,
                        "davies_bouldin_score": np.nan})
            if 1 < len(set(labels)) < len(X):
                row["silhouette_score"] = float(silhouette_score(X, labels, metric=fn))
                row["calinski_harabasz_score"] = float(calinski_harabasz_score(X, labels))
                row["davies_bouldin_score"] = float(davies_bouldin_score(X, labels))
        except Exception as exc:
            log(WARNING, f"{name}: descartada ({type(exc).__name__}: {exc})")
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def pick_committee_row(rows, distance, legacy=False):
    """A linha do comitê: a da distância pedida, ou, com `distance="auto"`, a escolhida pelo
    critério da simulação (`selection_strategy._pick_metric`): menor custo normalizado; no modo
    legado, o MAIOR `mean_stability` (o defeito antigo, mantido como braço de ablação)."""
    ok = [r for r in rows if r.get("error") is None]
    if distance == "auto":
        if legacy:
            return max(ok, key=lambda r: r["mean_stability"]) if ok else None
        ok = [r for r in ok if np.isfinite(r["normalized_cost"]) and r["normalized_cost"] >= 0]
        return min(ok, key=lambda r: r["normalized_cost"]) if ok else None
    return next((r for r in ok if r["distance_fn"] == distance), None)


EXCLUDED_CLUSTER = -1


def committee_payload(row, meta, excluded=None):
    """Conteúdo de `representative_in_{k}_clusters`: o dict {cid: {cluster,
    cluster_representative}} que o `TimeVAEClientManager` da referência lia, sob `clients`, mais
    `meta` (assinatura, ld, distância, config do gerador) para o FL saber de onde veio.

    `excluded` ({cid: motivo}, ex.: --exclude_collapsed) entra em `clients` com
    `cluster = EXCLUDED_CLUSTER` (-1) e nunca como representante: o FL exige que todo cliente
    registrado esteja no arquivo (`CommitteeSelection._check_registered`), e o cliente excluído
    do clustering continua avaliando e fazendo o teste final na simulação."""
    reps = set(row["representatives"])
    clients = {cid: {"cluster": int(lab), "cluster_representative": cid in reps}
               for cid, lab in zip(row["cids"], row["clusters"])}
    for cid in sorted(excluded or {}):
        clients[cid] = {"cluster": EXCLUDED_CLUSTER, "cluster_representative": False}
    if excluded:
        meta = {**meta, "excluded": dict(sorted(excluded.items()))}
    return {"meta": {**meta, "distance_fn": row["distance_fn"],
                     "representatives": list(row["representatives"]),
                     "silhouette_score": row["silhouette_score"],
                     "mean_stability": row["mean_stability"],
                     "normalized_cost": row["normalized_cost"]},
            "clients": clients}
