"""Figuras do clustering fixo por espaço latente (ver cluster_latents.py).

Reproduzem as figuras dos notebooks do repositório de referência (FederatedLearning-Consumption-
Forecasting: `timevae_latents_clustering_evaluation.ipynb`, `timevae_clustering_evaluation.ipynb`
e `clustering_real_data_evaluation.ipynb`); o nome de cada arquivo segue o da referência, com o
`tag` da execução no fim para execuções diferentes não se sobrescreverem:

  - radar_plot                      <loc>_distance_metrics_radar_plot
  - stability_tradeoff              <loc>-trade-off_centroid_stability-cluster_quality
  - cluster_distribution            cluster_distribution_<dist>
  - real_vs_generated_projection    pca_real_generated_latent_<d> / tsne_real_generated_latent_<d>
  - preds_real_generated            preds_real_generated_comparison
  - pdf_real_generated              pdf_real_generated_comparison
  - pdf_by_latent_cluster           (célula sem nome na referência: KDE do real por cluster latente)
  - pdf_by_real_cluster             pdf_by_cluster_reals (KMeans sobre as curvas REAIS de teste)

Os valores de y ficam na escala do modelo ([-1, 1]), como na referência (KDE sobre linspace(-1, 1)).
"""
import json
import math
import os
from logging import INFO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from src.utils.functions import mkdir_if_not_exists
from src.utils.logger import log

LINE_STYLES = ['-o', '-v', '-^', '-s', '-*', '-D', '-P', '-X']
LINE_COLORS = ['#c0392b', '#8e44ad', '#3498db', '#1abc9c', '#9a7d0a', '#d35400', '#2c3e50', '#7f8c8d']
DIST_SPACE = np.linspace(-1, 1, 100)


def save_figure(fig, out_dir, name, formats):
    mkdir_if_not_exists(out_dir)
    paths = []
    for fmt in formats:
        path = f"{out_dir}/{name}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        paths.append(path)
    plt.close(fig)
    log(INFO, f"[figura] {out_dir}/{name}.{{{','.join(formats)}}}")
    return paths


def _kde(values):
    """KDE em [-1, 1]. Sem série (campo ausente em .pkl antigo) ou série constante (variância 0)
    não há KDE — devolve None e a curva fica de fora."""
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64).ravel()
    if len(values) < 2 or values.std() == 0:
        return None
    return gaussian_kde(values)(DIST_SPACE)


def _grid(n, ncols=5):
    nrows = math.ceil(n / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2 * nrows), squeeze=False)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    return fig, axs


def _first_y_true(payloads_by_dim, dims, cid):
    """O consumo real do dia de teste é o mesmo em todo ld: o primeiro .pkl que o tiver."""
    return next((payloads_by_dim[d][cid]["y_true"] for d in dims
                 if payloads_by_dim[d].get(cid, {}).get("y_true") is not None), None)


def _ok(df):
    return df[df["error"].isna()] if "error" in df else df


# ----------------------------------------------------------------------
# Avaliação das distâncias × latent_dim
# ----------------------------------------------------------------------
def radar_plot(df, out_dir, name, formats):
    """Silhueta de cada distância (eixos) para cada latent_dim (linhas)."""
    df = _ok(df)
    categories = list(dict.fromkeys(df["distance_fn"]))
    if len(categories) < 3:
        log(INFO, "[figura] radar pulado: precisa de 3+ distâncias")
        return []
    angles = np.linspace(0, 2 * np.pi, len(categories) + 1)
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(polar=True)
    for i, ld in enumerate(sorted(df["latent_dim"].unique())):
        part = df[df["latent_dim"] == ld].set_index("distance_fn")
        values = [part["silhouette_score"].get(c, np.nan) for c in categories]
        ax.plot(angles, values + values[:1], LINE_STYLES[i % 8], c=LINE_COLORS[i % 8],
                label=f"Latent dim.: {ld}")
    ax.set_thetagrids(np.degrees(angles[:-1]), labels=categories)
    ax.set_title("Silhouette score", pad=20)
    fig.legend(loc="lower center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, -0.05))
    return save_figure(fig, out_dir, name, formats)


def stability_tradeoff(df, distance, out_dir, name, formats):
    """Estabilidade dos centroides (μ ± σ do custo, eixo esquerdo) e silhueta (eixo direito)
    contra o latent_dim, para uma distância."""
    part = _ok(df)
    part = part[part["distance_fn"] == distance].sort_values("latent_dim")
    if part.empty:
        log(INFO, f"[figura] trade-off pulado: sem linhas para '{distance}'")
        return []
    lds = part["latent_dim"].to_numpy()
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(lds, part["mean_stability"], yerr=part["std_stability"], fmt='-o', capsize=4,
                 label=r"Centroid Stability ($\mu \pm \sigma$)", color="tab:blue", linewidth=2,
                 markersize=7)
    ax1.set_xlabel("Latent Dimension", fontsize=12)
    ax1.set_ylabel("Centroid Stability (cost, lower = more stable)", color="tab:blue", fontsize=12)
    ax1.tick_params(axis='y', labelcolor="tab:blue")
    ax1.set_xticks(lds)
    ax2 = ax1.twinx()
    ax2.plot(lds, part["silhouette_score"], '-s', label="Silhouette Score", color="tab:orange",
             linewidth=2, markersize=7)
    ax2.set_ylabel("Silhouette Score", color="tab:orange", fontsize=12)
    ax2.tick_params(axis='y', labelcolor="tab:orange")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(0.88, 0.88), frameon=True)
    ax1.set_title(f"{distance}")
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


def cluster_distribution(df, signatures_by_dim, distance, out_dir, name, formats):
    """PCA (2 comp.) das assinaturas, um painel por latent_dim, colorido pelo cluster, com os
    representantes marcados (x) e anotados."""
    part = _ok(df)
    part = part[part["distance_fn"] == distance].sort_values("latent_dim")
    part = part[part["latent_dim"].isin(list(signatures_by_dim))]
    if part.empty:
        return []
    fig, axs = plt.subplots(1, len(part), figsize=(5 * len(part), 5), squeeze=False)
    handles = []
    for ax, (_, row) in zip(axs[0], part.iterrows()):
        cids = json.loads(row["cids"])
        clusters = np.array(json.loads(row["clusters"]))
        reps = json.loads(row["representatives"])
        X = np.array([signatures_by_dim[row["latent_dim"]][c] for c in cids])
        P = PCA(n_components=2).fit_transform(X)
        sc = ax.scatter(P[:, 0], P[:, 1], c=clusters, s=100, cmap='tab10', vmin=0, vmax=9,
                        edgecolors='k', linewidth=.5)
        for cid in reps:
            i = cids.index(cid)
            ax.scatter(P[i, 0], P[i, 1], marker="x", s=50, color="k")
            ax.annotate(cid, (P[i, 0], P[i, 1]), fontsize=12)
        ax.set_title(f"Latent dim. {row['latent_dim']}")
        ax.grid()
        handles = [plt.Line2D([], [], marker='o', linestyle='', color=sc.cmap(sc.norm(k)),
                              label=f'Cluster {k}') for k in np.unique(clusters)]
    handles.append(plt.Line2D([], [], marker='x', linestyle='', color='k', label='Representative'))
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), bbox_to_anchor=(0.5, 1.08),
               fontsize=12)
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


# ----------------------------------------------------------------------
# Real × gerado (reconstrução pelo gerador de treino)
# ----------------------------------------------------------------------
def _reduce_windows(x, channel_idx):
    """(N, T, F) -> (N, T): um canal, ou a média dos canais (channel_idx=None, a da referência)."""
    return x.mean(axis=2) if channel_idx is None else x[:, :, channel_idx]


def real_vs_generated_projection(payloads, representatives, latent_dim, method, channel,
                                 out_dir, name, formats, seed=0):
    """PCA ou t-SNE das janelas de treino reais × reconstruídas, um painel por representante.

    `channel="consumption"` (padrão aqui) usa só o canal de consumo. `channel="mean"` é a da
    referência (média dos 44 canais): no gerador condicional os 38 exógenos voltam IGUAIS ao real
    na reconstrução, então a média esconde quase todo o erro."""
    reps = [c for c in representatives if payloads.get(c, {}).get("x_true") is not None]
    if not reps:
        return []
    fig, axs = plt.subplots(1, len(reps), figsize=(3 * len(reps), 3), squeeze=False)
    for ax, cid in zip(axs[0], reps):
        p = payloads[cid]
        idx = None if channel == "mean" else p["cons_idx"]
        real, gen = _reduce_windows(p["x_true"], idx), _reduce_windows(p["x_generated"], idx)
        combined = np.vstack([real, gen])
        if method == "tsne":
            perplexity = min(50, (len(combined) - 1) / 3)
            proj = TSNE(n_components=2, perplexity=perplexity, random_state=seed).fit_transform(combined)
        else:
            proj = PCA(n_components=2, random_state=seed).fit_transform(combined)
        n = len(real)
        ax.scatter(proj[:n, 0], proj[:n, 1], color='black', alpha=.5, s=40, label='Real')
        ax.scatter(proj[n:, 0], proj[n:, 1], color='tab:blue', alpha=.25, s=40, label='Synthetic')
        ax.set_title(cid)
        ax.set_xlabel('Comp. 1')
        ax.set_ylabel('Comp. 2')
        ax.label_outer()
    fig.legend(['Real', 'Synthetic'], loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.12))
    fig.suptitle(f"{method.upper()} — latent dim. {latent_dim} ({channel})", y=1.18)
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


def preds_real_generated(payloads_by_dim, out_dir, name, formats):
    """Uma célula por cliente: consumo real do dia de teste (preto) e o reconstruído por cada
    latent_dim (tracejado)."""
    cids = sorted({c for p in payloads_by_dim.values() for c in p})
    if not cids:
        return []
    fig, axs = _grid(len(cids))
    dims = sorted(payloads_by_dim)
    for ax, cid in zip(axs.flat, cids):
        truth = _first_y_true(payloads_by_dim, dims, cid)
        if truth is not None:
            ax.plot(truth, lw=2, c='black')
        for i, d in enumerate(dims):
            y_gen = payloads_by_dim[d].get(cid, {}).get("y_generated")
            if y_gen is not None:
                ax.plot(y_gen, lw=1, ls='--', c=f"C{i}")
        ax.set_title(cid, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid()
    fig.legend(["Real"] + [f"Generated-{d}" for d in dims], loc='upper center',
               ncol=len(dims) + 1, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


def pdf_real_generated(payloads_by_dim, out_dir, name, formats):
    """Uma célula por cliente: KDE do consumo real do dia de teste e do reconstruído por ld."""
    cids = sorted({c for p in payloads_by_dim.values() for c in p})
    if not cids:
        return []
    fig, axs = _grid(len(cids))
    dims = sorted(payloads_by_dim)
    for ax, cid in zip(axs.flat, cids):
        k = _kde(_first_y_true(payloads_by_dim, dims, cid))
        if k is not None:
            ax.plot(DIST_SPACE, k, c='black')
        for i, d in enumerate(dims):
            k = _kde(payloads_by_dim[d].get(cid, {}).get("y_generated"))
            if k is not None:
                ax.plot(DIST_SPACE, k, ls='--', c=f"C{i}")
        ax.set_title(cid, fontsize=10)
        ax.set_xlabel(r'$\mathcal{X}$')
        ax.set_ylabel(r'$pdf$')
        ax.label_outer()
    fig.legend(["Original"] + [f"Generated-{d}" for d in dims], loc='upper center',
               ncol=len(dims) + 1, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


# ----------------------------------------------------------------------
# Distribuição do consumo real por cluster
# ----------------------------------------------------------------------
def pdf_by_latent_cluster(df, payloads_by_dim, distance, n_clusters, out_dir, name, formats):
    """Linhas = latent_dim, colunas = cluster: KDE do consumo real do dia de teste de cada
    cliente do cluster; o representante tracejado."""
    part = _ok(df)
    part = part[(part["distance_fn"] == distance) & part["latent_dim"].isin(list(payloads_by_dim))]
    part = part.sort_values("latent_dim")
    if part.empty:
        return []
    fig, axs = plt.subplots(len(part), n_clusters, figsize=(4 * n_clusters, 3 * len(part)),
                            squeeze=False)
    for r, (_, row) in enumerate(part.iterrows()):
        cids = json.loads(row["cids"])
        clusters = json.loads(row["clusters"])
        reps = set(json.loads(row["representatives"]))
        payloads = payloads_by_dim[row["latent_dim"]]
        for k in range(n_clusters):
            ax = axs[r, k]
            ax.set_title(f"Latent dim: {row['latent_dim']} -- Cluster: {k}", fontsize=10)
            for cid, lab in zip(cids, clusters):
                if lab != k:
                    continue
                dens = _kde(payloads[cid]["y_true"])
                if dens is not None:
                    is_rep = cid in reps
                    ax.plot(DIST_SPACE, dens, ls='--' if is_rep else '-', lw=2 if is_rep else 1,
                            label=f"{cid} - representative" if is_rep else cid)
            ax.legend(fontsize=7)
            ax.set_xlabel(r'$\mathcal{X}$')
            ax.set_ylabel(r'$pdf$')
            ax.label_outer()
    fig.suptitle(f"{distance}")
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats)


def pdf_by_real_cluster(y_true_by_cid, n_clusters, k_range, out_dir, name, formats, seed=0):
    """Clustering de referência sobre os DADOS REAIS (sem TimeVAE): KMeans nas curvas de consumo
    do dia de teste, para k em `k_range` (silhueta de cada k), e o KDE de cada cliente por cluster
    para k = n_clusters. Devolve (paths, DataFrame das silhuetas)."""
    cids = sorted(y_true_by_cid)
    lengths = {len(y_true_by_cid[c]) for c in cids}
    if len(lengths) != 1:
        log(INFO, f"[figura] pdf_by_real_cluster pulado: curvas de comprimentos diferentes {lengths}")
        return [], pd.DataFrame()
    X = np.array([np.asarray(y_true_by_cid[c], dtype=np.float64) for c in cids])
    rows, labels_k = [], None
    for k in k_range:
        if not 1 < k < len(X):
            continue
        labels = KMeans(n_clusters=k, random_state=seed, max_iter=5000, n_init=10).fit_predict(X)
        rows.append({"n_clusters": k, "silhouette_score": float(silhouette_score(X, labels)),
                     "clusters": json.dumps([int(l) for l in labels]), "cids": json.dumps(cids)})
        if k == n_clusters:
            labels_k = labels
    if labels_k is None:
        labels_k = KMeans(n_clusters=n_clusters, random_state=seed, max_iter=5000,
                          n_init=10).fit_predict(X)
    fig, axs = plt.subplots(1, n_clusters, figsize=(4 * n_clusters, 3), squeeze=False)
    for cid, lab, ts in zip(cids, labels_k, X):
        dens = _kde(ts)
        axs[0, lab].set_title(f'Cluster: {lab}')
        if dens is not None:
            axs[0, lab].plot(DIST_SPACE, dens, alpha=.7, label=cid)
    for ax in axs[0]:
        ax.legend(fontsize=7)
    fig.suptitle("PDF grouping using real data clustering")
    fig.tight_layout()
    return save_figure(fig, out_dir, name, formats), pd.DataFrame(rows)
