"""Clustering FIXO dos clientes pelo espaço latente do TimeVAE, com os produtos do repositório de
referência (FederatedLearning-Consumption-Forecasting).

Lê os .pkl que a fase `latent` do eval_timevae.py grava (`etc/TimeVAE/<loc>/latents/<cid>{sufixo}_ld<d>.pkl`;
os campos do dia de teste exigem .pkl gravados depois de 19/12/2026 — os antigos se regravam com
`eval_timevae.py --mode latent`, do cache, sem retreinar). Para cada latent_dim × distância:
clustering aglomerativo sobre a matriz de distâncias, estabilidade dos centroides por bootstrap,
silhueta, Calinski-Harabasz, Davies-Bouldin e os representantes (medoides).

Produtos, em `etc/TimeVAE/<loc>/results/clusters/` (equivalente na referência entre parênteses):
  - client_latents_by_dim_<loc>{tag}.pkl            (client_latents_by_dim_<loc>.json)
  - failed_cids_<loc>{tag}.json                      (failed_cids_<loc>.npy)
  - latent_dimensions_evaluation_<dist>{tag}_k<k>.csv (latent_dimensions_evaluation_<dist>.csv)
  - latent_dimensions_evaluation_all_metrics{tag}_k<k>.csv (o mesmo, montado no notebook)
  - representative_in_<k>_clusters_ld<d>_<dist>{tag}.json (representative_in_<k>_clusters, lido pelo FL)
onde {tag} = {sufixo}_<assinatura>[_legacy]. Ld ou cliente faltando é listado e pulado.

Exemplo:
    python cluster_latents.py --loc austin --latent_dims 2 8 16 32 64 96
"""
import json
import os
import pickle
from argparse import ArgumentParser
from logging import INFO, WARNING

import numpy as np
import pandas as pd

from src.base import latent_clustering as lc
from src.base.selection_strategy import DISTANCE_FUNCTIONS, LEGACY_DISTANCE_FUNCTIONS
from src.utils.functions import get_available_clients_location, mkdir_if_not_exists
from src.utils.logger import log

# Colunas na ordem do CSV da referência; as demais vêm depois.
REFERENCE_COLUMNS = ["latent_dim", "distance_fn", "mean_stability", "std_stability", "clusters",
                     "representatives", "silhouette_score", "calinski_harabasz_score",
                     "davies_bouldin_score"]


def build_parser():
    p = ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--loc", type=str, default="austin",
                   choices=["austin", "california", "newyork", "puertorico"])
    p.add_argument("--latent_dims", type=int, nargs="+", default=[2, 8, 16, 32, 64, 96],
                   help="Dimensões latentes varridas (as da referência por padrão).")
    p.add_argument("--signature", type=str, default="test_curve", choices=sorted(lc.SIGNATURE_FIELDS),
                   help="test_curve = a da referência (z_mean do dia de teste, média sobre as "
                        "dimensões); test_full = sem a média; weekly_concat = médias semanais do "
                        "treino concatenadas; fixed = média global (≈0).")
    p.add_argument("--suffix", type=str, default="",
                   help="Sufixo dos .pkl da execução (ex.: _opt, _h30), como em run_suffix.")
    p.add_argument("--distances", type=str, nargs="+", default=["all"],
                   help="Distâncias varridas; 'all' = as 8 (ou as legadas com --legacy_stability).")
    p.add_argument("--n_clusters", type=int, default=5, help="Grupos = tamanho do comitê (referência: 5).")
    p.add_argument("--min_cluster_size", type=int, default=3, help="Referência: 3.")
    p.add_argument("--n_bootstrap", type=int, default=100, help="Reamostragens da estabilidade (referência: 100).")
    p.add_argument("--linkage", type=str, default="average", choices=["average", "complete", "single"],
                   help="Linkage do aglomerativo (referência: average; 'ward' exige euclidiana e não se aplica).")
    p.add_argument("--legacy_stability", action="store_true",
                   help="Reproduz a referência: custo de estabilidade euclidiano (cdist) seja qual "
                        "for a distância, cosseno como similaridade e hassanat sem o ramo negativo.")
    p.add_argument("--committee_distance", type=str, default="euclidean-squared",
                   help="Distância do comitê gravado (referência: euclidiana-quadrada, escolhida no "
                        "notebook); 'auto' = menor custo normalizado por ld (critério da simulação).")
    p.add_argument("--seed", type=int, default=0, help="Semente do bootstrap, do KMeans e do t-SNE.")
    # Figuras (as dos notebooks da referência)
    p.add_argument("--no_plots", dest="plots", action="store_false", default=True,
                   help="Pula as figuras.")
    p.add_argument("--fig_formats", type=str, nargs="+", default=["png", "pdf", "eps"])
    p.add_argument("--plot_distance", type=str, default=None,
                   help="Distância das figuras por distância (trade-off, PCA dos clusters, PDF por "
                        "cluster). Default: --committee_distance, ou euclidean-squared se 'auto'.")
    p.add_argument("--x_channel", type=str, default="consumption", choices=["consumption", "mean"],
                   help="Redução das janelas no PCA/t-SNE real × gerado: só o consumo, ou a média "
                        "dos canais (a da referência; no gerador condicional esconde o erro, porque "
                        "os exógenos voltam iguais ao real).")
    p.add_argument("--real_k_range", type=int, nargs="+", default=[2, 3, 4, 5],
                   help="k do KMeans sobre as curvas REAIS (pdf_by_cluster_reals; referência: 2..5).")
    return p


def resolve_distances(names, legacy):
    available = LEGACY_DISTANCE_FUNCTIONS if legacy else DISTANCE_FUNCTIONS
    if names == ["all"]:
        return dict(available)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"Distância(s) {unknown} inválida(s). Opções: {sorted(available)}")
    return {n: available[n] for n in names}


def jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def make_figures(args, df, by_dim, fig_payloads, committees, tag, out_dir):
    """As figuras dos notebooks da referência (ver src/utils/cluster_graphs.py)."""
    import matplotlib
    matplotlib.use("Agg")
    from src.utils import cluster_graphs as cg

    img_dir = f"{out_dir}/imgs"
    fmt = args.fig_formats
    k = f"_k{args.n_clusters}"
    dist = args.plot_distance or (args.committee_distance if args.committee_distance != "auto"
                                  else "euclidean-squared")
    signatures = {ld: {c: v["latents"] for c, v in clients.items()} for ld, clients in by_dim.items()}

    cg.radar_plot(df, img_dir, f"{args.loc}_distance_metrics_radar_plot{tag}{k}", fmt)
    cg.stability_tradeoff(df, dist, img_dir,
                          f"{args.loc}-trade-off_centroid_stability-cluster_quality_{dist}{tag}{k}", fmt)
    cg.cluster_distribution(df, signatures, dist, img_dir,
                            f"{args.loc}_cluster_distribution_{dist}{tag}{k}", fmt)
    cg.pdf_by_latent_cluster(df, fig_payloads, dist, args.n_clusters, img_dir,
                             f"{args.loc}_pdf_by_latent_cluster_{dist}{tag}{k}", fmt)
    # Real × gerado nos representantes do comitê de cada ld (a referência usava os do seu comitê).
    for ld, row, _ in committees:
        for method in ("pca", "tsne"):
            cg.real_vs_generated_projection(
                fig_payloads[ld], row["representatives"], ld, method, args.x_channel, img_dir,
                f"{args.loc}_{method}_real_generated_latent_{ld}_{row['distance_fn']}"
                f"_{args.x_channel}{tag}{k}", fmt, seed=args.seed)
    # Estes dois não dependem do clustering, só do gerador; o sufixo vai sem assinatura/k.
    cg.preds_real_generated(fig_payloads, img_dir,
                            f"{args.loc}_preds_real_generated_comparison{args.suffix}", fmt)
    cg.pdf_real_generated(fig_payloads, img_dir,
                          f"{args.loc}_pdf_real_generated_comparison{args.suffix}", fmt)
    # Clustering de referência sobre os dados reais: o y_true do dia de teste é o mesmo em todo ld.
    y_true = {}
    for clients in fig_payloads.values():
        for cid, p in clients.items():
            if p.get("y_true") is not None:
                y_true.setdefault(cid, p["y_true"])
    if y_true:
        _, sil = cg.pdf_by_real_cluster(y_true, args.n_clusters, args.real_k_range, img_dir,
                                        f"{args.loc}_pdf_by_cluster_reals_k{args.n_clusters}", fmt,
                                        seed=args.seed)
        if not sil.empty:
            sil.to_csv(f"{out_dir}/real_data_clustering_silhouette_{args.loc}.csv", index=False)
            print("Clustering dos dados reais (KMeans): " +
                  ", ".join(f"k={r.n_clusters} silhueta {r.silhouette_score:.3f}"
                            for r in sil.itertuples()))


def main():
    args = build_parser().parse_args()
    log(INFO, f"cluster_latents: {vars(args)}")
    distances = resolve_distances(args.distances, args.legacy_stability)
    if args.committee_distance != "auto" and args.committee_distance not in distances:
        raise SystemExit(f"--committee_distance {args.committee_distance} não está entre as "
                         f"distâncias varridas {sorted(distances)}")

    tag = f"{args.suffix}_{args.signature}" + ("_legacy" if args.legacy_stability else "")
    out_dir = f"etc/TimeVAE/{args.loc}/results/clusters"
    mkdir_if_not_exists(out_dir)
    expected = {str(c) for c in get_available_clients_location(args.loc)}

    rows, by_dim, configs, failed, skipped_dims, fig_payloads = [], {}, {}, {}, {}, {}
    for ld in args.latent_dims:
        try:
            payloads, config = lc.load_latents(args.loc, ld, args.suffix)
        except SystemExit as exc:          # nenhum .pkl, ou configs divergentes entre clientes
            log(WARNING, f"ld{ld}: pulado — {exc}")
            skipped_dims[ld] = str(exc)
            continue
        sigs, fails = lc.build_signatures(payloads, args.signature)
        missing = sorted(expected - set(payloads))
        for cid in missing:
            fails[cid] = "sem .pkl (gerador ainda não treinado/extraído)"
        failed[ld] = fails
        by_reason = {}
        for cid, reason in fails.items():
            by_reason.setdefault(reason, []).append(cid)
        for reason, cids in by_reason.items():
            log(WARNING, f"ld{ld}: {len(cids)} cliente(s) fora — {reason}: {', '.join(sorted(cids))}")
        if len(sigs) < args.n_clusters * args.min_cluster_size:
            msg = (f"{len(sigs)} clientes utilizáveis < n_clusters × min_cluster_size = "
                   f"{args.n_clusters * args.min_cluster_size}")
            log(WARNING, f"ld{ld}: pulado — {msg}")
            skipped_dims[ld] = msg
            continue

        configs[ld] = config
        # Só o que as figuras usam (o z_mean por janela de treino pesa centenas de MB em ld96).
        fig_payloads[ld] = {cid: {k: payloads[cid].get(k) for k in
                                  ("y_true", "y_generated", "x_true", "x_generated", "cons_idx")}
                            for cid in sigs}
        by_dim[ld] = {cid: {"latents": sigs[cid],
                            "y_true": payloads[cid].get("y_true"),
                            "y_generated": payloads[cid].get("y_generated"),
                            "test_z_mean": payloads[cid].get("test_z_mean")}
                      for cid in sigs}
        log(INFO, f"ld{ld}: {len(sigs)} clientes, assinatura '{args.signature}' de "
                  f"{len(next(iter(sigs.values())))} valores; varrendo {len(distances)} distância(s)")
        for row in lc.evaluate_latent_dim(sigs, distances, args.n_clusters, args.min_cluster_size,
                                          args.n_bootstrap, args.linkage, args.legacy_stability,
                                          args.seed):
            rows.append({"latent_dim": ld, "signature": args.signature, "loc": args.loc,
                         "n_clusters": args.n_clusters, "min_cluster_size": args.min_cluster_size,
                         "n_bootstrap": args.n_bootstrap, "linkage": args.linkage,
                         "legacy_stability": args.legacy_stability, "seed": args.seed,
                         "gen_epochs": config.get("epochs"), "gen_seed": config.get("seed"),
                         **row})

    # --- latentes agregados e clientes descartados -----------------------------------------
    lat_path = f"{out_dir}/client_latents_by_dim_{args.loc}{tag}.pkl"
    with open(lat_path, "wb") as f:
        pickle.dump(by_dim, f)
    fail_path = f"{out_dir}/failed_cids_{args.loc}{tag}.json"
    with open(fail_path, "w") as f:
        json.dump({"failed": {str(k): v for k, v in failed.items()},
                   "skipped_latent_dims": {str(k): v for k, v in skipped_dims.items()}},
                  f, indent=2)
    if not rows:
        raise SystemExit(f"Nenhum latent_dim utilizável ({skipped_dims}). Detalhes em {fail_path}.")

    # --- CSVs de avaliação (um por distância + todos) ---------------------------------------
    df = pd.DataFrame(rows)
    for col in ("clusters", "representatives", "cids", "cluster_sizes"):
        df[col] = df[col].apply(lambda v: json.dumps(v) if isinstance(v, list) else v)
    df = df[REFERENCE_COLUMNS + [c for c in df.columns if c not in REFERENCE_COLUMNS]]
    k = f"_k{args.n_clusters}"
    for name, part in df.groupby("distance_fn", sort=False):
        part.to_csv(f"{out_dir}/latent_dimensions_evaluation_{name}{tag}{k}.csv", index=False)
    all_path = f"{out_dir}/latent_dimensions_evaluation_all_metrics{tag}{k}.csv"
    df.to_csv(all_path, index=False)

    # --- comitês fixos ----------------------------------------------------------------------
    committees = []
    for ld in by_dim:
        ld_rows = [r for r in rows if r["latent_dim"] == ld]
        row = lc.pick_committee_row(ld_rows, args.committee_distance, args.legacy_stability)
        if row is None:
            log(WARNING, f"ld{ld}: sem comitê para '{args.committee_distance}' (distância falhou).")
            continue
        payload = lc.committee_payload(row, {
            "loc": args.loc, "latent_dim": ld, "signature": args.signature, "suffix": args.suffix,
            "n_clusters": args.n_clusters, "min_cluster_size": args.min_cluster_size,
            "linkage": args.linkage, "n_bootstrap": args.n_bootstrap,
            "legacy_stability": args.legacy_stability, "committee_distance": args.committee_distance,
            "generator_config": configs[ld]})
        path = (f"{out_dir}/representative_in_{args.n_clusters}_clusters_ld{ld}_"
                f"{row['distance_fn']}{tag}.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=jsonable)
        committees.append((ld, row, path))

    # --- figuras ----------------------------------------------------------------------------
    if args.plots:
        make_figures(args, df, by_dim, fig_payloads, committees, tag, out_dir)

    # --- relatório --------------------------------------------------------------------------
    show = df[df["error"].isna()][["latent_dim", "distance_fn", "mean_stability", "std_stability",
                                   "normalized_cost", "silhouette_score", "representatives"]]
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    for ld, row, path in committees:
        print(f"Comitê ld{ld} ({row['distance_fn']}): {', '.join(row['representatives'])} "
              f"| silhueta {row['silhouette_score']:.3f} -> {os.path.basename(path)}")
    if skipped_dims:
        print(f"latent_dims pulados: {sorted(skipped_dims)} (motivos em {os.path.basename(fail_path)})")
    print(f"\nProdutos em {out_dir}/: {os.path.basename(all_path)}, "
          f"{os.path.basename(lat_path)}, {os.path.basename(fail_path)}")


if __name__ == "__main__":
    main()
