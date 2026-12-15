"""Preparação do conjunto Sensy para o TimeVAE (ver src/dataset/sensy.py).

Etapas:
  cache     — bruto (~2 s, .csv.zst) -> cache de 1 minuto + estatísticas do bruto, por medidor,
              em dataset/sensy/cache/. Lê os ~61 GB uma única vez; o resto do fluxo só usa o cache.
  features  — cache -> dataset/sensy/<freq>/{train,test}/<cid>.csv no formato que o Processing já
              consome (o mesmo da Pecan). Teste = últimos --test_days dias.
  numpy     — CSV -> .npy + metadata (migrate_data_numpy.migrate), com a validação até o fim do
              arquivo de treino (--val_end 1.0).
  all       — features + numpy.

Por padrão, features/numpy cobrem os 11 clientes (SENSY_CLIENTS); cache cobre os 14 medidores.

Exemplos:
  python prepare_sensy.py --stage cache --jobs 5
  python prepare_sensy.py --stage all --freq 15min --test_days 28 --jobs 4
  python prepare_sensy.py --stage numpy --cids 0
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.dataset.sensy import (CACHE_DIR, SENSY_CLIENTS, SENSY_EXCLUDED, SENSY_FILES, SENSY_ROOT,
                               build_minute_cache, client_dirs, load_rawstats, write_client_csvs)


def _cache_one(cid, root, cache_dir, overwrite):
    t0 = time.time()
    out = build_minute_cache(cid, root=root, cache_dir=cache_dir, overwrite=overwrite)
    return cid, out, time.time() - t0


def stage_cache(args):
    cids = args.cids if args.cids else list(SENSY_FILES)
    print(f"[cache] {len(cids)} medidor(es), {args.jobs} processo(s) -> {args.cache_dir}")
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(_cache_one, cid, args.root, args.cache_dir, args.overwrite) for cid in cids]
        for fut in as_completed(futs):
            cid, out, secs = fut.result()
            if out is None:
                print(f"[cache] {cid:>2} {SENSY_FILES[cid]}: já existe (use --overwrite)")
                continue
            st = load_rawstats(cid, args.cache_dir)
            print(f"[cache] {cid:>2} {SENSY_FILES[cid]}: {st['rows']:,} linhas, "
                  f"{st['n_minutes']:,} minutos, {st['n_gaps']} lacunas > 60 s, "
                  f"{st['n_duplicates']} duplicatas, {st['n_glitch_samples']:,} amostras com glitch "
                  f"({secs / 60:.1f} min)")


def _features_one(cid, args):
    return write_client_csvs(cid, freq=args.freq, test_days=args.test_days, max_interp=args.max_interp,
                             num_lags=args.num_lags, root=args.root, cache_dir=args.cache_dir)


def stage_features(args, cids):
    print(f"[features] {len(cids)} cliente(s), freq={args.freq}, teste={args.test_days} d, "
          f"interpolação até {args.max_interp}")
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for st in ex.map(_features_one, cids, [args] * len(cids)):
            print(f"[features] {st['cid']:>2} {st['name']}: {st['train_rows']:,} linhas de treino + "
                  f"{st['test_rows']:,} de teste (desde {st['test_start']}); "
                  f"{st['slots_interpolated']} slots interpolados, {st['slots_dropped']} removidos, "
                  f"{st['cuts']} cortes (~{st['windows_crossing_cuts_approx']} janelas atravessam um corte)")


def _numpy_one(cid, args):
    import contextlib, io
    from migrate_data_numpy import build_parser, migrate
    train_dir, test_dir = client_dirs(args.freq, args.root)
    margs = build_parser().parse_args([
        "--loc", "sensy", "--filter_bs", str(cid), "--data_path", train_dir, "--test_path", test_dir,
        "--num_lags", str(args.num_lags), "--val_end", str(args.val_end)])
    with contextlib.redirect_stdout(io.StringIO()):
        meta = migrate(margs)
    return cid, meta


def stage_numpy(args, cids):
    print(f"[numpy] {len(cids)} cliente(s), num_lags={args.num_lags}, val_end={args.val_end}")
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for cid, meta in ex.map(_numpy_one, cids, [args] * len(cids)):
            print(f"[numpy] {cid:>2} {SENSY_FILES[cid]}: input_dim={meta['input_dim']}, "
                  f"output_dim={meta['output_dim']}, treino={meta['num_train_samples']:,}, "
                  f"validação={meta['num_val_samples']:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["cache", "features", "numpy", "all"], required=True)
    parser.add_argument("--cids", type=int, nargs="+", default=None,
                        help=f"Medidores (default: os 14 no cache, os 11 clientes nas demais). {dict(SENSY_FILES)}")
    parser.add_argument("--freq", type=str, default="15min", help="Resolução do modelo (pandas offset).")
    parser.add_argument("--test_days", type=int, default=28, help="Últimos N dias de cada cliente vão para o teste.")
    parser.add_argument("--max_interp", type=str, default="1h",
                        help="Lacunas até esta duração são interpoladas; as maiores têm as linhas removidas.")
    parser.add_argument("--num_lags", type=int, default=96)
    parser.add_argument("--val_end", type=float, default=1.0,
                        help="Fim da validação (fração do arquivo de treino); ver Processing.to_train_val.")
    parser.add_argument("--jobs", type=int, default=4,
                        help="Processos em paralelo (um arquivo por processo; ~2-3 GB de RAM cada).")
    parser.add_argument("--root", type=str, default=SENSY_ROOT)
    parser.add_argument("--cache_dir", type=str, default=CACHE_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.stage == "cache":
        stage_cache(args)
        return
    cids = args.cids if args.cids else SENSY_CLIENTS
    excluded = [c for c in cids if c in SENSY_EXCLUDED]
    if excluded:
        parser.error(f"cids {excluded} estão em SENSY_EXCLUDED e não viram clientes: "
                     + "; ".join(SENSY_EXCLUDED[c] for c in excluded))
    if args.stage in ("features", "all"):
        stage_features(args, cids)
    if args.stage in ("numpy", "all"):
        stage_numpy(args, cids)


if __name__ == "__main__":
    main()
