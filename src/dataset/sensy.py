"""Adaptador do conjunto Sensy (dataset/sensy/) para o pipeline do TimeVAE.

O Sensy é um único local (cozinha comercial, hora local de Portugal) com um medidor geral
trifásico (`aggregated.csv.zst`) e 13 submedidores (`appliances/NN_Nome.csv.zst`), amostrados a
~2 s de 2022-08 a 2025-05. Cada arquivo tem `Timestamp` + I/V/P/Q/S/PF por fase (P1..P3) e os
totais `P_Total, Q_Total, S_Total, PF_Total`; nas cargas monofásicas as fases 2/3 são NaN.

Este módulo cobre a etapa E1: ler o bruto (~61 GB descomprimidos) UMA vez e gravar um cache a
1 minuto, mais estatísticas do bruto, para que o notebook de exploração e a geração de features
nunca mais precisem reler os .csv.zst.

Decisões tomadas aqui (ver o notebook `sensy_exploracao.ipynb`):

* **Glitches a 2 s.** `P > S` numa fase NÃO é, por si só, glitch: numa carga que oscila rápido
  (fase 2 do agregado), P e S são integrados de formas diferentes dentro dos 2 s, e P fica
  ~1,2x acima de S em ~16% das amostras. Descartá-las puxaria a média para baixo (~2,7% num
  recorte de 10 dias), ou seja, um viés. O glitch real é um pico ISOLADO, como a linha de
  2023-01-20 21:35:20 (P_P3 = 87 kW, Q = 0, PF = 15,7, com as vizinhas em ~7 kW). Regra: P de uma
  fase acima de `2 x max(S da fase em t-1, t, t+1) + 500 W`, ou P negativo. Uma amostra em que
  QUALQUER fase viola a regra tem todas as grandezas de potência/corrente descartadas (só as
  tensões ficam), para o P_Total médio do minuto não ser subestimado por uma fase faltando.
  Marca ~0,002% das amostras.
* **Horário de verão.** Os timestamps são hora local de parede. Na volta do horário de verão a
  hora 01:00–02:00 é registrada duas vezes e as duas passagens vêm INTERCALADAS (mesmo segundo,
  tensões diferentes; não há retrocesso no relógio), então não dá para separá-las. Agregando por
  relógio de parede, a média do minuto é a média das duas horas e `n_samples` dobra, o que fica
  visível no cache. Na ida, a hora 01:00–02:00 não existe e vira lacuna (tratada na E3).
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd

SENSY_ROOT = "dataset/sensy"
CACHE_DIR = f"{SENSY_ROOT}/cache"

# cid -> nome do arquivo (sem .csv.zst). cid 0 é o medidor geral; as cargas usam o prefixo do
# arquivo. Os cids são inteiros porque `Processing.read_data` filtra com `int(filter_data)`.
SENSY_FILES: Dict[int, str] = {
    0: "aggregated",
    1: "01_AC_1",
    2: "02_AC_2",
    3: "03_Forno",
    4: "04_Fritadeiras",
    5: "05_HVAC",
    6: "06_Iluminacao_1",
    7: "07_Iluminacao_2",
    8: "08_Iluminacao_3",
    9: "09_Maquina_de_Lavar_Loica",
    10: "10_Piso_1",
    11: "11_Tomadas_1",
    12: "12_Tomadas_2",
    13: "13_Tomadas_3",
}

# Medidores que passam pelo cache e pelo notebook, mas NÃO viram clientes do TimeVAE (decidido em
# 2026-12-15, após o perfilamento).
SENSY_EXCLUDED: Dict[int, str] = {
    2: "AC_2 sem registros após 2024-04-20: ficaria sem o último ano e com período de teste "
       "diferente dos demais.",
    7: "Iluminação_2 ~99% do tempo em zero (p99 = 0 kW, máx. ~0,1 kW): o minmax amplificaria só ruído.",
    8: "Iluminação_3 ~99% do tempo em zero (p99 = 0 kW, máx. ~0,1 kW): o minmax amplificaria só ruído.",
}

SENSY_CLIENTS = [cid for cid in SENSY_FILES if cid not in SENSY_EXCLUDED]

PHASES = ("P1", "P2", "P3")
# Grandezas descartadas numa amostra com glitch (a tensão é medida à parte e continua válida).
POWER_PREFIXES = ("I_", "P_", "Q_", "S_", "PF_")

# Critério de glitch (pico isolado): P da fase acima de GLITCH_RATIO vezes o maior S da fase na
# vizinhança (t-1, t, t+1) mais GLITCH_ABS_W. A vizinhança absorve o descompasso entre P e S de
# uma carga que oscila rápido.
GLITCH_RATIO = 2.0
GLITCH_ABS_W = 500.0

# Histograma do bruto (P_Total em W): bin [0, 1) para "desligado" e bins log até ~200 kW.
RAW_HIST_EDGES = np.concatenate([[0.0], np.logspace(0, np.log10(2e5), 241)])

CHUNKSIZE = 2_000_000
GAP_SECONDS = 60.0


def raw_path(cid: int, root: str = SENSY_ROOT) -> str:
    name = SENSY_FILES[cid]
    sub = "" if cid == 0 else "appliances/"
    return f"{root}/{sub}{name}.csv.zst"


def cache_paths(cid: int, cache_dir: str = CACHE_DIR):
    return f"{cache_dir}/{cid}_1min.pkl", f"{cache_dir}/{cid}_rawstats.json"


def phase_glitches(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """Por fase: True nas amostras com pico isolado de P (ver GLITCH_RATIO) ou P negativo.
    Fases ausentes (NaN, nas cargas monofásicas) nunca contam como glitch. Nas bordas do chunk
    falta um vizinho, e o máximo usa só os disponíveis."""
    out = {}
    for ph in PHASES:
        p, s = df[f"P_{ph}"], df[f"S_{ph}"]
        s_ref = pd.concat([s, s.shift(1), s.shift(-1)], axis=1).max(axis=1)
        bad = (p > GLITCH_RATIO * s_ref + GLITCH_ABS_W) | (p < 0)
        out[ph] = bad.fillna(False)
    return out


def glitch_mask(df: pd.DataFrame) -> pd.Series:
    """True nas amostras em que alguma fase disponível é fisicamente inconsistente."""
    by_phase = phase_glitches(df)
    return by_phase["P1"] | by_phase["P2"] | by_phase["P3"]


def _minute_partials(ch: pd.DataFrame, value_cols, minute: pd.Series) -> pd.DataFrame:
    """Somas, contagens e extremos por minuto de um chunk, para combinar entre chunks."""
    g = ch[value_cols].groupby(minute.values)
    parts = {
        "sum": g.sum(min_count=1),
        "cnt": g.count(),
        "max": ch[["P_Total"]].groupby(minute.values).max(),
        "min": ch[["P_Total"]].groupby(minute.values).min(),
    }
    out = pd.concat(parts, axis=1)
    out[("n", "samples")] = minute.groupby(minute.values).size()
    out[("n", "glitch")] = ch["_glitch"].groupby(minute.values).sum()
    return out


def build_minute_cache(cid: int, root: str = SENSY_ROOT, cache_dir: str = CACHE_DIR,
                       chunksize: int = CHUNKSIZE, overwrite: bool = False) -> Optional[str]:
    """Lê o bruto do medidor `cid` em chunks e grava o cache de 1 minuto + estatísticas do bruto.

    Cache (`{cid}_1min.pkl`, DataFrame float32 indexado pelo minuto de parede):
      - `<coluna>`: média no minuto de cada grandeza, já sem as amostras com glitch;
      - `P_Total_max`/`P_Total_min`: extremos do P_Total limpo no minuto (picos que a média apaga);
      - `n_samples`: amostras no minuto (≈2x na hora repetida do horário de verão);
      - `n_glitch`: amostras descartadas por glitch.
    Minutos sem nenhuma amostra NÃO aparecem (as lacunas ficam implícitas no índice).

    Estatísticas (`{cid}_rawstats.json`): linhas, intervalo, quantis de Δt, lacunas > 60 s
    (início, fim e duração), duplicatas por hora, NaN por coluna, extremos antes/depois da limpeza,
    glitches por fase e histogramas do P_Total bruto e limpo (`RAW_HIST_EDGES`)."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_pkl, stats_json = cache_paths(cid, cache_dir)
    if not overwrite and os.path.exists(cache_pkl) and os.path.exists(stats_json):
        return None
    t0 = time.time()
    src = raw_path(cid, root)

    reader = pd.read_csv(src, compression="zstd", chunksize=chunksize, parse_dates=["Timestamp"])
    partials = []
    n_rows, prev_ts = 0, None
    first_ts = last_ts = None
    nan_counts = raw_min = raw_max = clean_min = clean_max = None
    glitch_by_phase = {ph: 0 for ph in PHASES}
    n_glitch = 0
    dup_by_hour: Dict[str, int] = {}
    gaps = []
    dts = []
    hist_raw = np.zeros(len(RAW_HIST_EDGES) - 1, dtype=np.int64)
    hist_clean = np.zeros_like(hist_raw)

    for ch in reader:
        ts = ch["Timestamp"]
        n_rows += len(ch)
        first_ts = first_ts if first_ts is not None else ts.iloc[0]
        last_ts = ts.iloc[-1]
        value_cols = [c for c in ch.columns if c != "Timestamp"]

        # Δt (com a fronteira entre chunks), lacunas e duplicatas.
        dt_np = ts.diff().dt.total_seconds().to_numpy(dtype=np.float64, copy=True)
        if prev_ts is not None:
            dt_np[0] = (ts.iloc[0] - prev_ts).total_seconds()
        prev_ts = ts.iloc[-1]
        dts.append(dt_np[~np.isnan(dt_np)].astype(np.float32))
        for i in np.flatnonzero(dt_np > GAP_SECONDS):
            end = ts.iloc[i]
            gaps.append({"start": str(end - pd.Timedelta(seconds=dt_np[i])), "end": str(end),
                         "seconds": float(dt_np[i])})
        dup = ts[dt_np == 0]
        for hour, n in dup.dt.strftime("%Y-%m-%d %H").value_counts().items():
            dup_by_hour[hour] = dup_by_hour.get(hour, 0) + int(n)

        # Estatísticas do bruto, antes da limpeza.
        nan = ch[value_cols].isna().sum()
        nan_counts = nan if nan_counts is None else nan_counts + nan
        mn, mx = ch[value_cols].min(), ch[value_cols].max()
        raw_min = mn if raw_min is None else np.fmin(raw_min, mn)
        raw_max = mx if raw_max is None else np.fmax(raw_max, mx)
        hist_raw += np.histogram(ch["P_Total"].dropna(), bins=RAW_HIST_EDGES)[0]

        # Limpeza dos glitches.
        by_phase = phase_glitches(ch)
        for ph in PHASES:
            glitch_by_phase[ph] += int(by_phase[ph].sum())
        bad = by_phase["P1"] | by_phase["P2"] | by_phase["P3"]
        n_glitch += int(bad.sum())
        power_cols = [c for c in value_cols if c.startswith(POWER_PREFIXES)]
        ch.loc[bad, power_cols] = np.nan
        ch["_glitch"] = bad.astype(np.int32)

        mn, mx = ch[value_cols].min(), ch[value_cols].max()
        clean_min = mn if clean_min is None else np.fmin(clean_min, mn)
        clean_max = mx if clean_max is None else np.fmax(clean_max, mx)
        hist_clean += np.histogram(ch["P_Total"].dropna(), bins=RAW_HIST_EDGES)[0]

        partials.append(_minute_partials(ch, value_cols, ts.dt.floor("min")))

    # Combina os parciais (um minuto pode cair em dois chunks).
    allp = pd.concat(partials)
    agg = {col: ("max" if col[0] == "max" else "min" if col[0] == "min" else "sum") for col in allp.columns}
    allp = allp.groupby(level=0).agg(agg)
    means = allp["sum"] / allp["cnt"].replace(0, np.nan)
    cache = means.astype(np.float32)
    cache["P_Total_max"] = allp[("max", "P_Total")].astype(np.float32)
    cache["P_Total_min"] = allp[("min", "P_Total")].astype(np.float32)
    cache["n_samples"] = allp[("n", "samples")].astype(np.int32)
    cache["n_glitch"] = allp[("n", "glitch")].astype(np.int32)
    cache.index = pd.DatetimeIndex(cache.index, name="minute")
    cache.columns.name = None
    cache.to_pickle(cache_pkl)

    dt_all = np.concatenate(dts) if dts else np.array([], dtype=np.float32)
    q = [0.0, 0.01, 0.5, 0.99, 0.999, 1.0]
    stats = {
        "cid": cid,
        "name": SENSY_FILES[cid],
        "excluded": SENSY_EXCLUDED.get(cid),
        "rows": n_rows,
        "first": str(first_ts),
        "last": str(last_ts),
        "dt_quantiles": dict(zip([str(x) for x in q], np.quantile(dt_all, q).astype(float).tolist())),
        "dt_median": float(np.median(dt_all)),
        "n_duplicates": int((dt_all == 0).sum()),
        "n_backwards": int((dt_all < 0).sum()),
        "duplicates_by_hour": dict(sorted(dup_by_hour.items())),
        "gaps": gaps,
        "n_gaps": len(gaps),
        "gap_hours_total": float(sum(g["seconds"] for g in gaps) / 3600),
        "nan": {k: int(v) for k, v in nan_counts.items()},
        "raw_min": {k: float(v) for k, v in raw_min.items()},
        "raw_max": {k: float(v) for k, v in raw_max.items()},
        "clean_min": {k: float(v) for k, v in clean_min.items()},
        "clean_max": {k: float(v) for k, v in clean_max.items()},
        "n_glitch_samples": n_glitch,
        "glitch_by_phase": glitch_by_phase,
        "glitch_rule": {"ratio": GLITCH_RATIO, "abs_w": GLITCH_ABS_W},
        "hist_edges_w": RAW_HIST_EDGES.tolist(),
        "hist_raw": hist_raw.tolist(),
        "hist_clean": hist_clean.tolist(),
        "n_minutes": int(len(cache)),
        "build_seconds": round(time.time() - t0, 1),
    }
    with open(stats_json, "w") as f:
        json.dump(stats, f, indent=1)
    return cache_pkl


def load_minute_cache(cid: int, cache_dir: str = CACHE_DIR) -> pd.DataFrame:
    return pd.read_pickle(cache_paths(cid, cache_dir)[0])


def load_rawstats(cid: int, cache_dir: str = CACHE_DIR) -> dict:
    with open(cache_paths(cid, cache_dir)[1]) as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------
# E3: cache de 1 minuto -> frame de features na resolução do modelo -> CSV no formato da Pecan
# ----------------------------------------------------------------------------------------------
# Canais endógenos (os que o gerador condicional MODELA), comuns a todos os clientes para que um
# único --gen_channels sirva a todos. Contexto = só calendário (decidido em 2026-12-15).
ENDOGENOUS = ["consumption", "reactive", "peak_consumption", "prev_consumption", "consumption_change"]
CALENDAR = ["year", "month", "day", "hour", "minute", "day_of_week", "week_of_year"]


def build_features(cid: int, freq: str = "15min", max_interp: str = "1h",
                   cache_dir: str = CACHE_DIR):
    """Frame de features de um medidor na resolução `freq`, a partir do cache de 1 minuto.

    * `consumption`: média de P_Total no slot (kW), a série-alvo, como o `consumption` da Pecan;
    * `reactive`: média de Q_Total (kvar);
    * `peak_consumption`: maior P_Total a 2 s no slot (kW), que guarda os picos que a média apaga;
    * `prev_consumption`, `consumption_change`: consumo do slot anterior e a diferença (como na
      Pecan, calculados sobre as LINHAS, depois de remover as lacunas longas);
    * calendário (hora local de parede): `year, month, day, hour, minute, day_of_week, week_of_year`.

    Lacunas: até `max_interp` (inclui a hora que some na ida do horário de verão) são interpoladas
    linearmente; as maiores têm as linhas removidas, e as janelas passam a atravessar o salto,
    como na Pecan. Retorna (frame indexado pelo início do slot, estatísticas do tratamento)."""
    m = load_minute_cache(cid, cache_dir)
    p = m["P_Total"].resample(freq)
    f = pd.DataFrame({
        "consumption": p.mean() / 1000,
        "reactive": m["Q_Total"].resample(freq).mean() / 1000,
        "peak_consumption": m["P_Total_max"].resample(freq).max() / 1000,
    })
    f = f.loc[f["consumption"].first_valid_index(): f["consumption"].last_valid_index()]
    slot = pd.Timedelta(freq)
    limit = int(pd.Timedelta(max_interp) / slot)
    missing = f["consumption"].isna()
    f = f.interpolate(method="time", limit=limit, limit_area="inside")
    # interpolate() com limit preenche os primeiros `limit` slots de uma lacuna longa; uma lacuna
    # longa deve ficar inteira de fora, então recoloca NaN onde o buraco original era maior.
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("size")
    long_gap = missing & (run_len > limit)
    f.loc[long_gap] = np.nan
    n_interp = int((missing & ~long_gap).sum())
    f = f.dropna()
    cuts = int((f.index.to_series().diff() > slot).sum())

    f["prev_consumption"] = f["consumption"].shift(1).fillna(f["consumption"].iloc[0])
    f["consumption_change"] = f["consumption"] - f["prev_consumption"]
    idx = f.index
    f["year"] = idx.year
    f["month"] = idx.month
    f["day"] = idx.day
    f["hour"] = idx.hour
    f["minute"] = idx.minute
    f["day_of_week"] = idx.dayofweek
    f["week_of_year"] = idx.isocalendar().week.astype(int).to_numpy()
    stats = {"cid": cid, "name": SENSY_FILES[cid], "freq": freq, "rows": int(len(f)),
             "slots_interpolated": n_interp, "slots_dropped": int(long_gap.sum()),
             "cuts": cuts, "first": str(idx[0]), "last": str(idx[-1])}
    return f[ENDOGENOUS + CALENDAR], stats


def client_dirs(freq: str = "15min", root: str = SENSY_ROOT):
    """(train_dir, test_dir) dos CSVs/.npy do Sensy, com a barra final que os scripts esperam."""
    return f"{root}/{freq}/train/", f"{root}/{freq}/test/"


def write_client_csvs(cid: int, freq: str = "15min", test_days: int = 28, max_interp: str = "1h",
                      num_lags: int = 96, root: str = SENSY_ROOT, cache_dir: str = CACHE_DIR) -> dict:
    """Escreve `<root>/<freq>/{train,test}/<cid>.csv` no formato que `Processing` já consome
    (`Date`, features, `cid`). O teste são os últimos `test_days` dias da série do cliente; o resto
    vai para o arquivo de treino, que o `Processing` divide 80/20 cronologicamente.

    Como o `Processing` gera os lags DENTRO de cada arquivo, as primeiras `num_lags` linhas do teste
    servem só de histórico: o teste tem `test_days*slots_por_dia - num_lags` janelas."""
    f, stats = build_features(cid, freq=freq, max_interp=max_interp, cache_dir=cache_dir)
    split = f.index[-1] - pd.Timedelta(days=test_days) + pd.Timedelta(freq)
    train, test = f.loc[f.index < split], f.loc[f.index >= split]
    if len(test) <= num_lags:
        raise ValueError(f"cid {cid}: --test_days {test_days} gives {len(test)} rows, not more "
                         f"than num_lags={num_lags}; no test window would remain.")
    train_dir, test_dir = client_dirs(freq, root)
    for d, part in ((train_dir, train), (test_dir, test)):
        os.makedirs(d, exist_ok=True)
        out = part.copy()
        out.insert(0, "Date", out.index.strftime("%Y-%m-%d %H:%M:%S"))
        out["cid"] = cid
        out.to_csv(f"{d}/{cid}.csv", index=False, float_format="%.6g")
    stats.update({"test_days": test_days, "train_rows": int(len(train)), "test_rows": int(len(test)),
                  "test_start": str(test.index[0]),
                  # janelas que atravessam um corte (lacuna longa removida), ~num_lags por corte
                  "windows_crossing_cuts_approx": stats["cuts"] * num_lags})
    with open(f"{train_dir}/{cid}_features.json", "w") as fh:
        json.dump(stats, fh, indent=1)
    return stats
