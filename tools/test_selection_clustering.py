"""E1 — verificacao da corretude do clustering de selecao.

Latentes sinteticos com estrutura de cluster CONHECIDA (4 blobs bem separados em 8-D,
a mesma dimensao que a simulacao vai usar). Checa:
  1. o sweep corrigido escolhe uma metrica que recupera os clusters (ARI == 1.0);
  2. o modo legado (argmax de um custo) escolhe outra metrica e/ou piora a recuperacao;
  3. cosine_distance e uma distancia de verdade (medoide correto);
  4. o comite fixo e o semanal usam a base comum e produzem selection_log utilizavel;
  5. o fallback aleatorio e reprodutivel por semente.
"""
import os
import sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import adjusted_rand_score
from src.base.clustering import BaseClustering, cosine_distance, cosine_similarity
from src.base.selection_strategy import (TimeVAE, TimeVAEWeeklyRepresentativeSelection,
                                         DISTANCE_FUNCTIONS, LEGACY_DISTANCE_FUNCTIONS)

LATENT_DIM, N_CLUSTERS, PER_CLUSTER = 8, 4, 6
rng = np.random.RandomState(0)

centers = rng.normal(0, 1, size=(N_CLUSTERS, LATENT_DIM)) * 6.0
X, truth, cids = [], [], []
for k in range(N_CLUSTERS):
    for j in range(PER_CLUSTER):
        X.append(centers[k] + rng.normal(0, 0.25, size=LATENT_DIM))
        truth.append(k)
        cids.append(f"c{k}{j}")
X = np.array(X); truth = np.array(truth)
print(f"{len(cids)} clientes sinteticos, {N_CLUSTERS} clusters verdadeiros, dim={LATENT_DIM}\n")

fails = []
def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond: fails.append(name)

# ---------------------------------------------------------------- 1/2. sweep
print("1) Sweep de metricas: corrigido (argmin custo normalizado) vs legado (argmax custo)")
rows = []
for name, fn in DISTANCE_FUNCTIONS.items():
    m = BaseClustering(n_clusters=N_CLUSTERS, distance_fn=fn, min_cluster_size=1)
    r = m.centroid_stability(X, n_bootstrap=20, legacy=False)
    ari = adjusted_rand_score(truth, BaseClustering(
        n_clusters=N_CLUSTERS, distance_fn=fn, min_cluster_size=1).fit_predict(X))
    rows.append((name, r["normalized_cost"], r["mean_cost"], r["scale"], ari))

print(f"    {'metrica':<18} {'custo_norm':>11} {'custo':>11} {'escala':>11} {'ARI':>6}")
for n, nc, mc, sc, ari in rows:
    print(f"    {n:<18} {nc:11.4f} {mc:11.4f} {sc:11.4f} {ari:6.3f}")

new_best = min(rows, key=lambda r: r[1])
legacy_rows = []
for name, fn in LEGACY_DISTANCE_FUNCTIONS.items():
    m = BaseClustering(n_clusters=N_CLUSTERS, distance_fn=fn, min_cluster_size=1)
    r = m.centroid_stability(X, n_bootstrap=20, legacy=True)
    ari = adjusted_rand_score(truth, BaseClustering(
        n_clusters=N_CLUSTERS, distance_fn=fn, min_cluster_size=1).fit_predict(X))
    legacy_rows.append((name, r["mean_stability"], ari))
legacy_best = max(legacy_rows, key=lambda r: r[1])

print(f"\n    corrigido -> '{new_best[0]}' (custo_norm {new_best[1]:.4f}, ARI {new_best[4]:.3f})")
print(f"    legado    -> '{legacy_best[0]}' (mean_stability {legacy_best[1]:.4f}, ARI {legacy_best[2]:.3f})")
check("metrica corrigida recupera os clusters (ARI == 1.0)", new_best[4] == 1.0,
      f"ARI={new_best[4]:.3f}")
check("legado escolhe metrica diferente ou pior", legacy_best[0] != new_best[0] or legacy_best[2] < 1.0,
      f"legado='{legacy_best[0]}' ARI={legacy_best[2]:.3f}")

# ---------------------------------------------------------------- 3. cosine
print("\n2) cosine_distance e distancia (nao similaridade)")
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
check("cosine_distance(ortogonais) == 1", np.isclose(cosine_distance(a, b), 1.0))
check("cosine_distance(iguais) == 0", np.isclose(cosine_distance(a, a), 0.0))
check("cosine_similarity antiga devolve similaridade (== 0 p/ ortogonais)",
      np.isclose(cosine_similarity(a, b), 0.0))
m = BaseClustering(n_clusters=N_CLUSTERS, distance_fn=cosine_distance, min_cluster_size=1)
m.fit_predict(X)
reps = m.get_representatives()
ok = True
for r in reps:
    lbl = m.labels_[r]; idxs = np.where(m.labels_ == lbl)[0]
    cen = X[idxs].mean(axis=0)
    if r != min(idxs, key=lambda i: cosine_distance(X[i], cen)): ok = False
check("get_representatives devolve o medoide sob cosine", ok)

# ---------------------------------------------------------------- 3b. hassanat
print("\n3) hassanat e uma metrica no regime de z_mean (coordenadas com sinal)")
h_new = DISTANCE_FUNCTIONS['hassanat']
h_old = LEGACY_DISTANCE_FUNCTIONS['hassanat']
rz = np.random.RandomState(0)
Z = rz.normal(0, 1.5, size=(2000, 2, LATENT_DIM))   # escala tipica de um prior N(0, I)
vn = np.array([h_new(p, q) for p, q in Z])
vo = np.array([h_old(p, q) for p, q in Z])
check("hassanat corrigida e nao-negativa e limitada em [0, dim]",
      bool((vn >= 0).all() and (vn <= LATENT_DIM).all()),
      f"min={vn.min():.4f} max={vn.max():.4f}")
check("hassanat corrigida: identidade e simetria",
      bool(np.isclose(h_new(Z[0, 0], Z[0, 0]), 0.0)
           and np.isclose(h_new(Z[0, 0], Z[0, 1]), h_new(Z[0, 1], Z[0, 0]))))
check("versao antiga de fato produzia distancias negativas", bool((vo < 0).any()),
      f"{int((vo < 0).sum())}/{len(vo)} pares negativos, min={vo.min():.1f} max={vo.max():.1f}")

# ---------------------------------------------------------------- 4. estrategias
print("\n4) Estrategias ponta a ponta")
registered_fixed = {c: {"latent_space": X[i]} for i, c in enumerate(cids)}
s = TimeVAE(min_cluster_size=1, n_bootstrap=20, seed=0)
sel1 = s.select(registered_fixed, N_CLUSTERS)
sel2 = s.select(registered_fixed, N_CLUSTERS)
check("comite fixo cacheia (2 chamadas, mesmo comite)", sel1 == sel2, f"{sel1}")
check("comite fixo cobre os 4 clusters verdadeiros",
      len({c[1] for c in sel1}) == N_CLUSTERS, f"{sorted(sel1)}")
check("selection_log registra a metrica vencedora",
      s.selection_log[0]["metric"] is not None and s.selection_log[0]["fallback"] is None,
      f"metric={s.selection_log[0]['metric']}")
check("selection_log e serializavel em JSON", bool(json.dumps(s.selection_log)))

# semanal: 3 semanas. week_2 e a mesma estrutura com ruido; week_3 tem uma estrutura de
# clusters GENUINAMENTE diferente (novos centros, nova associacao cliente->cluster), que e o
# caso em que o comite tem de mudar.
rng3 = np.random.RandomState(7)
centers3 = rng3.normal(0, 1, size=(N_CLUSTERS, LATENT_DIM)) * 6.0
perm = rng3.permutation(len(cids))
X3 = np.empty_like(X)
for pos, i in enumerate(perm):
    X3[i] = centers3[pos // PER_CLUSTER] + rng3.normal(0, 0.25, size=LATENT_DIM)

weekly = {}
for i, c in enumerate(cids):
    weekly[c] = {"latent_space": {
        "week_1": X[i], "week_2": X[i] + 0.05,
        "week_3": X3[i],
    }}
w = TimeVAEWeeklyRepresentativeSelection(rounds_per_week=1, min_cluster_size=1, n_bootstrap=20, seed=0)
weeks = [w.select(weekly, N_CLUSTERS) for _ in range(5)]
keys = [e["week_key"] for e in w.selection_log]
check("semanal avanca a janela a cada rodada", keys == ["week_1", "week_2", "week_3"],
      f"{keys} (rodadas 4-5 saturam na week_3 via cache)")
check("semanal satura na ultima semana disponivel", weeks[2] == weeks[3] == weeks[4])
check("comite muda quando a estrutura muda", sorted(weeks[0]) != sorted(weeks[2]),
      f"w1={sorted(weeks[0])} w3={sorted(weeks[2])}")

# ---------------------------------------------------------------- 5. fallback
print("\n5) Fallback aleatorio reprodutivel")
broken = {c: {"latent_space": X[i]} for i, c in enumerate(cids)}
def make_broken(seed):
    st = TimeVAE(min_cluster_size=1, n_bootstrap=5, seed=seed)
    st.available_distances = {"boom": lambda p1, p2: (_ for _ in ()).throw(RuntimeError("boom"))}
    return st
r1 = make_broken(0).select(broken, N_CLUSTERS)
r2 = make_broken(0).select(broken, N_CLUSTERS)
r3 = make_broken(1).select(broken, N_CLUSTERS)
check("fallback e deterministico para a mesma semente", r1 == r2, f"{r1}")
check("fallback muda com a semente", r1 != r3, f"seed0={r1} seed1={r3}")
st = make_broken(0); st.select(broken, N_CLUSTERS)
check("fallback registrado no selection_log", st.selection_log[-1]["fallback"] == "all-metrics-failed")
check("fallback nao e cacheado", st.cached_representatives is None)

print("\n" + ("TODAS AS VERIFICACOES PASSARAM" if not fails else f"FALHAS: {fails}"))
sys.exit(1 if fails else 0)
