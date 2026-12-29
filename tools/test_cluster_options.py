"""Opcoes de clustering do cluster_latents.py (--method, --linkage ward, --signature_norm,
--exclude_collapsed). CPU, dados sinteticos. Checa:
  1. o padrao (agglomerative/average) nao mudou: rotulos iguais aos do AgglomerativeClustering cru
     seguido do _enforce_min_cluster_size;
  2. kmedoids recupera blobs bem separados (ARI 1) e e deterministico pela semente;
  3. balanced_kmedoids respeita ceil(n/k) num conjunto "bloco grande + outliers", onde o average
     linkage isola os outliers;
  4. ward exige distancia euclidiana; com ela, recupera os blobs;
  5. todos os metodos rodam a estabilidade por bootstrap (pontos repetidos);
  6. collapsed_clients / normalize_signatures;
  7. committee_payload com excluidos (cluster -1) e o CommitteeSelection aceita o arquivo.

    python tools/test_cluster_options.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from src.base import latent_clustering as lc
from src.base.clustering import BaseClustering, cosine_distance, kmedoids
from src.base.selection_strategy import DISTANCE_FUNCTIONS, CommitteeSelection

fails = []


def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


rng = np.random.RandomState(0)
sq = DISTANCE_FUNCTIONS["euclidean-squared"]

# Blobs bem separados: 5 grupos de 5 em 8-D.
centers = rng.normal(0, 1, (5, 8)) * 8.0
blobs = np.vstack([c + rng.normal(0, 0.3, (5, 8)) for c in centers])
truth = np.repeat(np.arange(5), 5)

# Bloco grande + 4 outliers: o caso das assinaturas reais.
core = rng.normal(0, 1, (21, 8))
outliers = rng.normal(0, 1, (4, 8)) * 1.0 + np.array([[12] * 8, [-12] * 8, [12, -12] * 4, [-12, 12] * 4])
skewed = np.vstack([core, outliers])

print("1. padrao inalterado")
m = BaseClustering(5, sq, "average", 3)
labels = m.fit_predict(skewed)
raw = AgglomerativeClustering(5, metric="precomputed", linkage="average").fit_predict(
    m._compute_distance_matrix(skewed))
ref = BaseClustering(5, sq, "average", 3)
ref.X_ = skewed
check("average + mcs igual ao caminho antigo", np.array_equal(labels, ref._enforce_min_cluster_size(raw)))
check("o average isola os outliers (o problema que motivou as opcoes)",
      sorted(np.bincount(raw).tolist(), reverse=True) == [21, 1, 1, 1, 1],
      str(sorted(np.bincount(raw).tolist(), reverse=True)))

print("2. kmedoids")
lab = BaseClustering(5, sq, method="kmedoids", min_cluster_size=1).fit_predict(blobs)
check("recupera os blobs", adjusted_rand_score(truth, lab) == 1.0, f"ARI {adjusted_rand_score(truth, lab):.3f}")
D = BaseClustering(5, sq)._compute_distance_matrix(skewed)
a, ma = kmedoids(D, 5, random_state=3)
b, mb = kmedoids(D, 5, random_state=3)
check("deterministico pela semente", np.array_equal(a, b) and ma == mb)
check("medoides sao membros do proprio grupo", all(a[m_] == k for k, m_ in enumerate(ma)))

print("3. balanced_kmedoids")
lab = BaseClustering(5, sq, method="balanced_kmedoids", min_cluster_size=3).fit_predict(skewed)
sizes = sorted(np.bincount(lab, minlength=5).tolist(), reverse=True)
check("no maximo ceil(25/5) = 5 por grupo", max(sizes) <= 5, str(sizes))
lab23 = BaseClustering(5, sq, method="balanced_kmedoids", min_cluster_size=3).fit_predict(skewed[:23])
s23 = sorted(np.bincount(lab23, minlength=5).tolist(), reverse=True)
check("23 clientes: <= 5 e >= min_cluster_size", max(s23) <= 5 and min(s23) >= 3, str(s23))
lab = BaseClustering(5, sq, method="balanced_kmedoids", min_cluster_size=1).fit_predict(blobs)
check("blobs de tamanho igual: recupera", adjusted_rand_score(truth, lab) == 1.0)

print("4. ward")
try:
    BaseClustering(5, cosine_distance, linkage="ward")
    check("ward recusa cosseno", False)
except ValueError:
    check("ward recusa cosseno", True)
lab = BaseClustering(5, sq, linkage="ward", min_cluster_size=1).fit_predict(blobs)
check("ward recupera os blobs", adjusted_rand_score(truth, lab) == 1.0)
lab_e = BaseClustering(5, DISTANCE_FUNCTIONS["euclidean"], linkage="ward", min_cluster_size=1).fit_predict(skewed)
lab_s = BaseClustering(5, sq, linkage="ward", min_cluster_size=1).fit_predict(skewed)
check("ward: mesmos rotulos com euclidean e euclidean-squared", np.array_equal(lab_e, lab_s))

print("5. estabilidade por bootstrap em todos os metodos")
for kw in ({}, {"linkage": "ward"}, {"method": "kmedoids"}, {"method": "balanced_kmedoids"}):
    try:
        st = BaseClustering(5, sq, min_cluster_size=3, **kw).centroid_stability(skewed, n_bootstrap=10)
        check(f"{kw or 'padrao'}", np.isfinite(st["normalized_cost"]), f"custo normalizado {st['normalized_cost']:.3f}")
    except Exception as e:
        check(f"{kw or 'padrao'}", False, f"{type(e).__name__}: {e}")

print("6. colapso e normalizacao")
payloads = {"a": {"z_mean": rng.normal(0, 1, (200, 4))},
            "b": {"z_mean": rng.normal(0, 0.01, (200, 4))},           # colapso total
            "c": {"z_mean": np.c_[rng.normal(0, 1, (200, 1)), np.zeros((200, 3))]}}  # 1 ativa
check("colapso total detectado", set(lc.collapsed_clients(payloads, ["a", "b", "c"])) == {"b"})
check("min_active_units 2 tira tambem o de 1 dimensao ativa",
      set(lc.collapsed_clients(payloads, ["a", "b", "c"], min_active_units=2)) == {"b", "c"})
sigs = {"x": np.array([1.0, 2.0, 3.0]), "y": np.array([10.0, 30.0, 20.0]), "k": np.full(3, 5.0)}
z, f = lc.normalize_signatures(sigs, "zcli")
check("zcli: media 0 e desvio 1", all(abs(v.mean()) < 1e-12 and abs(v.std() - 1) < 1e-12 for v in z.values()))
check("zcli: vetor constante descartado", "k" in f and "k" not in z)
z, f = lc.normalize_signatures(sigs, "zfeat")
X = np.array([z[c] for c in sorted(z)])
check("zfeat: cada coordenada com media 0", np.allclose(X.mean(axis=0), 0) and not f)
z, f = lc.normalize_signatures(sigs, "none")
check("none: inalterado", all(np.array_equal(z[c], sigs[c]) for c in sigs))

print("7. comite com excluidos")
row = {"cids": ["a", "c", "d"], "clusters": [0, 1, 1], "representatives": ["a", "d"],
       "distance_fn": "euclidean-squared", "silhouette_score": 0.1, "mean_stability": 1.0,
       "normalized_cost": 0.2}
payload = lc.committee_payload(row, {"loc": "x"}, excluded={"b": "colapso"})
check("excluido com cluster -1 e sem representar",
      payload["clients"]["b"] == {"cluster": -1, "cluster_representative": False})
check("meta registra o excluido", payload["meta"].get("excluded") == {"b": "colapso"})
check("sem excluidos, meta sem a chave", "excluded" not in lc.committee_payload(row, {"loc": "x"})["meta"])
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    json.dump(payload, fh)
cs = CommitteeSelection(fh.name)
cs.validate(2)
sel = cs.select({"a": {}, "b": {}, "c": {}, "d": {}}, 2)
check("CommitteeSelection aceita e treina so os representantes", sorted(sel) == ["a", "d"])
os.unlink(fh.name)

print()
if fails:
    print(f"FALHAS ({len(fails)}): {fails}")
    sys.exit(1)
print("Tudo OK.")
