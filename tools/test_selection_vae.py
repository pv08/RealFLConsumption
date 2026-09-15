"""E3 — verificacao do VAE de selecao (condicional + checkpoint com hash de config).

Duas coisas:
  1. NAO-REGRESSAO: com as flags no regime antigo (--sel_channels none --channel_wt none
     --mean_axis_wt 1.0) a assinatura latente tem de sair BIT A BIT igual a do caminho antigo,
     que este arquivo reproduz literalmente em `old_get_latent_space`.
  2. SMOKE no cliente 661: modelo condicional montado certo, nome do checkpoint com hash,
     config espelhada em JSON, cache batendo, e o dict semanal com o numero certo de semanas.

Precisa dos .npy de austin. Uso: python tools/test_selection_vae.py [--full]
(`--full` usa a serie inteira na parte 1; o default trunca para ir rapido).
"""
import os
# Antes de importar torch: seed_all liga os algoritmos deterministicos e, em CUDA, o backward
# aborta sem esta variavel.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import glob
import json
import math
import shutil
import sys
import tempfile

import numpy as np
import torch as T
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.client_learning import ClientLearning
from src.models.timeVAE.timevae import TimeVAE
from src.utils.functions import seed_all

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "dataset/pecanstreet/15min/austin/train/")
TEST = os.path.join(REPO, "dataset/pecanstreet/15min/austin/test/")
CID = 661
ENDOGENOUS = ["consumption", "generation", "leg1v", "leg2v", "prev_consumption", "consumption_change"]

fails = []
def check(name, cond, detail=""):
    print(f"  [{'OK ' if cond else 'FALHA'}] {name}{(' — ' + detail) if detail else ''}")
    if not cond: fails.append(name)


def make_args(**over):
    """Namespace equivalente ao que `app-client.py` monta apos o parse."""
    base = dict(data_path=DATA, test_path=TEST, loc="austin", filter_bs=CID, num_lags=96,
                num_workers=0, batch_size=512, seed=0,
                device="cuda:0" if T.cuda.is_available() else "cpu",
                hidden_dims=[2, 4, 8], trend_poly=0, custom_seats=None, use_residual_conn=True,
                reconstruction_wt=3.0, channel_wt=None, sel_channels=None, cond_dim=32,
                mean_time_wt=None, mean_feat_wt=None, mean_axis_wt=1.0,
                var_wt=0.0, grad_wt=0.0, timevae_lr=1e-3, beta=1.0, kl_anneal_frac=0.0,
                allow_legacy_ckpt=False, log_every=None)
    base.update(over)
    return argparse.Namespace(**base)


def old_get_latent_space(cl, latent_dim, epochs, mode="fixed", samples_per_week=672):
    """Caminho ANTIGO de `ClientLearning.get_latent_space`, reproduzido literalmente.

    VAE incondicional sobre os 44 canais e `fit_timevae`, que chama `train_timevae` com todos os
    defaults: lr 1e-3, beta 1.0, sem annealing, mean_axis_wt 1.0 (os DOIS termos de media ativos)
    e loss uniforme entre canais."""
    timevae = TimeVAE(hidden_sizes=cl.args.hidden_dims, trend_poly=cl.args.trend_poly,
                      custom_seats=cl.args.custom_seats,
                      use_residual_conn=cl.args.use_residual_conn, seq_len=cl.args.num_lags,
                      feat_dim=cl.input_dim, latent_dim=latent_dim, device=cl.args.device)
    train_loader, val_loader = cl._load_data(shuffle=True)
    timevae, _ = cl.fit_timevae(timevae, train_loader, val_loader, epochs)
    timevae.eval()
    latent_vectors = []
    ordered = DataLoader(cl.train_dataset, batch_size=cl.args.batch_size, shuffle=False,
                         num_workers=cl.args.num_workers, pin_memory=True)
    with T.no_grad():
        for X, _ in ordered:
            X = X.to(cl.args.device)
            X = X.reshape(X.size(0), X.size(1), X.size(2))
            z_mean, _, _ = timevae.encoder(X)
            latent_vectors.append(z_mean.cpu())
    all_latents = T.cat(latent_vectors, dim=0)
    if mode == "weekly":
        n = all_latents.size(0)
        return {f"week_{i + 1}": all_latents[i * samples_per_week:
                                             min((i + 1) * samples_per_week, n)].mean(dim=0).numpy()
                for i in range(max(1, math.ceil(n / samples_per_week)))}
    return all_latents.mean(dim=0).numpy()


def truncate(cl, n):
    cl.train_dataset.X, cl.train_dataset.y = cl.train_dataset.X[:n], cl.train_dataset.y[:n]
    cl.val_dataset.X, cl.val_dataset.y = cl.val_dataset.X[:n // 4], cl.val_dataset.y[:n // 4]


ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true")
opts = ap.parse_args()

if not glob.glob(os.path.join(DATA, f"{CID}-train-X.npy")):
    print(f"FALTAM os .npy de austin em {DATA}. Rode migrate_to_numpy.sh --loc austin.")
    sys.exit(2)

origin = os.getcwd()
print(f"device={'cuda:0' if T.cuda.is_available() else 'cpu'}  cliente={CID}\n")

# ============================================================ 1. nao-regressao
print("1) Nao-regressao: regime antigo produz a assinatura antiga, bit a bit")
tmp = tempfile.mkdtemp(prefix="e3-regress-")
try:
    os.chdir(tmp)
    n = None if opts.full else 2000
    args = make_args()

    seed_all(args.seed)
    cl_old = ClientLearning(args=make_args(), cid=CID, seed=0)
    if n: truncate(cl_old, n)
    seed_all(args.seed)
    old_vec = old_get_latent_space(cl_old, latent_dim=8, epochs=1)

    seed_all(args.seed)
    cl_new = ClientLearning(args=make_args(), cid=CID, seed=0)
    if n: truncate(cl_new, n)
    seed_all(args.seed)
    new_vec = cl_new.get_latent_space(8, 1, "fixed", 672)

    check("assinatura identica bit a bit", bool(np.array_equal(old_vec, new_vec)),
          f"n_janelas={len(cl_new.train_dataset)}, max|diff|={np.abs(old_vec - new_vec).max():.3e}")
    check("assinatura tem latent_dim componentes", old_vec.shape == (8,), str(old_vec.shape))
    check("assinatura nao e degenerada", bool(np.isfinite(old_vec).all() and old_vec.std() > 0),
          f"std={old_vec.std():.4f}")

    ckpts = glob.glob("etc/TimeVAE/austin/ckpt/*.pth")
    check("o caminho novo nao usa mais o nome antigo",
          all(f"{CID}-latent_dim_" not in os.path.basename(c) for c in ckpts),
          os.path.basename(ckpts[0]) if ckpts else "nenhum")
finally:
    os.chdir(origin); shutil.rmtree(tmp, ignore_errors=True)

# ============================================================ 2. smoke condicional
print("\n2) Smoke condicional no cliente 661 (serie completa)")
tmp = tempfile.mkdtemp(prefix="e3-smoke-")
try:
    os.chdir(tmp)
    args = make_args(sel_channels=ENDOGENOUS, channel_wt="consumption=20,generation=5",
                     mean_axis_wt=None, hidden_dims=[8, 16, 32])
    seed_all(0)
    cl = ClientLearning(args=args, cid=CID, seed=0)
    n_windows = len(cl.train_dataset)

    vae, gen_idx = cl._build_selection_vae(8)
    cond_idx = [j for j in range(cl.input_dim) if j not in set(gen_idx)]
    check("VAE de selecao e condicional", vae.conditional)
    check("decoder modela so os 6 canais endogenos", len(gen_idx) == 6, f"gen_idx={gen_idx}")
    check("condicionamento cobre os 38 exogenos", len(cond_idx) == 38, f"{len(cond_idx)} canais")
    check("seq_len e num_lags (96), nao num_lags+output_dim (97)",
          vae.decoder.seq_len == 96, f"seq_len={vae.decoder.seq_len}")
    check("consumption esta entre os canais modelados",
          cl._derive_consumption_index() in gen_idx, f"cons_idx={cl._derive_consumption_index()}")

    wt = cl.build_channel_wt({"consumption": 20.0, "generation": 5.0}, channels=gen_idx)
    check("channel_wt restrito aos canais modelados", tuple(wt.shape) == (6,), f"shape={tuple(wt.shape)}")
    check("channel_wt aplica os pesos pedidos", sorted(wt.tolist()) == [1.0, 1.0, 1.0, 1.0, 5.0, 20.0],
          f"{wt.tolist()}")

    seed_all(0)
    weekly = cl.get_latent_space(8, 1, "weekly", 672)
    expected_weeks = math.ceil(n_windows / 672)
    check("dict semanal com o numero certo de semanas", len(weekly) == expected_weeks,
          f"{len(weekly)} semanas para {n_windows} janelas / 672")
    check("chaves week_1..week_N em ordem",
          list(weekly) == [f"week_{i}" for i in range(1, expected_weeks + 1)])
    check("cada semana e um vetor de latent_dim",
          all(v.shape == (8,) and np.isfinite(v).all() for v in weekly.values()))
    check("semanas diferem entre si (assinatura nao e constante)",
          float(np.std([v for v in weekly.values()], axis=0).mean()) > 0,
          f"desvio medio entre semanas={np.std([v for v in weekly.values()], axis=0).mean():.4f}")

    ckpts = [os.path.basename(c) for c in glob.glob("etc/TimeVAE/austin/ckpt/*.pth")]
    check("checkpoint nomeado com -cond e hash de config", len(ckpts) == 1
          and ckpts[0].startswith(f"{CID}-sel-cond-ld8-") and len(ckpts[0].split("-")[-1]) == 12,
          ckpts[0] if ckpts else "nenhum")
    stem = ckpts[0][:-4]
    cfg_path = f"etc/TimeVAE/austin/logs/{stem}-config.json"
    check("config espelhada em JSON", os.path.exists(cfg_path))
    cfg = json.load(open(cfg_path))
    check("config registra canais, cond_dim e pesos",
          cfg["sel_channels"] == gen_idx and cfg["cond_dim"] == 32
          and cfg["channel_wt"] is not None and cfg["seq_len"] == 96,
          f"hidden_dims={cfg['hidden_dims']}, mean_time_wt={cfg['mean_time_wt']}, "
          f"mean_feat_wt={cfg['mean_feat_wt']}")

    # cache: mesma config nao retreina
    seed_all(0)
    again = cl.get_latent_space(8, 1, "weekly", 672)
    check("cache bate: mesma config devolve a mesma assinatura",
          all(np.array_equal(weekly[k], again[k]) for k in weekly))
    check("cache nao criou um segundo checkpoint",
          len(glob.glob("etc/TimeVAE/austin/ckpt/*.pth")) == 1)

    # mudar a loss tem de mudar o hash (o bug do cache velho)
    cl2 = ClientLearning(args=make_args(sel_channels=ENDOGENOUS, channel_wt="consumption=99",
                                        mean_axis_wt=None, hidden_dims=[8, 16, 32]), cid=CID, seed=0)
    seed_all(0)
    cl2.get_latent_space(8, 1, "fixed", 672)
    ck2 = glob.glob("etc/TimeVAE/austin/ckpt/*.pth")
    check("trocar o peso por canal gera outro checkpoint", len(ck2) == 2,
          f"{sorted(os.path.basename(c) for c in ck2)}")
finally:
    os.chdir(origin); shutil.rmtree(tmp, ignore_errors=True)

print("\n" + ("TODAS AS VERIFICACOES PASSARAM" if not fails else f"FALHAS: {fails}"))
sys.exit(1 if fails else 0)
