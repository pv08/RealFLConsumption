"""Avaliação do TimeVAE como modelo generativo via TSTR / TRTS.

Frameworks:
  - TSTR (Train-on-Synthetic, Test-on-Real): treina o regressor em dados SINTÉTICOS
    (amostrados do prior do gerador ajustado no treino real) e avalia no TESTE REAL.
    Mede se o dado gerado é bom o bastante para treinar um previsor útil.
  - TRTS (Train-on-Real, Test-on-Synthetic): treina o regressor no TREINO REAL e avalia
    em dados SINTÉTICOS (amostrados do prior do gerador ajustado no teste real).
    Mede se o modelo treinado no real performa sobre o dado gerado.

O gerador modela janelas de comprimento num_lags+output_dim sobre os canais reais
(consumo incluso); X e y sintéticos saem por separação temporal da janela — sem o
artifício concat_X_y. Ver src/client_learning.py (build_generative_windows / sample_synthetic).

Além da avaliação, o MESMO gerador do split de treino produz a assinatura latente do cliente
(fase `latent`): o `z_mean` do encoder por janela, agregado em assinatura fixa e semanal (semanas do
calendário), mais um CSV de qualidade do latente (dimensões ativas, KL, reconstrução). É o insumo do
clustering e da seleção de clientes.

O clustering dos clientes NÃO é feito aqui: este script só treina e extrai. As assinaturas gravadas
são o insumo de `src/base/latent_clustering.py`.
"""
import pickle
import time
import numpy as np
import pandas as pd
import torch as T
import torch.nn as nn
from argparse import ArgumentParser
from logging import INFO
from torch.utils.data import DataLoader, TensorDataset

from src.client_learning import ClientLearning
from src.data import LocalFileDataset
from src.utils.functions import (get_model, inverse_transform_test, mkdir_if_not_exists,
                                 is_disabled, parse_channel_weights, parse_custom_seas,
                                 pearson, resolve_mean_wts, seed_all)
from src.utils.gpu_lock import GPULock
from src.utils.logger import log
from src.utils.process_executor import ProcessExecutor


def make_loader(X, y, batch_size, shuffle, num_workers):
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


def gen_kwargs(args, cl):
    """Hiperparâmetros do gerador repassados a sample_synthetic (tag '-opt' quando otimizado)."""
    mean_time_wt, mean_feat_wt = resolve_mean_wts(args)
    # Na geração condicional a loss cobre só os canais modelados, então o vetor de pesos precisa
    # ser restrito a eles — senão o broadcast bateria contra o feat_dim errado.
    gen_idx, _ = cl.generative_channel_split()
    return dict(lr=args.gen_lr, beta=args.beta, kl_anneal_frac=args.kl_anneal_frac,
                reconstruction_wt=args.reconstruction_wt,
                mean_time_wt=mean_time_wt, mean_feat_wt=mean_feat_wt,
                var_wt=args.var_wt, grad_wt=args.grad_wt,
                channel_wt=cl.build_channel_wt(parse_channel_weights(args.channel_wt), channels=gen_idx),
                log_every=args.log_every, tag=getattr(args, "_gen_tag", ""))


def train_regressor(cl, train_loader, val_loader, args):
    """Treina um regressor novo (mesma arquitetura da simulação FL) e devolve o best_model."""
    model = get_model(device=args.device, model=args.model_name, input_dim=cl.input_dim,
                      out_dim=cl.output_dim, lags=args.num_lags)
    best_model, _, _ = cl.train(train_loader=train_loader, val_loader=val_loader, model=model,
                                epochs=args.r_epochs, optimizer=args.r_optimizer, lr=args.r_lr,
                                criterion=args.criterion, early_stopping=False, patience=args.patience,
                                device=args.device)
    return best_model


def evaluate_model(cl, model, loader):
    """Avalia o modelo no loader; devolve métricas escaladas e invertidas (via y_scaler)."""
    loss, mse, rmse, mae, mape, r2, nrmse, pinball, y_true, y_pred = cl.test(
        model, loader, nn.MSELoss(), device=cl.args.device)
    scaled = {"loss": float(loss), "MSE": float(mse), "RMSE": float(rmse), "MAE": float(mae),
              "MAPE": float(mape), "R2": float(r2), "NRMSE": float(nrmse), "pinball": float(pinball),
              "r": pearson(y_true.numpy(), y_pred.numpy())}
    y_true_inv, y_pred_inv = inverse_transform_test(y_true.numpy(), y_pred.numpy(),
                                                    cl.y_scaler, round_preds=False, dims=[0])
    imse, irmse, imae, imape, ir2, inrmse, ipinball = cl.accumulate_metrics(y_true_inv, y_pred_inv)
    # r ao lado do R²: R² <= r² sempre (r² é o melhor R² que uma correção afim da previsão daria),
    # então a distância entre os dois é o erro de nível/escala, e r baixo é erro de forma.
    inverted = {"MSE": float(imse), "RMSE": float(irmse), "MAE": float(imae), "MAPE": float(imape),
                "R2": float(ir2), "NRMSE": float(inrmse), "pinball": float(ipinball),
                "r": pearson(y_true_inv, y_pred_inv)}
    return scaled, inverted


def run_suffix(args):
    """Sufixo dos arquivos de saída (CSV e PNG), derivado da própria execução: `_opt` quando o
    gerador veio da HPO e `_h<dias>` quando há bloco reservado. Sem nenhum dos dois, vazio.

    Os dois mudam o gerador avaliado, então precisam separar os arquivos — senão uma execução
    sobrescreveria a outra. O latent_dim é acrescentado por quem monta o nome."""
    parts = []
    if getattr(args, "_gen_tag", "") == "-opt":
        parts.append("opt")
    if args.gen_holdout_days > 0:
        parts.append(f"h{args.gen_holdout_days}")
    return "".join(f"_{p}" for p in parts)


def generator_columns(args, n_synthetic):
    """Config EFETIVA do gerador avaliado, como colunas do CSV.

    Grava os valores que o treino de fato usou, não os brutos do argparse: os pesos de média vêm
    de `resolve_mean_wts` (o argparse guarda None quando a flag não é passada, e o default da
    referência só é aplicado na resolução) e `n_synthetic` é o nº de janelas efetivamente
    amostradas (None no argparse significa "tantas quanto as reais do split"). Os hiperparâmetros
    de otimização entram porque a HPO (`--optimize`) os sobrepõe — sem eles, um CSV `_opt` não
    diria com que gerador foi obtido."""
    mean_time_wt, mean_feat_wt = resolve_mean_wts(args)
    return {"gen_holdout_days": args.gen_holdout_days,
            "latent_dim": args.latent_dim, "n_synthetic": n_synthetic,
            "timevae_epochs": args.timevae_epochs, "batch_size": args.batch_size,
            "hidden_dims": str(args.hidden_dims),
            "gen_lr": args.gen_lr, "beta": args.beta, "kl_anneal_frac": args.kl_anneal_frac,
            "reconstruction_wt": args.reconstruction_wt, "channel_wt": args.channel_wt,
            "mean_time_wt": mean_time_wt, "mean_feat_wt": mean_feat_wt,
            "var_wt": args.var_wt, "grad_wt": args.grad_wt,
            "gen_channels": ",".join(args.gen_channels) if args.gen_channels else None,
            "cond_dim": args.cond_dim if args.gen_channels else None,
            # Fixos (GENERATOR_FIXED): constantes hoje, mas fazem parte da config do checkpoint.
            "trend_poly": args.trend_poly, "custom_seas": args.custom_seas,
            "use_residual_conn": args.use_residual_conn,
            "align_to_day": args.align_to_day, "window_stride": args.window_stride,
            "gen_val_shuffle": args.gen_val_shuffle}


def save_results(args, mode, model_cls, scaled, inverted, runtime_mins=None, n_synthetic=None):
    outdir = f'etc/TimeVAE/{args.loc}/results/{model_cls}'
    mkdir_if_not_exists(outdir)
    row = {"client": args.filter_bs, "mode": mode, "seed": args.seed, "model": model_cls,
           "r_epochs": args.r_epochs, "r_batch_size": args.r_batch_size}
    gen_cols = generator_columns(args, n_synthetic)
    if mode == "BASELINE":
        # Nenhum gerador foi treinado: preencher a config dele faria a linha parecer uma execução
        # com gerador que não aconteceu. Todas as colunas do gerador ficam vazias, inclusive as fixas.
        gen_cols = dict.fromkeys(gen_cols)
    row.update(gen_cols)
    row.update({f"scaled_{k}": v for k, v in scaled.items()})
    row.update({f"inv_{k}": v for k, v in inverted.items()})
    if runtime_mins is not None:
        row["runtime_mins"] = runtime_mins
    if mode == "BASELINE":
        path = f'{outdir}/{args.filter_bs}_BASELINE_metrics.csv'
    else:
        path = f'{outdir}/{args.filter_bs}_{mode}{run_suffix(args)}_metrics_ld{args.latent_dim}.csv'
    pd.DataFrame([row]).to_csv(path, index=False)
    log(INFO, f"[{mode}] metrics saved to {path}")
    log(INFO, f"[{mode}] scaled={scaled}")
    log(INFO, f"[{mode}] inverted={inverted}")


def run_tstr(cl, args):
    start_time = time.time()
    log(INFO, "===== TSTR: train synthetic, test real =====")
    X_syn, y_syn = cl.sample_synthetic(n=args.n_synthetic, latent_dim=args.latent_dim,
                                       epochs=args.timevae_epochs, split="train", **gen_kwargs(args, cl))
    n = len(X_syn)
    n_val = max(1, int(0.2 * n))
    perm = T.randperm(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    tr_loader = make_loader(X_syn[tr_idx], y_syn[tr_idx], args.r_batch_size, True, args.num_workers)
    val_loader = make_loader(X_syn[val_idx], y_syn[val_idx], args.r_batch_size, False, args.num_workers)

    model = train_regressor(cl, tr_loader, val_loader, args)

    test_ds = LocalFileDataset(client_id=args.filter_bs, _type="test", data_path=args.test_path)
    test_loader = DataLoader(test_ds, batch_size=args.r_batch_size, shuffle=False, num_workers=args.num_workers)
    scaled, inverted = evaluate_model(cl, model, test_loader)
    runtime_mins = (time.time() - start_time) / 60.0
    save_results(args, "TSTR", type(model).__name__, scaled, inverted, runtime_mins=runtime_mins,
                 n_synthetic=len(X_syn))


def run_trts(cl, args):
    start_time = time.time()
    log(INFO, "===== TRTS: train real, test synthetic =====")
    real_tr = DataLoader(cl.train_dataset, batch_size=args.r_batch_size, shuffle=True, num_workers=args.num_workers)
    real_val = DataLoader(cl.val_dataset, batch_size=args.r_batch_size, shuffle=False, num_workers=args.num_workers)
    model = train_regressor(cl, real_tr, real_val, args)

    X_syn, y_syn = cl.sample_synthetic(n=args.n_synthetic, latent_dim=args.latent_dim,
                                       epochs=args.timevae_epochs, split="test", **gen_kwargs(args, cl))
    syn_loader = make_loader(X_syn, y_syn, args.r_batch_size, False, args.num_workers)
    scaled, inverted = evaluate_model(cl, model, syn_loader)
    runtime_mins = (time.time() - start_time) / 60.0
    save_results(args, "TRTS", type(model).__name__, scaled, inverted, runtime_mins=runtime_mins,
                 n_synthetic=len(X_syn))


def run_baseline(cl, args):
    start_time = time.time()
    log(INFO, "===== BASELINE: train real, test real =====")
    real_tr = DataLoader(cl.train_dataset, batch_size=args.r_batch_size, shuffle=True, num_workers=args.num_workers)
    real_val = DataLoader(cl.val_dataset, batch_size=args.r_batch_size, shuffle=False, num_workers=args.num_workers)
    model = train_regressor(cl, real_tr, real_val, args)
    test_ds = LocalFileDataset(client_id=args.filter_bs, _type="test", data_path=args.test_path)
    test_loader = DataLoader(test_ds, batch_size=args.r_batch_size, shuffle=False, num_workers=args.num_workers)
    scaled, inverted = evaluate_model(cl, model, test_loader)
    runtime_mins = (time.time() - start_time) / 60.0
    save_results(args, "BASELINE", type(model).__name__, scaled, inverted, runtime_mins=runtime_mins)


def run_plots(cl, args, splits):
    """Gera os gráficos de diagnóstico do gerador para cada split avaliado.

    O gerador vem do cache (a avaliação acabou de treiná-lo com os mesmos hiperparâmetros, logo
    o mesmo `-config.json`). Para cada split: t-SNE e PCA no canal do consumo e na média dos
    canais (a forma da referência), mais os painéis de curva/distribuição/perfil/janelas."""
    from src.utils.graphs import plot_generator_comparison, plot_pca, plot_tsne

    label = "otimizado" if getattr(args, "_gen_tag", "") == "-opt" else "gerador"
    if args.gen_holdout_days > 0:
        label += f" (holdout {args.gen_holdout_days}d)"
    # O latent_dim vai no nome (como no CSV) para rodadas com ld diferentes não se sobrescreverem.
    suffix = f'{run_suffix(args)}_ld{args.latent_dim}'
    plots_dir = f'etc/TimeVAE/{args.loc}/results/plots'
    for split in splits:
        gen = cl.train_generative_timevae(latent_dim=args.latent_dim, epochs=args.timevae_epochs,
                                          split=split, **gen_kwargs(args, cl))
        for channel in ("consumption", None):
            name = channel or "meanchannels"
            plot_tsne(cl, gen, args.latent_dim, split=split, label=f"{label} (prior)",
                      channel=channel, max_samples=args.tsne_max_samples, seed=args.seed,
                      out_path=f'{plots_dir}/{cl.cid}_tsne_{split}_{name}{suffix}.png')
            # Mesmos pontos do t-SNE (mesma amostragem e semente), projetados por PCA.
            plot_pca(cl, gen, args.latent_dim, split=split, label=f"{label} (prior)",
                     channel=channel, max_samples=args.tsne_max_samples, seed=args.seed,
                     out_path=f'{plots_dir}/{cl.cid}_pca_{split}_{name}{suffix}.png')
        # Painéis A-D comparando o gerador consigo mesmo não faz sentido; aqui o "A" é a
        # reconstrução e o "B" o prior do MESMO gerador, então passamos ele nos dois lugares.
        plot_generator_comparison(
            cl, gen, gen, args.latent_dim, args.latent_dim, split=split,
            label_a=label, label_b=label, seed=args.seed,
            title=f"Cliente {cl.cid} ({args.loc}) — {split.upper()} | {label} (ld{args.latent_dim})",
            out_path=f'{plots_dir}/{cl.cid}_generator_{split}{suffix}.png')


def run_latent(cl, args):
    """Extrai a assinatura latente do cliente com o gerador do split de TREINO e mede a qualidade
    do latente.

    O gerador vem do cache quando o TSTR acabou de treiná-lo (mesmo `-config.json`); em
    `--mode latent` ele é treinado se faltar. O latente é calculado sobre as mesmas janelas em que
    o gerador treinou (`build_generative_windows("train")`, que já exclui o holdout).

    Produtos:
      - `etc/TimeVAE/<loc>/latents/<cid>{run_suffix}_ld<d>.pkl`: assinaturas `fixed` e `weekly`,
        o `z_mean` por janela com a semana do calendário de cada uma (para reagregar sem retreinar)
        e a config do checkpoint; e, para o clustering à moda da referência, o `z_mean` das
        janelas do DIA DE TESTE (codificadas por este gerador de treino), `y_true`/`y_generated`
        do teste e `--latent_x_samples` janelas de treino reais/reconstruídas (`x_true`/`x_generated`);
      - `etc/TimeVAE/<loc>/results/latent/<cid>{run_suffix}_LATENT_metrics_ld<d>.csv`: dimensões
        ativas, KL, reconstrução do consumo dentro e fora da amostra e o efeito do z na saída —
        o alarme de colapso posterior, que não aparece nas métricas de reconstrução.

    Os dois ficam fora de `results/<Model>/` porque não dependem do regressor."""
    from src.utils.graphs import reconstruct_windows, to_kw

    start_time = time.time()
    log(INFO, "===== LATENT: assinatura latente do cliente =====")
    gen = cl.train_generative_timevae(latent_dim=args.latent_dim, epochs=args.timevae_epochs,
                                      split="train", **gen_kwargs(args, cl))
    W, cons = cl.build_generative_windows("train")
    z_mean, z_log_var = cl.generative_latents(gen, W)
    weeks = cl.calendar_week(W)
    fixed, weekly = cl.latent_signatures(z_mean, weeks, args.min_week_windows)

    # --- qualidade do latente ---------------------------------------------------------------
    kl = -0.5 * (1 + z_log_var - z_mean ** 2 - np.exp(z_log_var))      # (N, d)
    active = int((z_mean.var(axis=0) > 0.01).sum())

    def target_fit(windows):
        rec = reconstruct_windows(cl, gen, windows)
        real = to_kw(windows[:, args.num_lags, cons], cl.y_scaler)
        fit = to_kw(rec[:, args.num_lags, cons], cl.y_scaler)
        return float(np.mean((real - fit) ** 2)), pearson(real, fit)

    mse_in, r_in = target_fit(W)
    W_test, _ = cl.build_generative_windows("test")
    mse_out, r_out = target_fit(W_test)

    # Efeito do z: com o contexto exógeno FIXO, quanto a saída do consumo varia ao trocar o z.
    # Perto de 0 = o decoder ignora o latente (colapso) e a assinatura não carrega informação.
    n_ctx, n_z = min(200, len(W)), 20
    ctx = W[np.linspace(0, len(W) - 1, n_ctx).astype(int)]
    gen.eval()
    with T.no_grad():
        C = T.from_numpy(np.repeat(ctx, n_z, axis=0)).float().to(args.device)
        z = T.randn(len(C), args.latent_dim, device=args.device,
                    generator=T.Generator(device=args.device).manual_seed(args.seed))
        out = gen.assemble(C, gen.decoder(z, gen.condition(C))).cpu().numpy()
    cons_out = to_kw(out[:, :, cons], cl.y_scaler).reshape(n_ctx, n_z, -1)
    z_effect = float(cons_out.std(axis=1).mean() / to_kw(W[:, :, cons], cl.y_scaler).std())

    # --- produtos do clustering da referência (FederatedLearning-Consumption-Forecasting) ----
    # Lá, cada cliente era descrito pelo latente das janelas do DIA DE TESTE, codificadas pelo
    # gerador de treino; `y_true`/`y_generated` e `x_true`/`x_generated` alimentavam as figuras.
    # Aqui: z_mean (determinístico) no lugar do z amostrado; y no passo previsto (num_lags) das
    # janelas de 97 passos, em escala; x em janelas ESPAÇADAS ao longo do treino (a referência
    # pegava as primeiras, que com stride 1 são quase a mesma janela).
    test_z_mean, test_z_log_var = cl.generative_latents(gen, W_test)
    rec_test = reconstruct_windows(cl, gen, W_test)
    x_idx = np.unique(np.linspace(0, len(W) - 1, min(args.latent_x_samples, len(W))).astype(int))
    x_true = W[x_idx]
    x_generated = reconstruct_windows(cl, gen, x_true)

    # --- gravação ---------------------------------------------------------------------------
    suffix = f'{run_suffix(args)}_ld{args.latent_dim}'
    lat_dir = f'etc/TimeVAE/{args.loc}/latents'
    res_dir = f'etc/TimeVAE/{args.loc}/results/latent'
    mkdir_if_not_exists(lat_dir)
    mkdir_if_not_exists(res_dir)
    payload = {"client": str(args.filter_bs), "loc": args.loc, "latent_dim": args.latent_dim,
               "seed": args.seed, "config": gen.gen_config, "ckpt": gen.ckpt_path,
               "fixed": fixed, "weekly": weekly,
               "z_mean": z_mean.astype(np.float32), "week_of_year": weeks,
               "min_week_windows": args.min_week_windows,
               # Dia de teste, na ordem temporal das janelas (assinatura `test_curve` da referência).
               "test_z_mean": test_z_mean.astype(np.float32),
               "test_z_log_var": test_z_log_var.astype(np.float32),
               "test_week_of_year": cl.calendar_week(W_test),
               "y_true": W_test[:, args.num_lags, cons].astype(np.float32),
               "y_generated": rec_test[:, args.num_lags, cons].astype(np.float32),
               # Janelas de treino reais e reconstruídas (figuras PCA/t-SNE real × gerado).
               "x_idx": x_idx, "x_true": x_true.astype(np.float32),
               "x_generated": x_generated.astype(np.float32),
               "cons_idx": int(cons), "num_lags": int(args.num_lags),
               "y_scaler": cl.y_scaler}
    pkl_path = f'{lat_dir}/{args.filter_bs}{suffix}.pkl'
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)

    row = {"client": args.filter_bs, "seed": args.seed, "latent_dim": args.latent_dim,
           "gen_holdout_days": args.gen_holdout_days, "n_windows": len(W),
           "n_weeks": len(weekly), "first_week": min(weeks), "last_week": max(weeks),
           "active_units": active, "kl_total": float(kl.sum(axis=1).mean()),
           "kl_max_dim": float(kl.mean(axis=0).max()),
           "zmean_std": float(z_mean.std(axis=0).mean()),
           "fixed_norm_over_std": float(np.linalg.norm(fixed) / z_mean.std(axis=0).mean()),
           "recon_train_MSE_kW2": mse_in, "recon_train_r": r_in,
           "recon_test_MSE_kW2": mse_out, "recon_test_r": r_out,
           "z_effect": z_effect, "runtime_mins": (time.time() - start_time) / 60.0}
    csv_path = f'{res_dir}/{args.filter_bs}{run_suffix(args)}_LATENT_metrics_ld{args.latent_dim}.csv'
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    log(INFO, f"[LATENT] {len(weekly)} semanas, {active}/{args.latent_dim} dimensões ativas, "
              f"KL {row['kl_total']:.2f}, recon r {r_in:.3f} (treino) / {r_out:.3f} (teste), "
              f"efeito do z {z_effect:.1%}")
    log(INFO, f"[LATENT] assinatura em {pkl_path}; qualidade em {csv_path}")


def log_device(args, phase):
    """Registra em que dispositivo a fase roda. Fica aqui (e não no parse_args) porque o nome da
    GPU exige criar um contexto CUDA, o que só convém no processo que de fato vai usá-la."""
    if str(args.device).startswith("cuda"):
        idx = T.device(args.device).index or 0
        log(INFO, f"[{phase}] dispositivo: {args.device} ({T.cuda.get_device_name(idx)}), "
                  f"torch {T.__version__}, CUDA {T.version.cuda}")
    else:
        log(INFO, f"[{phase}] dispositivo: CPU (--allow_cpu) — o treino será muito mais lento")


def run_phase_body(cl, args, phase, splits=None):
    """Executa uma fase da avaliação no processo atual.

    Ponto ÚNICO de despacho de fases: o caminho isolado não reimplementa este `if` — o
    `_timevae_phase_wrapper` do ProcessExecutor chama exatamente esta função dentro do subprocesso,
    de modo que inline e isolado não podem divergir."""
    log_device(args, phase)
    if phase == "optimize":
        return cl.optimize_generative_timevae(
            split="train", n_trials=args.n_trials, hpo_epochs=args.hpo_epochs,
            hpo_r_epochs=args.hpo_r_epochs, hpo_n_synthetic=args.hpo_n_synthetic,
            model_name=args.model_name, full_epochs=args.timevae_epochs, seed=args.seed)
    if phase == "TSTR":
        return run_tstr(cl, args)
    if phase == "TRTS":
        return run_trts(cl, args)
    if phase == "baseline":
        return run_baseline(cl, args)
    if phase == "plots":
        return run_plots(cl, args, splits)
    if phase == "latent":
        return run_latent(cl, args)
    raise ValueError(f"Fase desconhecida: {phase}")


def dispatch(args, phase, cl=None, splits=None):
    """Roda a fase inline ou sob arbitragem de GPU, conforme `--gpu_slots`.

    Com `--gpu_slots >= 1` a fase vai para um subprocesso 'spawn' segurado por um `GPULock`: só
    `gpu_slots` execuções tocam a GPU ao mesmo tempo e a memória CUDA volta ao sistema quando o
    subprocesso sai — o mesmo arranjo que os clientes da simulação FL usam (app-client.py)."""
    if args.gpu_slots <= 0:
        return run_phase_body(cl, args, phase, splits)
    with GPULock(client_id=args.filter_bs, slots=args.gpu_slots, lock_dir=args.lock_dir):
        log(INFO, f"[{args.filter_bs}] running phase '{phase}' in an isolated subprocess")
        return ProcessExecutor.run_timevae_phase(args, phase, splits)


def build_parser():
    """O parser do CLI, separado de `main()` para poder ser reusado.

    Scripts de diagnóstico precisam reconstruir exatamente o mesmo `args` de uma execução (o hash
    de configuração do checkpoint depende dele) sem rodar a avaliação inteira."""
    parser = ArgumentParser()
    # Data / client
    parser.add_argument("--loc", type=str, default="austin", help="[austin, california, newyork, puertorico]")
    parser.add_argument("--filter_bs", default=661)
    parser.add_argument("--data_path", type=str, default="dataset/pecanstreet/15min/austin/train/")
    parser.add_argument("--test_path", type=str, default="dataset/pecanstreet/15min/austin/test/")
    parser.add_argument("--num_lags", type=int, default=96)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", type=str, default="both",
                        choices=["TSTR", "TRTS", "both", "baseline", "latent"],
                        help="'latent' só extrai a assinatura latente (treina o gerador se faltar, "
                             "sem regressor); TSTR/both também a extraem, salvo --no_latents.")
    parser.add_argument("--log_every", type=int, default=None,
                        help="Intervalo (em épocas) das linhas de andamento do treino do TimeVAE. "
                             "Default: ~25 linhas por treino. A barra tqdm só aparece em terminal "
                             "interativo; fora dele (docker logs) valem estas linhas.")

    # Arbitragem da GPU entre execuções concorrentes (mesmo mecanismo dos clientes da simulação FL)
    parser.add_argument("--gpu_slots", type=int, default=0,
                        help="Nº de execuções que podem tocar a GPU ao mesmo tempo. 0 (default) = "
                             "sem arbitragem: tudo roda inline neste processo, como sempre. >= 1 "
                             "faz cada fase (HPO/TSTR/TRTS/baseline/plots) rodar num subprocesso "
                             "isolado sob GPULock, liberando a memória CUDA entre fases.")
    parser.add_argument("--allow_cpu", action="store_true", default=False,
                        help="Permite rodar sem CUDA. Sem esta flag, a ausência de GPU aborta a "
                             "execução: no contêiner ela quase sempre é falha do runtime nvidia ou "
                             "do driver, e o treino seguiria em silêncio, ordens de grandeza mais lento.")
    parser.add_argument("--lock_dir", type=str, default="/app/lock_dir",
                        help="Diretório dos arquivos de lock do GPULock. O default é o caminho do "
                             "Docker; para rodar fora do contêiner aponte para um diretório "
                             "gravável (ex.: ./lock_dir).")

    # Regressor
    parser.add_argument("--model_name", type=str, default="lstm", help="[rnn, lstm, gru, cnn]")
    parser.add_argument("--criterion", type=str, default="mse")
    parser.add_argument("--r_epochs", type=int, default=10)
    parser.add_argument("--r_lr", type=float, default=1e-3)
    parser.add_argument("--r_optimizer", type=str, default="adamw")
    parser.add_argument("--r_batch_size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=50)

    # Generative TimeVAE
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--timevae_epochs", type=int, default=50)
    parser.add_argument("--n_synthetic", type=int, default=None,
                        help="Nº de janelas sintéticas amostradas do prior (default = nº de janelas reais do split).")
    # Os eixos que já não variam deixaram de ser flags e estão fixos em GENERATOR_FIXED; os que
    # restam abaixo são hiperparâmetros do gerador (e a HPO sobrepõe vários deles).
    parser.add_argument("--batch_size", type=int, default=16, help="Batch do treino do gerador (VAE).")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[50, 100, 200],
                        help="Filtros do encoder/decoder. O default da referência é 50 100 200.")
    parser.add_argument("--reconstruction_wt", type=float, default=3.0)
    # Geração condicional
    parser.add_argument("--gen_channels", type=str,
                        default="consumption,generation,leg1v,leg2v,prev_consumption,consumption_change",
                        help="Nomes de canais (separados por vírgula) que o gerador MODELA; os demais "
                             "(clima, calendário) passam a CONDICIONAR o decoder e são copiados de uma "
                             "janela real na amostragem. Precisa incluir 'consumption'. O default são os "
                             "6 canais endógenos do medidor — os únicos que faz sentido gerar. O gerador "
                             "incondicional foi aposentado: 'none' é recusado.")
    parser.add_argument("--cond_dim", type=int, default=32,
                        help="Dimensão do embedding do contexto exógeno (só com --gen_channels).")
    parser.add_argument("--gen_holdout_days", type=int, default=0,
                        help="Reserva os últimos N dias da série (train+val) para avaliar o gerador "
                             "fora da amostra: são excluídos do treino, junto de um colchão de "
                             "seq_len-1 janelas para que nenhuma janela de treino os invada. 0 = "
                             "desligado (configuração operacional: treina em tudo).")
    # Hiperparâmetros de treino do gerador (usados quando NÃO se otimiza; a HPO os sobrepõe)
    parser.add_argument("--gen_lr", type=float, default=1e-3, help="lr do AdamW no treino do gerador.")
    parser.add_argument("--beta", type=float, default=1.0, help="Peso final do KL (β-VAE).")
    parser.add_argument("--kl_anneal_frac", type=float, default=0.0,
                        help="Fração das épocas para subir o KL de 0 a beta (annealing). 0 = desligado.")
    # Forma da loss de reconstrução (melhoria estrutural contra a suavização/perda de picos).
    # Omitidos, valem os defaults da referência (mean_time_wt=0, mean_feat_wt=1).
    parser.add_argument("--mean_time_wt", type=float, default=None,
                        help="Casamento da média sobre o TEMPO por feature. A referência deixa este "
                             "termo desligado: uma reconstrução achatada no nível certo o satisfaz.")
    parser.add_argument("--mean_feat_wt", type=float, default=None,
                        help="Casamento da média sobre as FEATURES a cada instante (ativo na referência).")
    parser.add_argument("--var_wt", type=float, default=0.0, help="Peso do casamento de VARIÂNCIA temporal.")
    parser.add_argument("--grad_wt", type=float, default=0.0, help="Peso do casamento do GRADIENTE temporal (picos).")
    parser.add_argument("--channel_wt", type=str, default="consumption=20,generation=5",
                        help="Pesos por canal na loss, 'nome=peso' separados por vírgula; os demais "
                             "ficam em 1.0. Com a soma uniforme sobre os 44 canais o consumo fica com "
                             "~1%% da loss, daí o default. A loss uniforme foi aposentada: 'none' é "
                             "recusado.")

    # Otimização de hiperparâmetros (Optuna) do gerador
    parser.add_argument("--optimize", action="store_true",
                        help="Roda HPO (Optuna) do gerador no split de treino antes de avaliar.")
    parser.add_argument("--n_trials", type=int, default=15)
    parser.add_argument("--hpo_epochs", type=int, default=40, help="Épocas do VAE por trial da HPO.")
    parser.add_argument("--hpo_r_epochs", type=int, default=8, help="Épocas do regressor por trial (objetivo TSTR).")
    parser.add_argument("--hpo_n_synthetic", type=int, default=5000, help="Amostras sintéticas por trial da HPO.")

    # Assinatura latente (fase `latent`)
    parser.add_argument("--no_latents", dest="latents", action="store_false", default=True,
                        help="Não extrai a assinatura latente depois do TSTR.")
    parser.add_argument("--min_week_windows", type=int, default=336,
                        help="Mínimo de janelas para uma semana do calendário entrar na assinatura "
                             "semanal (336 = meia semana a 15 min); semanas parciais ficam de fora.")
    parser.add_argument("--latent_x_samples", type=int, default=100,
                        help="Janelas de treino (espaçadas) gravadas reais e reconstruídas no .pkl "
                             "da fase latent, para as figuras PCA/t-SNE real × gerado do clustering "
                             "(100 = o max_samples da referência).")

    # Diagnóstico
    parser.add_argument("--plots", action="store_true",
                        help="Gera t-SNE e PCA (real vs prior) e os painéis do gerador em "
                             "etc/TimeVAE/<loc>/results/plots/ ao fim da avaliação.")
    parser.add_argument("--tsne_max_samples", type=int, default=1000,
                        help="Nº máximo de janelas por grupo no t-SNE e no PCA (os dois usam os "
                             "mesmos pontos; o custo do t-SNE é O(n²)).")
    return parser


# Eixos do gerador que têm valor fixo. Deixaram de ser flags, mas
# continuam como ATRIBUTOS de `args` porque o `ClientLearning` os lê (e o mesmo código serve ao VAE
# de seleção, que ainda os expõe). Eles entram no `-config.json` do checkpoint, então mudar
# qualquer um faz todo gerador em cache ser retreinado.
GENERATOR_FIXED = {
    "trend_poly": 0,             # sem camada de tendência
    "custom_seas": None,         # sem camada sazonal
    "use_residual_conn": True,   # sem ela o decoder emite uma constante por canal
    "window_stride": 1,          # todas as janelas costuradas
    "align_to_day": False,
    "gen_val_shuffle": True,     # validação do gerador embaralhada (como na referência)
    "mean_axis_wt": None,        # peso legado; os dois termos de média vêm de --mean_*_wt
    "allow_legacy_ckpt": False,  # checkpoints de antes do hash não são aceitos
}


def parse_args(argv=None):
    """Parseia e aplica as derivações que `main()` faz antes de tocar em qualquer modelo."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for attr in ("channel_wt", "gen_channels"):
        if is_disabled(getattr(args, attr)):
            parser.error(f"--{attr} '{getattr(args, attr)}' desligaria a geração condicional com "
                         f"peso por canal, a única configuração suportada; para reproduzir as "
                         f"variantes antigas, use um commit anterior (ver CLAUDE.md).")
    for attr, value in GENERATOR_FIXED.items():
        setattr(args, attr, value)
    # Só is_available() aqui (não cria contexto CUDA): com --gpu_slots o processo pai fica vivo
    # esperando o lock, e um contexto aberto nele seguraria memória da GPU o tempo todo.
    if not T.cuda.is_available() and not args.allow_cpu:
        parser.error(
            f"CUDA indisponível (torch {T.__version__}, compilado para CUDA {T.version.cuda}). "
            "No contêiner, confira `runtime: nvidia`/nvidia-container-toolkit e se o driver do host "
            "suporta essa versão do CUDA (`nvidia-smi`). Para rodar na CPU de propósito, passe --allow_cpu.")
    args.device = "cuda:0" if T.cuda.is_available() else "cpu"
    # `ClientLearning` lê o atributo `custom_seats` (grafia histórica), parseado da string 'NxL'.
    args.custom_seats = parse_custom_seas(args.custom_seas)
    args.gen_channels = [c.strip() for c in args.gen_channels.split(",") if c.strip()]
    return args


def main():
    args = parse_args()
    seed_all(args.seed)
    log(INFO, f"eval_timevae args: {args}")

    start = time.time()

    # Com arbitragem de GPU quem constrói o ClientLearning é o subprocesso de cada fase; carregar
    # os .npy aqui só seguraria memória enquanto se espera a vaga.
    cl = ClientLearning(args=args, cid=args.filter_bs, seed=args.seed) if args.gpu_slots <= 0 else None

    if args.optimize:
        log(INFO, "===== Optuna HPO do gerador (split=train) =====")
        best, best_val = dispatch(args, "optimize", cl)
        # Aplica os melhores hiperparâmetros e usa o gerador otimizado ('-opt') na avaliação.
        args.latent_dim = best["latent_dim"]
        args.gen_lr = best["lr"]
        args.beta = best["beta"]
        args.kl_anneal_frac = best["kl_anneal_frac"]
        args.reconstruction_wt = best["reconstruction_wt"]
        args.mean_time_wt = best["mean_time_wt"]
        args.mean_feat_wt = best["mean_feat_wt"]
        args.var_wt = best["var_wt"]
        args.grad_wt = best["grad_wt"]
        args.channel_wt = f"consumption={best['cons_wt']}"
        args._gen_tag = "-opt"
        log(INFO, f"HPO best (real-val MSE {best_val:.6f}): {best}")

    splits = []
    if args.mode in ("TSTR", "both"):
        dispatch(args, "TSTR", cl)
        splits.append("train")
    if args.mode in ("TRTS", "both"):
        dispatch(args, "TRTS", cl)
        splits.append("test")
    if args.mode == "baseline":
        dispatch(args, "baseline", cl)
    if args.mode == "latent" or (args.latents and args.mode in ("TSTR", "both")):
        dispatch(args, "latent", cl)

    if args.plots and splits:
        log(INFO, "===== Gráficos de diagnóstico =====")
        dispatch(args, "plots", cl, splits=splits)

    log(INFO, f"eval_timevae finished in {(time.time() - start) / 60:.2f} min")


if __name__ == "__main__":
    main()
