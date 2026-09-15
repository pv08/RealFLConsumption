"""Pre-treina o TimeVAE de SELECAO de UM cliente e despeja a assinatura latente.

Por que existe: na simulacao, as assinaturas sao calculadas no INITIAL_EVAL, e com
`--gpu_slots N` isso serializa o treino de ~25 VAEs em N vagas de GPU com o servidor parado
esperando o quorum de avaliacoes. Pre-treinando fora da simulacao, o INITIAL_EVAL vira apenas
um load de state dict.

O checkpoint gravado aqui e EXATAMENTE o que a simulacao encontra no cache, porque o nome
carrega um hash da configuracao (ver `ClientLearning._selection_vae_config`). A condicao e
obvia mas facil de errar: as flags do TimeVAE passadas aqui tem de ser as mesmas passadas aos
clientes na simulacao — `--latent_dim`, `--timevae_epochs`, `--timevae_batch_size`,
`--hidden_dims`, `--sel_channels`, `--cond_dim`, `--channel_wt`, os pesos da loss e `--seed`.
Divergiu qualquer uma, o hash muda e o cliente retreina do zero sem reclamar.

    python pretrain_selection_vae.py --loc austin --filter_bs 661 --gpu_slots 1 --lock_dir ./lock_dir

Alem do checkpoint, grava a assinatura em
`etc/TimeVAE/<loc>/latents/<cid>-<mode>-ld<d>-<hash8>.pkl`, que e o insumo do `eval_selection.py`.
"""
import os
import pickle
import time
from argparse import ArgumentParser
from logging import INFO

import torch as T

from src.client_learning import ClientLearning
from src.utils.functions import (is_disabled, mkdir_if_not_exists, parse_channel_weights,
                                 parse_custom_seas, resolve_mean_wts, seed_all)
from src.utils.gpu_lock import GPULock
from src.utils.logger import log
from src.utils.process_executor import ProcessExecutor


def build_parser():
    parser = ArgumentParser(description="Pre-treina o TimeVAE de selecao de um cliente.")
    parser.add_argument("--loc", type=str, default="austin",
                        help="[austin, california, newyork, puertorico]")
    parser.add_argument("--filter_bs", type=str, default="661", help="Id do cliente.")
    parser.add_argument("--data_path", type=str, default=None,
                        help="Default: dataset/pecanstreet/15min/<loc>/train/")
    parser.add_argument("--test_path", type=str, default=None,
                        help="Default: dataset/pecanstreet/15min/<loc>/test/")
    parser.add_argument("--num_lags", type=int, default=96)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", type=str, default="weekly", choices=["weekly", "fixed"],
                        help="Formato da assinatura. NAO entra no hash do checkpoint: os dois "
                             "modos compartilham o mesmo VAE e diferem so na agregacao do z_mean.")
    parser.add_argument("--force", action="store_true",
                        help="Regrava o .pkl da assinatura mesmo que ja exista (o checkpoint "
                             "continua vindo do cache, se a config bater).")

    # --- TimeVAE: TEM de espelhar as flags de app-client.py, senao o hash diverge -------------
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--timevae_epochs", type=int, default=200)
    parser.add_argument("--timevae_batch_size", type=int, default=16)
    parser.add_argument("--samples_per_week", type=int, default=672)
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Batch do regressor federado. Nao afeta o VAE de selecao (ver "
                             "--timevae_batch_size); esta aqui so para o Namespace ficar igual.")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--custom_seas", type=str, default=None)
    parser.add_argument("--trend_poly", type=int, default=0)
    parser.add_argument("--use_residual_conn", action="store_true", default=True,
                        help="Conexao residual convolucional do decoder. LIGADA por default: sem ela, e com --trend_poly 0 e sem --custom_seas, o decoder fica reduzido ao LevelModel, que emite uma CONSTANTE por canal repetida nos num_lags passos. A reconstrucao sai plana, e o latente so consegue codificar o nivel medio de cada canal — forma, picos e perfil diario ficam inalcancaveis. Use --no_residual_conn para reproduzir esse regime.")
    parser.add_argument("--no_residual_conn", action="store_false", dest="use_residual_conn",
                        help="Desliga a conexao residual (ver --use_residual_conn).")
    parser.add_argument("--reconstruction_wt", type=float, default=3.0)
    parser.add_argument("--channel_wt", type=str, default="consumption=20,generation=5")
    parser.add_argument("--sel_channels", type=str,
                        default="consumption,generation,leg1v,leg2v,prev_consumption,consumption_change")
    parser.add_argument("--cond_dim", type=int, default=32)
    parser.add_argument("--mean_time_wt", type=float, default=None)
    parser.add_argument("--mean_feat_wt", type=float, default=None)
    parser.add_argument("--mean_axis_wt", type=float, default=None)
    parser.add_argument("--var_wt", type=float, default=0.0)
    parser.add_argument("--grad_wt", type=float, default=0.0)
    parser.add_argument("--timevae_lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--kl_anneal_frac", type=float, default=0.0)
    parser.add_argument("--allow_legacy_ckpt", action="store_true")
    parser.add_argument("--log_every", type=int, default=None)

    # --- arbitragem de GPU, igual a do eval_timevae.py ---------------------------------------
    parser.add_argument("--gpu_slots", type=int, default=0,
                        help="0 = roda inline no processo atual, sem lock nem subprocesso. "
                             "N >= 1 = treina num subprocesso isolado segurando uma das N vagas "
                             "do GPULock, para varios clientes em paralelo sobre uma GPU so.")
    parser.add_argument("--lock_dir", type=str, default="/app/lock_dir")
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    args.device = "cuda:0" if T.cuda.is_available() else "cpu"
    args.data_path = args.data_path or f"dataset/pecanstreet/15min/{args.loc}/train/"
    args.test_path = args.test_path or f"dataset/pecanstreet/15min/{args.loc}/test/"
    args.custom_seats = parse_custom_seas(args.custom_seas)
    args.channel_wt = None if is_disabled(args.channel_wt) else args.channel_wt
    args.sel_channels = (None if is_disabled(args.sel_channels)
                         else [c.strip() for c in args.sel_channels.split(",") if c.strip()])
    return args


def signature_path(cl, args):
    """Nome do .pkl da assinatura, carregando o mesmo hash do checkpoint do VAE.

    Assim duas configuracoes diferentes nunca se sobrescrevem, e da para saber de qual VAE veio
    uma assinatura so pelo nome do arquivo."""
    _, gen_idx = cl._build_selection_vae(args.latent_dim)
    channel_wt = cl.build_channel_wt(parse_channel_weights(args.channel_wt), channels=gen_idx)
    mean_time_wt, mean_feat_wt = resolve_mean_wts(args)
    cfg = cl._selection_vae_config(args.latent_dim, args.timevae_epochs, gen_idx, channel_wt,
                                   args.timevae_lr, args.beta, args.kl_anneal_frac,
                                   args.reconstruction_wt, args.mean_axis_wt,
                                   mean_time_wt, mean_feat_wt, args.var_wt, args.grad_wt)
    h = cl._gen_config_hash(cfg)
    cond = "-cond" if gen_idx is not None else ""
    return (f'etc/TimeVAE/{args.loc}/latents/{cl.cid}{cond}-{args.mode}-ld{args.latent_dim}-{h}.pkl',
            cfg, h)


def main():
    args = parse_args()
    seed_all(args.seed)
    log(INFO, f"Pre-treino da assinatura de selecao: {args}")

    cl = ClientLearning(args=args, cid=args.filter_bs, seed=args.seed)
    out_path, cfg, cfg_hash = signature_path(cl, args)
    mkdir_if_not_exists(f'etc/TimeVAE/{args.loc}/latents/')

    if os.path.exists(out_path) and not args.force:
        log(INFO, f"{args.filter_bs}: assinatura ja existe em {out_path}. Nada a fazer (--force regrava).")
        return

    started = time.time()
    if args.gpu_slots <= 0:
        latent_space = cl.get_latent_space(args.latent_dim, args.timevae_epochs,
                                           mode=args.mode, samples_per_week=args.samples_per_week)
    else:
        # O pai segura a vaga durante TODA a vida do filho, entao a memoria CUDA ja voltou ao
        # sistema quando a vaga e liberada.
        del cl
        with GPULock(client_id=args.filter_bs, slots=args.gpu_slots, lock_dir=args.lock_dir):
            latent_space = ProcessExecutor.run_selection_pretrain(args, mode=args.mode)
        cl = ClientLearning(args=args, cid=args.filter_bs, seed=args.seed)
    elapsed = (time.time() - started) / 60.0

    payload = {"client": str(args.filter_bs), "loc": args.loc, "mode": args.mode,
               "latent_dim": args.latent_dim, "seed": args.seed, "config_hash": cfg_hash,
               "config": cfg, "runtime_mins": round(elapsed, 3), "latent_space": latent_space}
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)

    n_weeks = len(latent_space) if isinstance(latent_space, dict) else 1
    log(INFO, f"{args.filter_bs}: assinatura ({args.mode}, {n_weeks} janela(s)) salva em "
              f"{out_path} — {elapsed:.1f} min")


if __name__ == "__main__":
    main()
