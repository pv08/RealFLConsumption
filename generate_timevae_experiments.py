"""Gera o docker-compose da avaliação generativa do TimeVAE: um serviço por cliente.

Cada serviço é uma execução de `eval_timevae.py` para um cliente. Todos os clientes sobem juntos
e a GPU é arbitrada pelo `GPULock` (`--gpu_slots`), exatamente como os clientes da simulação
FL — ver `generate_simulation.py`, que este módulo espelha.

    python generate_timevae_experiments.py --loc austin --gpu_slots 3
    docker compose -f docker-compose.timevae.austin.lstm.yml up --build

Sem `--filter_bs` o compose cobre TODOS os clientes da localidade
(`get_available_clients_location`).

O gerador é sempre o mesmo (CVAE: gera os 6 canais endógenos, condicionado em
clima/calendário; peso por canal; hidden [50,100,200], batch 16) — o vencedor da investigação
contra o repositório de referência. As variantes anteriores estão no histórico do git.

Além das avaliações, cada cliente extrai a sua assinatura latente com o mesmo gerador (fase
`latent` do eval_timevae.py). O clustering dos clientes fica FORA deste fluxo: as assinaturas em
etc/TimeVAE/<loc>/latents/ são o insumo de src/base/latent_clustering.py.

`--mode baseline` treina no real e testa no real, sem gerador (e sem assinatura).

`--latent_dim` aceita uma lista (`--latent_dim 2 8 16 32 64 96`): continua um contêiner por
cliente, que roda os ld em sequência. `--mode latent` só (re)extrai as assinaturas, treinando o
gerador apenas se ele faltar no cache — depois, `python cluster_latents.py --loc <loc>`.
"""
import shlex

import yaml
from argparse import ArgumentParser
from logging import INFO

from src.utils.functions import get_available_clients_location, mkdir_if_not_exists
from src.utils.logger import log

CHANNEL_WT = "consumption=20,generation=5"
# Canais endógenos do medidor: os únicos que faz sentido GERAR. Os outros 38 (30 de clima, 8 de
# calendário) são exógenos ou determinísticos e entram como condicionamento.
ENDOGENOUS = "consumption,generation,leg1v,leg2v,prev_consumption,consumption_change"

# As flags do gerador ficam EXPLÍCITAS em vez de herdadas dos defaults do eval_timevae.py: este
# arquivo é o registro do que foi rodado, e herdar faria a configuração mudar em silêncio sempre
# que um default mudasse.
GENERATOR_FLAGS = ["--channel_wt", CHANNEL_WT,
            "--hidden_dims", "50", "100", "200", "--batch_size", "16",
            "--gen_channels", ENDOGENOUS, "--cond_dim", "32"]
GENERATOR_DESC = ("Gerador condicional: modela os 6 canais endógenos, condicionado em clima/calendário "
           "(que vêm de janelas reais), com peso por canal e a arquitetura da referência.")
BASELINE_DESC = "BASELINE: treino centralizado local do cliente (real -> real); nenhum gerador é treinado."


def output_names(args):
    """Nomes dos arquivos que cada cliente vai gerar (só para o cabeçalho do compose). Espelha
    `eval_timevae.save_results`/`run_suffix`."""
    if args.mode == "baseline":
        return ["etc/TimeVAE/<loc>/results/<Model>/<cid>_BASELINE_metrics.csv"]
    h = f"_h{args.gen_holdout_days}" if args.gen_holdout_days > 0 else ""
    names = [f"etc/TimeVAE/<loc>/results/<Model>/<cid>_<TSTR|TRTS>{h}_metrics_ld<d>.csv"]
    if args.plots:
        names.append(f"etc/TimeVAE/<loc>/results/plots/<cid>_<tsne|pca>_*{h}_ld<d>.png")
    if args.latents:
        names += [f"etc/TimeVAE/<loc>/latents/<cid>{h}_ld<d>.pkl  (assinatura fixa/semanal + z_mean por janela)",
                  f"etc/TimeVAE/<loc>/results/latent/<cid>{h}_LATENT_metrics_ld<d>.csv"]
    return names


def build_service(cid, args, build=False):
    """`build=True` só no primeiro serviço: os demais apenas referenciam a imagem. Se todos
    tivessem `build:`, o `up --build` abriria um alvo de build por cliente e cada um extrairia a
    camada de ~7 GB do pip em paralelo no snapshotter do containerd (o compartilhamento de camadas
    só vale depois de extraídas) — 25 cópias simultâneas esgotam o disco ("no space left on
    device"). É o mesmo arranjo do generate_simulation.py (só o fl-server tem `build:`)."""
    if args.mode == "baseline":
        # Sem gerador: as flags dele não mudam nada e só poluiriam as colunas do CSV.
        command = []
    else:
        # Um --batch_size do usuário SUBSTITUI o 16 fixo (em vez de ser acrescentado depois dele).
        command = list(GENERATOR_FLAGS)
        if args.batch_size:
            command[command.index("--batch_size") + 1] = str(args.batch_size)
    argv = [
        "python", "eval_timevae.py",
        "--loc", args.loc,
        "--filter_bs", str(cid),
        "--model_name", args.model_name,
        "--data_path", f"dataset/pecanstreet/15min/{args.loc}/train/",
        "--test_path", f"dataset/pecanstreet/15min/{args.loc}/test/",
        "--mode", args.mode,
        "--timevae_epochs", str(args.timevae_epochs),
        "--r_epochs", str(args.r_epochs),
        "--seed", str(args.seed),
        "--gpu_slots", str(args.gpu_slots),
    ] + (["--r_batch_size", str(args.r_batch_size)] if args.r_batch_size else []) \
      + (["--gen_holdout_days", str(args.gen_holdout_days)] if args.gen_holdout_days > 0 else []) \
      + (["--plots"] if args.plots else []) \
      + (["--min_week_windows", str(args.min_week_windows),
          "--latent_x_samples", str(args.latent_x_samples)] if args.latents else ["--no_latents"])
    dims = args.latent_dim or []
    if len(dims) <= 1:
        entrypoint = argv + [a for d in dims for a in ("--latent_dim", str(d))]
    else:
        # Vários ld: o MESMO contêiner do cliente roda um ld depois do outro. Um contêiner por
        # (cliente, ld) daria 25 × 6 = 150 contêineres carregando dados ao mesmo tempo antes do
        # GPULock; em sequência são 25, e o lock continua limitando a GPU. Um ld que falha não
        # interrompe os seguintes, mas o contêiner sai com 1 (o run_all_timevae.sh o lista).
        cmd = " ".join(shlex.quote(a) for a in argv + command)
        loop = " ".join(str(d) for d in dims)
        # `$$`: o Compose interpola `$var` com o ambiente do HOST ao ler o YAML (sem a variável,
        # `$ld` virava "" e o eval_timevae.py recebia `--latent_dim ""`); `$$` chega ao sh como `$`.
        entrypoint = ["sh", "-c", f'rc=0; for ld in {loop}; do echo "[{cid}] latent_dim $$ld"; '
                                  f'{cmd} --latent_dim "$$ld" || rc=1; done; exit $$rc']
        command = []
    service = {
        "image": "timevae-eval-img",
        # Sem o modelo no nome, como os fl_client_<cid> da simulação: o compose de outro modelo
        # RECRIA o contêiner do cliente em vez de deixar mais 25 parados a cada modelo varrido.
        "container_name": f"timevae-{args.loc}-{cid}",
        "runtime": "nvidia",
        # ./lock_dir é o MESMO diretório do host em todos os serviços: é isso que faz o flock do
        # GPULock valer entre contêineres (mesmo bind que generate_simulation.py usa).
        "volumes": ["./etc:/app/etc", "./lock_dir:/app/lock_dir", "./dataset:/app/dataset:ro"],
        "environment": [
            "NVIDIA_VISIBLE_DEVICES=all",
            # Redundante com o ENV da imagem, mas explícito: sem isto o backward aborta em CUDA.
            "CUBLAS_WORKSPACE_CONFIG=:4096:8",
            "PYTORCH_ALLOC_CONF=expandable_segments:True",
            "OMP_NUM_THREADS=1",
            "MALLOC_ARENA_MAX=2",
        ],
        "deploy": {"resources": {"reservations": {
            "devices": [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]}}},
        "shm_size": "1gb",
        "restart": "no",
        "entrypoint": entrypoint,
        "command": command,
    }
    if build:
        service = {"build": {"context": ".", "dockerfile": "Dockerfile.timevae"}, **service}
    return service


def main():
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loc", type=str, default="austin")
    parser.add_argument("--filter_bs", type=int, nargs="+", default=None,
                        help="Clientes a avaliar. Omitido = todos os da localidade "
                             "(get_available_clients_location).")
    parser.add_argument("--gpu_slots", type=int, default=1,
                        help="Quantas execuções podem treinar na GPU ao mesmo tempo. Vai para o "
                             "--gpu_slots de cada eval_timevae.py, que arbitra via GPULock sobre "
                             "./lock_dir — o mesmo mecanismo dos clientes da simulação FL.")
    parser.add_argument("--model_name", type=str, default="lstm")
    parser.add_argument("--mode", type=str, default="both", choices=["both", "TSTR", "TRTS", "baseline", "latent"],
                        help="'baseline' treina no real e testa no real, sem gerador; 'latent' só "
                             "extrai a assinatura (gerador do cache, sem regressor) — use para "
                             "regravar os .pkl depois de mudar o que a fase latent grava; os "
                             "demais avaliam o gerador.")
    parser.add_argument("--timevae_epochs", type=int, default=200)
    parser.add_argument("--latent_dim", type=int, nargs="+", default=None,
                        help="Dimensão(ões) latente(s) do gerador. Omitido = default do "
                             "eval_timevae.py. Com vários (ex.: 2 8 16 32 64 96), cada contêiner "
                             "roda os ld em sequência para o seu cliente. Ignorado em --mode baseline.")
    parser.add_argument("--r_epochs", type=int, default=20)
    parser.add_argument("--r_batch_size", type=int, default=None,
                        help="Tamanho do lote do regressor. Se omitido, usa o default de eval_timevae.py.")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Tamanho do lote do gerador. Se informado, sobrepõe o 16 do default. "
                             "Ignorado em --mode baseline.")
    parser.add_argument("--gen_holdout_days", type=int, default=0,
                        help="Reserva os últimos N dias para avaliar o gerador fora da amostra "
                             "(excluídos do treino + colchão). Os arquivos de saída ganham sufixo '_h<N>'.")
    parser.add_argument("--plots", action="store_true", default=True)
    parser.add_argument("--no_plots", dest="plots", action="store_false",
                        help="Pula os gráficos (mais rápido; o t-SNE é O(n²)).")
    parser.add_argument("--no_latents", dest="latents", action="store_false", default=True,
                        help="Não extrai a assinatura latente.")
    parser.add_argument("--min_week_windows", type=int, default=336,
                        help="Mínimo de janelas para uma semana entrar na assinatura semanal.")
    parser.add_argument("--latent_x_samples", type=int, default=100,
                        help="Janelas de treino reais/reconstruídas gravadas no .pkl latente "
                             "(figuras PCA/t-SNE do clustering).")
    parser.add_argument("--out", type=str, default=None,
                        help="Default: docker-compose.timevae.<loc>.<modelo>.yml")
    args = parser.parse_args()

    if args.mode == "baseline" and args.latent_dim is not None:
        log(INFO, f"--latent_dim {args.latent_dim} ignorado: --mode baseline não treina gerador.")
        args.latent_dim = None
    if args.mode == "baseline":
        args.latents = False       # baseline não treina gerador: não há latente
    cids = args.filter_bs or get_available_clients_location(args.loc)
    if args.out is None:
        args.out = f"docker-compose.timevae.{args.loc}.{args.model_name}.yml"
    # O GPULock cria o diretório dentro do contêiner, mas o bind precisa existir no host antes do
    # `up`, senão o Docker o cria como root e o processo do contêiner não consegue escrever.
    mkdir_if_not_exists("lock_dir")

    services = {f"tv-{cid}": build_service(cid, args, build=(i == 0)) for i, cid in enumerate(cids)}

    header = (
        "# GERADO POR generate_timevae_experiments.py — NÃO EDITE À MÃO.\n"
        f"# Localidade: {args.loc} | modelo: {args.model_name} | clientes: {len(cids)} | "
        f"modo: {args.mode} | semente: {args.seed}"
        f"{'' if args.latent_dim is None else ' | latent_dim: ' + ' '.join(map(str, args.latent_dim))}\n"
        "#\n"
        "#   docker compose -f %s up --build\n"
        "#\n"
        f"# Os {len(cids)} clientes sobem em paralelo; quem divide a GPU de fato é o GPULock:\n"
        f"# no máximo {args.gpu_slots} execução(ões) treinando por vez (--gpu_slots), via flock em\n"
        "# ./lock_dir. Para um cliente só:\n"
        "#   docker compose -f %s up tv-<cid>\n"
        "#\n"
        "# Saídas por cliente:\n"
        % (args.out, args.out)
    )
    header += "".join(f"#   {name}\n" for name in output_names(args))
    header += f"#   {BASELINE_DESC if args.mode == 'baseline' else GENERATOR_DESC}\n"

    with open(args.out, "w") as f:
        f.write(header)
        yaml.dump({"services": services}, f, sort_keys=False, default_flow_style=False, width=1000)

    log(INFO, f"{len(services)} serviços (modo {args.mode}, semente {args.seed}) escritos em {args.out}")
    log(INFO, f"Concorrência na GPU: {args.gpu_slots} slot(s); {len(cids)} contêineres simultâneos")


if __name__ == "__main__":
    main()
