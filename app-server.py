import selectors
import socket
import time
import traceback
import os
from datetime import timedelta
from typing import Optional
from logging import INFO, ERROR, WARNING
from src.comm import libserver
from src.base.selection_strategy import (RandomSelection, TimeVAE, TimeVAEWeeklyRepresentativeSelection,
                                         CommitteeSelection, CommitteeError, AllSelection,
                                         PerformanceSelection, PerformanceError)
from src.base.aggregation_strategy import Aggregator
from src.fl_manager import FLServerState
from src.utils.logger import log
from src.utils.functions import seed_all
from src.utils.notifier import send_webhook_notification
from argparse import ArgumentParser


sel = selectors.DefaultSelector()


def accept_wrapper(sock, fl_state):
    conn, addr = sock.accept()  # Should be ready to read
    log(INFO, f"Accepted connection from {addr}")
    conn.setblocking(False)
    message = libserver.Message(sel, conn, addr, fl_state)
    sel.register(conn, selectors.EVENT_READ, data=message)

def get_select_strategy(strategy: str="random", cluster_size: Optional[int]=None, seed: int=0,
                        rounds_per_week: int=10, distance_fn: Optional[str]=None,
                        n_bootstrap: int=50, legacy_stability: bool=False,
                        committee_file: Optional[str]=None):
    # Parametros comuns as duas estrategias baseadas em clustering do espaco latente.
    clustering_kwargs = dict(min_cluster_size=cluster_size, n_bootstrap=n_bootstrap,
                             distance_fn=distance_fn, legacy_stability=legacy_stability, seed=seed)
    if strategy == "random":
        return RandomSelection(seed=seed)
    elif strategy == "all":
        return AllSelection()
    elif strategy == "committee":
        return CommitteeSelection(committee_file=committee_file)
    elif strategy == "performance":
        return PerformanceSelection()
    elif strategy == "fixed-representativeness" and cluster_size is not None:
        return TimeVAE(**clustering_kwargs)
    elif strategy == "weekly-representativeness" and cluster_size is not None:
        return TimeVAEWeeklyRepresentativeSelection(rounds_per_week=rounds_per_week, **clustering_kwargs)
    else:
        raise KeyError(f"Please, select a client selection strategy valid. {strategy} do not exists. Valid options: ['random', 'all', 'committee', 'performance', 'fixed-representativeness', 'weekly-representativeness']")


def main():
    parser = ArgumentParser()
    parser.add_argument('--host', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=65432)
    parser.add_argument('--client_strategy', type=str, default='random', help="['random', 'all', 'committee', 'performance', 'fixed-representativeness', 'weekly-representativeness']. "
                             "'all' treina todos os clientes em toda rodada (exige --clients_per_round == "
                             "--required_clients). 'committee' treina sempre os mesmos representantes, lidos "
                             "de --committee_file. 'performance' treina os --clients_per_round clientes de "
                             "MAIOR loss de validacao na ultima avaliacao do modelo global (top-k guloso).")
    parser.add_argument('--committee_file', type=str, default=None,
                        help="JSON do comite fixo gerado pelo cluster_latents.py "
                             "(representative_in_<k>_clusters_ld<d>_<dist>_<sig>.json). So com "
                             "--client_strategy committee; --clients_per_round tem de ser igual ao "
                             "numero de representantes.")
    parser.add_argument('--run_dir', type=str, default='etc/fl',
                        help="Raiz das saidas da simulacao (logs/, results/, server/, local/ dentro "
                             "dela, como antes). O generate_simulation.py passa uma pasta por execucao "
                             "para que regiao/estrategia/ld/semente nao se sobrescrevam.")
    parser.add_argument('--min_cluster_size', type=int, default=2)
    parser.add_argument('--rounds_per_week', type=int, default=10,
                        help="Rodadas por 'semana' na estratégia weekly-representativeness: a cada "
                             "esse número de rodadas o servidor re-clusteriza usando a assinatura "
                             "latente da nova janela. Ignorado pelas demais estratégias.")
    parser.add_argument('--distance_fn', type=str, default=None,
                        help="Fixa UMA metrica de distancia para o clustering (euclidean, "
                             "euclidean-squared, manhattan, cosine, hassanat, minkowski, chebyshev, "
                             "canberra) em vez de varrer as 8 e escolher a de menor custo de "
                             "deslocamento de centroides. Pula o sweep; so vale para as "
                             "estrategias *-representativeness.")
    parser.add_argument('--n_bootstrap', type=int, default=50,
                        help="Reamostragens por metrica no calculo da estabilidade dos centroides.")
    parser.add_argument('--legacy_stability', action='store_true',
                        help="Reproduz o comportamento antigo do sweep de metricas: maximiza o custo "
                             "de deslocamento (ou seja, escolhe a metrica MENOS estavel), calcula o "
                             "custo com cdist euclidiano qualquer que seja a metrica, e usa a "
                             "similaridade de cosseno como se fosse distancia. Existe apenas como "
                             "braco de ablacao.")
    parser.add_argument('--clients_per_round', type=int, default=5)
    parser.add_argument('--optimize_clients', action='store_true')
    parser.add_argument('--disable_blockchain', action='store_true', help="Skip the Blockchain ledger (no per-update hashing/duplicate-replay check, no ledger file written)")
    parser.add_argument('--required_clients', type=int, default=5)
    parser.add_argument('--max_rounds', type=int, default=2)
    parser.add_argument("--aggregation", type=str, default="fedavg")
    parser.add_argument('--wandb_project', type=str, default=os.getenv('WANDB_PROJECT', 'fl_default'))
    parser.add_argument('--wandb_group', type=str, default=os.getenv('WANDB_GROUP', 'default_group'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=None,
                         help="Local training epochs per client. Purely informational on the server side "
                              "(for webhook notifications) — actual epoch count is set client-side.")
    parser.add_argument('--loc', type=str, default=None,
                         help="Pecan Street location (austin|california|newyork|puertorico). Purely informational "
                              "on the server side (for webhook notifications) — the server doesn't use it otherwise.")
    parser.add_argument('--enable_notifications', action='store_true',
                         help="Send a webhook notification (NOTIFY_WEBHOOK_URL) when the simulation starts, "
                              "each round begins, finishes, is interrupted, or crashes. Disabled by default.")
    parser.add_argument('--enable_wandb', action='store_true',
                         help="Log the FL simulation to Weights & Biases (single server-side run). "
                              "Requires WANDB_API_KEY in the environment. Disabled by default.")

    args = parser.parse_args()
    print(args)
    host, port = args.host, args.port
    strategy = get_select_strategy(strategy=args.client_strategy, cluster_size=args.min_cluster_size,
                                   seed=args.seed, rounds_per_week=args.rounds_per_week,
                                   distance_fn=args.distance_fn, n_bootstrap=args.n_bootstrap,
                                   legacy_stability=args.legacy_stability,
                                   committee_file=args.committee_file)
    if isinstance(strategy, CommitteeSelection):
        strategy.validate(args.clients_per_round)
    elif isinstance(strategy, (AllSelection, PerformanceSelection)):
        strategy.validate(args.clients_per_round, args.required_clients)
    elif args.committee_file:
        raise ValueError("--committee_file so vale com --client_strategy committee.")
    aggregation = Aggregator(aggregation_alg=args.aggregation)
    wandb_config = {
        'project': args.wandb_project,
        'group': args.wandb_group
    }
    fl_state = FLServerState(selection_strategy=strategy, aggr_strategy=aggregation,
                             required_clients=args.required_clients,
                             clients_per_round=args.clients_per_round,
                             max_rounds=args.max_rounds, optimize_clients=args.optimize_clients,
                             wandb_config=wandb_config, seed=args.seed,
                             disable_blockchain=args.disable_blockchain,
                             epochs=args.epochs, loc=args.loc, enable_notifications=args.enable_notifications,
                             enable_wandb=args.enable_wandb, run_dir=args.run_dir)
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind((host, port))
    lsock.listen()
    log(INFO, f"Listening on {(host, port)}")
    log(INFO, f"{args.required_clients} clients necessary to train. The selection in based on {args.clients_per_round} clients per round")
    lsock.setblocking(False)
    sel.register(lsock, selectors.EVENT_READ, data=None)

    start_time = time.time()
    try:
        while True:
            events = sel.select(timeout=None)
            for key, mask in events:
                if key.data is None:
                    accept_wrapper(key.fileobj, fl_state)
                else:
                    message = key.data
                    try:
                        message.process_events(mask)
                    except (CommitteeError, PerformanceError):
                        # Comite incompativel com os clientes, ou ranking sem as losses: fatal (as outras excecoes so
                        # fecham a conexao, e o servidor ficaria esperando para sempre).
                        raise
                    except RuntimeError as e:
                        if "Peer closed" in str(e):
                            log(INFO, f"Client {message.addr} finished the connection (Check-in/Heartbeat concluded)")
                            message.close()
                        else:
                            log(ERROR, f"RuntimeError com {message.addr}: {e}")
                            message.close()
                    except Exception:
                        log(ERROR,
                            f"Main: Error: Exception for {message.addr}:\n"
                            f"{traceback.format_exc()}"
                        )
                        message.close()
            if fl_state.simulation_over and len(fl_state.tests_received) >= fl_state.required_clients:
                log(INFO, "Simulation concluded. Finishing the server...")
                if args.enable_notifications:
                    elapsed = timedelta(seconds=round(time.time() - start_time))
                    send_webhook_notification(
                        f"FL simulation finished — model={fl_state.model_name}, "
                        f"aggregation={args.aggregation}, strategy={args.client_strategy}, "
                        f"rounds={fl_state.current_round}/{args.max_rounds}, "
                        f"required_clients={args.required_clients}, "
                        f"best_loss={fl_state.best_loss}, best_round={fl_state.best_round}, "
                        f"elapsed={elapsed}"
                    )
                break
    except KeyboardInterrupt:
        log(WARNING, "Caught keyboard interrupt, exiting")
        if args.enable_notifications:
            send_webhook_notification(f"FL simulation interrupted manually (model={fl_state.model_name})")
    except Exception as e:
        log(ERROR, f"Unhandled exception in main loop:\n{traceback.format_exc()}")
        if args.enable_notifications:
            send_webhook_notification(f"FL simulation crashed: {e} (model={fl_state.model_name})")
        raise
    finally:
        fl_state.finish_wandb()
        sel.close()

if __name__ == "__main__":
    main()