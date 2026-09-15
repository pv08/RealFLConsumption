import os
import selectors
import socket
import torch as T
import time
from logging import INFO, WARNING, ERROR
from src.comm import libclient
from src.utils.functions import is_disabled, parse_custom_seas, seed_all
from src.utils.logger import log
from src.utils.gpu_lock import GPULock
from src.utils.process_executor import ProcessExecutor
from argparse import ArgumentParser
from src.client_learning import ClientLearning


sel = selectors.DefaultSelector()


def create_request(action, value):
    return dict(
        type="binary/pickle",
        encoding="binary",
        content=dict(action=action, content=value),
    )


def send_and_wait(host, port, request):
    """Função auxiliar para enviar request e esperar resposta de forma síncrona"""
    message = start_connection(host, port, request)
    response = None

    # Loop local de eventos até ter resposta
    while True:
        events = sel.select(timeout=False)
        if not events:
            # Timeout ou processamento
            continue

        for key, mask in events:
            msg = key.data
            try:
                msg.process_events(mask)
            except Exception:
                msg.close()
                return None

        # Se a mensagem fechou ou terminou, pegamos a resposta
        if not sel.get_map():
            response = message.response
            break

    return response


def start_connection(host, port, request):
    addr = (host, port)
    log(INFO, f"Starting connection to {addr}")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    sock.connect_ex(addr)
    events = selectors.EVENT_READ | selectors.EVENT_WRITE
    message = libclient.Message(sel, sock, addr, request)
    sel.register(sock, events, data=message)
    return message

def main():
    parser = ArgumentParser()
    # 1. Communication args
    parser.add_argument('--host', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=65432)
    parser.add_argument('--wandb_project', type=str, default=os.getenv('WANDB_PROJECT', 'fl_default'))
    parser.add_argument('--wandb_group', type=str, default=os.getenv('WANDB_GROUP', 'default_group'))

    # 2. Data args
    parser.add_argument("--data_path", type=str, default='dataset/pecanstreet/15min/austin/train/')
    parser.add_argument("--test_path", type=str, default='dataset/pecanstreet/15min/austin/test/')
    parser.add_argument("--loc", type=str, default="austin", help="[austin, california, newyork, puertorico]")
    parser.add_argument("--targets", type=list, default=['consumption'])
    parser.add_argument("--num_lags", type=int, default=96)
    parser.add_argument("--filter_bs", default=0)
    parser.add_argument("--identifier", type=str, default='cid')
    parser.add_argument("--nan_constant", type=int, default=0)
    parser.add_argument("--x_scaler", type=str, default='minmax')
    parser.add_argument("--y_scaler", type=str, default='minmax')
    parser.add_argument("--outlier_detection", type=any, default=None)

    # 3. Regression Model args
    parser.add_argument("--criterion", type=str, default='mse')
    parser.add_argument("--model_name", type=str, default='lstm', help='["mlp", "rnn" ,"lstm", "gru", "cnn", "da_encoder_decoder"]')
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--optimizer", type=str, default='adamw')
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--early_stopping", type=bool, default=False)
    parser.add_argument("--max_grad_norm", type=float, default=0.0)
    parser.add_argument("--fedprox_mu", type=float, default=0.0)
    parser.add_argument("--reg1", type=float, default=0.0)
    parser.add_argument("--reg2", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=50)

    # 4. TimeVAE model args (assinatura latente usada pela selecao de clientes).
    #    Os defaults sao o regime que funcionou no lado generativo (braco A6): condicional nos
    #    canais endogenos, peso por canal e arquitetura da referencia. Cada eixo se desliga
    #    explicitamente ('none' / --mean_axis_wt), para que um braco possa pedir o regime antigo.
    parser.add_argument("--latent_dim", type=int, default=8,
                        help="Dimensao do espaco latente. E O ESPACO DO CLUSTERING: tem de ser "
                             "IDENTICA em todos os clientes da simulacao.")
    parser.add_argument("--timevae_epochs", type=int, default=200,
                        help="Epocas de treino do TimeVAE de selecao (distinto de --epochs, que e "
                             "do regressor federado). Valores baixos produzem assinatura inutil "
                             "sem nenhum erro visivel.")
    parser.add_argument("--samples_per_week", type=int, default=672,
                        help="Janelas consecutivas por 'semana' no modo weekly-representativeness "
                             "(default 672 = 7 dias x 96 passos/dia a 15 min).")
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[50, 100, 200],
                        help="Canais das camadas convolucionais do encoder/decoder. Era "
                             "type=list, que fazia o argparse quebrar a string da linha de "
                             "comando caractere a caractere — so o default era utilizavel.")
    parser.add_argument('--custom_seas', type=str, default=None,
                        help="Sazonalidades da SeasonalLayer no formato 'NxL[,NxL]' (num_seasons x "
                             "len_per_season), ex.: '24x4'. So faz sentido com janelas alinhadas "
                             "ao dia, ja que a camada indexa por posicao na janela.")
    parser.add_argument('--custom_seats', type=str, default=None,
                        help="[DEPRECADO] Alias de --custom_seas, mantido pela grafia antiga.")
    parser.add_argument('--trend_poly', type=int, default=0)
    parser.add_argument('--use_residual_conn', action='store_true', default=True,
                        help="Conexao residual convolucional do decoder. LIGADA por default: sem ela, e com --trend_poly 0 e sem --custom_seas, o decoder fica reduzido ao LevelModel, que emite uma CONSTANTE por canal repetida nos num_lags passos. A reconstrucao sai plana, e o latente so consegue codificar o nivel medio de cada canal — forma, picos e perfil diario ficam inalcancaveis. Use --no_residual_conn para reproduzir esse regime.")
    parser.add_argument('--no_residual_conn', action='store_false', dest='use_residual_conn',
                        help="Desliga a conexao residual (ver --use_residual_conn).")
    parser.add_argument('--timevae_batch_size', type=int, default=16,
                        help="Batch do treino do TimeVAE de selecao, separado do --batch_size do "
                             "regressor federado (16 e o regime da referencia; a simulacao roda o "
                             "regressor com 1024). Tem de ser o MESMO usado no pre-treino, porque "
                             "entra no hash do checkpoint. None/0 usa --batch_size.")

    #    Forma da loss de reconstrucao.
    parser.add_argument('--reconstruction_wt', type=float, default=3.0)
    parser.add_argument('--channel_wt', type=str, default="consumption=20,generation=5",
                        help="Pesos por canal na loss, 'nome=peso[,nome=peso]'. Sem eles a soma e "
                             "uniforme sobre os 44 canais e o consumo fica com ~1%% da loss (o "
                             "resto vai para clima e canais determinísticos como `minute`, que sao "
                             "IDENTICOS entre clientes da mesma regiao). 'none' desliga.")
    parser.add_argument('--mean_time_wt', type=float, default=None,
                        help="Peso do termo que casa a media ao longo do TEMPO (default 0.0: a "
                             "referencia deixa este termo comentado, porque uma reconstrucao "
                             "achatada no nivel certo ja o satisfaz).")
    parser.add_argument('--mean_feat_wt', type=float, default=None,
                        help="Peso do termo que casa a media sobre as FEATURES (default 1.0: e o "
                             "unico termo de media ativo na referencia).")
    parser.add_argument('--mean_axis_wt', type=float, default=None,
                        help="[LEGADO] Peso unico aplicado aos DOIS termos de media. Passe 1.0 "
                             "para reproduzir o regime antigo do VAE de selecao.")
    parser.add_argument('--var_wt', type=float, default=0.0)
    parser.add_argument('--grad_wt', type=float, default=0.0)
    parser.add_argument('--timevae_lr', type=float, default=1e-3)
    parser.add_argument('--beta', type=float, default=1.0,
                        help="Peso final do termo KL (beta-VAE).")
    parser.add_argument('--kl_anneal_frac', type=float, default=0.0,
                        help="Fracao das epocas em que o KL sobe linearmente de 0 ate --beta.")

    #    Modo condicional: o decoder modela so os canais endogenos e e CONDICIONADO nos exogenos
    #    (clima/calendario). Assim z carrega apenas o que NAO e explicado pelo contexto — que e
    #    exatamente o que distingue um cliente de outro.
    parser.add_argument('--sel_channels', type=str,
                        default="consumption,generation,leg1v,leg2v,prev_consumption,consumption_change",
                        help="Canais endogenos modelados pelo decoder do VAE de selecao; o "
                             "complemento vira condicionamento. Precisa incluir 'consumption'. "
                             "'none' treina um VAE incondicional sobre os 44 canais.")
    parser.add_argument('--cond_dim', type=int, default=32,
                        help="Dimensao do embedding do contexto exogeno (ConditionEncoder).")
    parser.add_argument('--allow_legacy_ckpt', action='store_true',
                        help="Aceita o checkpoint antigo '<cid>-latent_dim_<d>.pth', cuja config de "
                             "treino NAO e verificavel. Opt-in: automatico, ele sombrearia toda "
                             "configuracao nova sem nenhum erro.")

    # 5. Device args
    parser.add_argument("--gpu_slots", type=int, default=1)
    parser.add_argument("--lock_dir", type=str, default="/app/lock_dir",
                        help="Diretorio do flock que arbitra os slots de GPU. O default e o "
                             "caminho de dentro do container; rodando local, aponte para um "
                             "diretorio gravavel.")
    parser.add_argument("--cuda", type=bool, default=T.cuda.is_available())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=T.device('cuda:0' if T.cuda.is_available() else 'cpu'))

    args = parser.parse_args()
    # `ClientLearning`/`TimeVAE` leem o atributo `custom_seats`; aqui ele vem parseado da string
    # 'NxL' de `--custom_seas` (ou da grafia antiga, quando so ela foi passada).
    args.custom_seats = parse_custom_seas(args.custom_seas or args.custom_seats)
    args.channel_wt = None if is_disabled(args.channel_wt) else args.channel_wt
    args.sel_channels = (None if is_disabled(args.sel_channels)
                         else [c.strip() for c in args.sel_channels.split(",") if c.strip()])

    host, port = args.host, args.port
    socket.setdefaulttimeout(3600)
    seed_all(args.seed)
    trainer = ClientLearning(args=args, cid=args.filter_bs, seed=args.seed)
    log(INFO, f"Client {args.filter_bs} initiated -> {args}.")

    try:
        while True:
            req = create_request("check_in",
                                 {"client_id":args.filter_bs,
                                              "value": {
                                                  "device": args.device,
                                                  "model_name": args.model_name,
                                                  "input_dim": trainer.input_dim,
                                                  "output_dim": trainer.output_dim,
                                                  "lags": args.num_lags
                                              }
                                        }
                                 )
            log(INFO, f"Connecting to {args.host}:{args.port} and waiting selection...")
            resp = send_and_wait(args.host, args.port, req)

            if not resp:
                log(ERROR, "Error in communication. Trying again...")
                continue

            action = resp.get("action")
            data = resp.get("data")

            if action == "stop":
                log(INFO, f"[{args.filter_bs}] Stop signal received from server. Testing global model on test set.")
                global_model_params = data["weights"]
                results, inverted_values = trainer.test_model(global_model_params)
                req_t = create_request("send_test", {"client_id": args.filter_bs,
                                                        "value": {"results": results, "inverted_results": inverted_values}})
                send_and_wait(host, port, req_t)

                log(WARNING, "Finishing simulation in client side.")
                break

            elif action == "evaluate":
                log(INFO, f"Evaluating global model at {data.get('phase', 'N/A')} phase")

                req_latent_space = data.get("req_latent_space", False)
                latent_mode = data.get("latent_mode", "fixed")

                global_model_params = data["weights"]
                with GPULock(client_id=args.filter_bs, slots=args.gpu_slots, lock_dir=args.lock_dir):
                    num_test_instances, test_loss, test_eval_metrics, latent_space = ProcessExecutor.run_evaluate(
                        args=args,
                        params=global_model_params,
                        req_latent_space=req_latent_space,
                        latent_mode=latent_mode
                    )

                # O latent_space já vem calculado (isolado, sob GPULock) do subprocesso acima;
                # não recomputar no processo principal.
                req_m = create_request("send_metrics", {"client_id": args.filter_bs, "value": {"instances": num_test_instances, "loss": test_loss,
                                                                                                 "metrics": test_eval_metrics, "latent_space": latent_space}})
                send_and_wait(host, port, req_m)

            elif action == "train":
                setattr(args, 'wandb_project', args.wandb_project)
                setattr(args, 'wandb_group', args.wandb_group)
                start_time = time.time()
                log(INFO, f"Starting training...")
                global_model_params = data["weights"]
                client_hparams = data.get("hparams", {})
                log(INFO, f"Hyperparameters received from Server: {client_hparams}")
                with GPULock(client_id=args.filter_bs, slots=args.gpu_slots, lock_dir=args.lock_dir):
                    res = ProcessExecutor.run_train(
                        args=args,
                        params=global_model_params,
                        hparams=client_hparams
                    )
                # trainer = ClientLearning(args=args, cid=args.filter_bs, seed=args.seed, hparams=client_hparams)
                #
                # res = trainer.fit(params=global_model_params, criterion=args.criterion,
                #                   optimizer=args.optimizer, early_stopping=args.early_stopping,
                #                   patience=args.patience, lr=args.lr, epochs=args.epochs, device=args.device)

                end_time = time.time()
                training_time = end_time - start_time
                log(INFO,f"Time spent to train client {args.filter_bs} {training_time} seconds --> {training_time / 3600} hours")
                res += (training_time, )

                trainer.clean_up()
                # B. Envia Update
                req_u = create_request("send_update", {"client_id": args.filter_bs, "value": res})
                ack = send_and_wait(args.host, args.port, req_u)
                log(INFO, f"Update sent. Received from server {args.host}:{args.port}: {ack}")
            else:
                log(ERROR, f"Connection failed or invalid response. Trying again in 5s...")
                time.sleep(5)
    except KeyboardInterrupt:
        log(WARNING, "Finishing Client...")
if __name__ == "__main__":
    main()