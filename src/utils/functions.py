import matplotlib.pyplot as plt
import pandas as pd
import os
import json
import numpy as np
import torch as T
import glob
import random
from typing import Dict, List, Optional, Tuple
from logging import INFO
from datetime import datetime
from src.utils.logger import log
from src.dataset.sensy import SENSY_CLIENTS, client_dirs
from src.models.rnn import RNN
from src.models.lstm import LSTM
from src.models.gru import GRU
from src.models.cnn import CNN


def seed_all(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    T.manual_seed(seed)
    T.cuda.manual_seed_all(seed)
    T.use_deterministic_algorithms(True)
    T.backends.cudnn.deterministic = True
    T.backends.cudnn.benchmark = False


def get_available_clients_location(loc: str="austin"):
    localities = {
        "austin": [8156, 2335, 9922, 3039, 4031, 8386, 7951, 3538, 9160, 5746, 1642, 6139, 2361, 3456, 9019, 661, 2818, 7800, 7536, 4767, 8565, 4373, 7901, 7719, 9278],
        "california": [8342, 7114, 7062, 6547, 8733, 9612, 9836, 9775, 4495, 9213, 4934, 2606, 8061, 3687, 1731, 3938, 1450, 1524, 3864, 203, 5938, 6377, 8574],
        "newyork": [1417, 142, 3000, 3996, 4550, 2096, 5058, 387, 2318, 5997, 5982, 914, 4283, 3700, 3517, 3488, 27, 5587, 1240, 2358, 558, 5679, 1222, 950, 9053],
        "puertorico": [8235,3835,7667,3987,11386,10887,6056,939,4046,11126,10826,1092,1286,1245,7778,2006,2159,11933,2921,8997,371,9911,4204,4749,6406],
        # Sensy: um único local; cid 0 = medidor geral, os demais = submedidores pelo prefixo do
        # arquivo. Iluminação_2/3 e AC_2 ficam de fora (ver SENSY_EXCLUDED).
        "sensy": list(SENSY_CLIENTS),
    }
    try:
        cids = localities[loc]
    except:
        raise ValueError(f"Location not exist. Try {', '.join(localities)}.")
    return cids


def dataset_of(loc: str) -> str:
    """Conjunto de dados de uma localidade: 'sensy' ou 'pecanstreet' (as quatro regiões)."""
    return "sensy" if loc == "sensy" else "pecanstreet"


def dataset_paths(loc: str, freq: str = "15min") -> Tuple[str, str]:
    """(data_path, test_path) dos .npy/metadata de uma localidade, com a barra final que os
    scripts esperam. Pecan Street: dataset/pecanstreet/15min/<loc>/{train,test}/ (só 15 min);
    Sensy: dataset/sensy/<freq>/{train,test}/ (gerado por prepare_sensy.py)."""
    if dataset_of(loc) == "sensy":
        return client_dirs(freq)
    if freq != "15min":
        raise ValueError(f"Pecan Street only exists at 15min (got freq={freq!r}).")
    return f"dataset/pecanstreet/15min/{loc}/train/", f"dataset/pecanstreet/15min/{loc}/test/"

def get_model(model: str, input_dim: int, out_dim: int, lags: int = 10, device:str = 'cpu'):
    if model == "rnn":
        model = RNN(device=device, input_dim=input_dim, rnn_hidden_size=128, num_rnn_layers=1, rnn_dropout=0.0,
                    layer_units=[128], num_outputs=out_dim, matrix_rep=True)
    elif model == "lstm":
        model = LSTM(device=device, input_dim=input_dim, lstm_hidden_size=128, num_lstm_layers=1,
                     lstm_dropout=0.0,
                     layer_units=[128], num_outputs=out_dim, matrix_rep=True)
    elif model == "gru":
        model = GRU(device=device, input_dim=input_dim, gru_hidden_size=128, num_gru_layers=1, gru_dropout=0.0,
                    layer_units=[128], num_outputs=out_dim, matrix_rep=True)
    elif model == "cnn":
        model = CNN(device=device, num_features=input_dim, lags=lags, out_dim=out_dim)
    else:
        raise NotImplementedError(
            "Specified model is not implemented. Please define your own model or choose one from ['mlp', 'rnn', 'lstm', 'gru', 'cnn', 'da_encoder_decoder']")
    return model


def mkdir_if_not_exists(path: str):
    # exist_ok=True (e não um `if not os.path.exists`): com vários processos escrevendo no mesmo
    # ./etc bind-montado, dois entram na janela entre o teste e a criação e o segundo levantaria
    # FileExistsError.
    os.makedirs(path, exist_ok=True)


def make_default_dirs(model_name: str):
    mkdir_if_not_exists(f'etc/fl/ckpts/{model_name}/server/best/')
    mkdir_if_not_exists(f'etc/fl/ckpts/{model_name}/local/best/')
    mkdir_if_not_exists(f'etc/fl/ckpts/{model_name}/local/epochs/')

    mkdir_if_not_exists(f'etc/fl/logs/{model_name}/server/')
    mkdir_if_not_exists(f'etc/fl/logs/{model_name}/local')

    mkdir_if_not_exists(f'etc/fl/results/{model_name}/preds')

    mkdir_if_not_exists(f'etc/in/ckpts/{model_name}/best')
    mkdir_if_not_exists(f'etc/in/ckpts/{model_name}/epochs')

    mkdir_if_not_exists(f'etc/in/logs/{model_name}')
    mkdir_if_not_exists(f'etc/in/results/{model_name}')


def save_json_file(save_path: str, values):
    if type(values) == list:
        with open(save_path, 'wb') as f:
            np.save(f, np.array(values))
    elif type(values) == dict:
        with open(save_path, "w") as outfile:
            json.dump(values, outfile)
    else:
        raise TypeError(f"Type {type(values)} not recognized: {values}")
    log(INFO, f"json file created on {save_path}")

def convert_time_to_float(var):
    try:
        obj = datetime.strptime(var, "%I:%M %p")
        return obj.hour + obj.minute / 60.0
    except:
        return 0.0

def parse_channel_weights(spec: str) -> Dict[str, float]:
    """Converte "consumption=20,generation=5" em {"consumption": 20.0, "generation": 5.0}.

    Usado pelo `--channel_wt` do eval_timevae.py: os canais não citados ficam com peso 1.0.
    Os nomes são os de `ClientLearning.channel_names()`. String vazia/None -> {}."""
    if not spec:
        return {}
    weights = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid channel weight {item!r}; expected 'name=value' pairs "
                             f"separated by commas, e.g. 'consumption=20,generation=5'.")
        name, value = item.split("=", 1)
        weights[name.strip()] = float(value)
    return weights


def is_disabled(value) -> bool:
    """'' e 'none' significam AUSENTE, para que se possa desligar um default pela linha de comando.

    Necessário desde que a geração/seleção condicional e o peso por canal viraram default: um
    experimento que queira o comportamento antigo precisa dizer isso explicitamente."""
    return value is None or str(value).strip().lower() in ("", "none")


def pearson(a, b) -> float:
    """Correlação de Pearson entre dois arrays (achatados), tolerante a série constante: devolve
    nan em vez de estourar/avisar. Mede só se as curvas sobem e descem juntas — é invariante a
    deslocamento e escala, então r alto com R² negativo significa nível/amplitude errados."""
    a, b = np.ravel(np.asarray(a, dtype=float)), np.ravel(np.asarray(b, dtype=float))
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def resolve_mean_wts(args):
    """Resolve os pesos dos dois termos de casamento de média do TimeVAE.

    Precedência: `--mean_time_wt`/`--mean_feat_wt` explícitos > `--mean_axis_wt` legado (aplicado
    aos dois) > default da referência (só o termo de feature ativo). O termo de tempo é o que a
    implementação de referência deixa comentado: uma reconstrução achatada no nível certo o
    satisfaz, então ele compete com a fidelidade dos picos.

    Compartilhado pelo `eval_timevae.py` (gerador) e pelo `app-client.py` (VAE de seleção) — os
    dois têm de resolver a precedência do MESMO jeito, ou o mesmo par de flags significaria
    coisas diferentes nos dois caminhos."""
    time_wt = getattr(args, "mean_time_wt", None)
    feat_wt = getattr(args, "mean_feat_wt", None)
    axis_wt = getattr(args, "mean_axis_wt", None)
    if time_wt is None and feat_wt is None and axis_wt is not None:
        return axis_wt, axis_wt
    return (0.0 if time_wt is None else time_wt), (1.0 if feat_wt is None else feat_wt)


def parse_custom_seas(spec: str) -> Optional[List[Tuple[int, int]]]:
    """Converte "24x4" ou "24x4,7x96" em [(24, 4)] / [(24, 4), (7, 96)].

    Cada par é (num_seasons, len_per_season) da SeasonalLayer do TimeVAE. Ex.: "24x4" = 24
    estações de 4 passos = uma por hora numa janela de 15 min; "96x1" = uma por passo do dia.
    Só faz sentido com janelas alinhadas ao dia (--align_to_day), já que a camada indexa por
    posição na janela. None/vazio -> None (sazonalidade desligada)."""
    if not spec:
        return None
    seas = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "x" not in item:
            raise ValueError(f"Invalid custom_seas {item!r}; expected 'NxL' pairs (num_seasons x "
                             f"len_per_season) separated by commas, e.g. '24x4'.")
        num_seasons, len_per_season = item.split("x", 1)
        seas.append((int(num_seasons), int(len_per_season)))
    return seas or None


def get_params(alg):
    if alg == "fedprox":
        return {"mu": 0.01}
    elif alg == "fednova":
        return {"rho": 0.}
    elif alg == "fedadagrad":
        return {"beta_1": 0., "eta": 0.1, "tau": 1e-2}
    elif alg == "fedyogi":
        return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
    elif alg == "fedadam":
        return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
    elif alg == "fedavgm":
        return {"server_momentum": 0., "server_lr": 1.}
    else:
        return None

def plot_train_curve(train_history, test_history, title, fig_name, model_name):
    plt.title(title)
    plt.plot(train_history, label='Train')
    plt.plot(test_history, label='Validation')
    plt.legend()
    
    mkdir_if_not_exists('etc/')
    mkdir_if_not_exists('etc/results/')
    mkdir_if_not_exists('etc/results/individual')
    mkdir_if_not_exists(f'etc/results/individual/{model_name}')
    plt.savefig(f'etc/results/individual/{model_name}/{fig_name}.png')
    plt.close()

def plot_global_losses(values: List[float], model_name):
    mkdir_if_not_exists('etc/')
    mkdir_if_not_exists('etc/results/')
    mkdir_if_not_exists('etc/results/imgs')
    mkdir_if_not_exists(f'etc/results/imgs/{model_name}')

    plt.title(f'Loss per round')
    plt.plot(values, marker='^')
    plt.xlabel('Round')
    plt.ylabel('Loss')
    
    plt.savefig(f'etc/results/imgs/{model_name}/global_loss.png')
    plt.close()


def plot_global_metrics(history: Dict[str, List[np.float64]], model_name):
    mkdir_if_not_exists('etc/')
    mkdir_if_not_exists('etc/results/')
    mkdir_if_not_exists('etc/results/imgs')
    mkdir_if_not_exists(f'etc/results/imgs/{model_name}')

    for metric, value in history.items():
        plt.title(f'{metric} evaluation per round')
        plt.plot(value, marker='^')
        plt.xlabel('Round')
        plt.ylabel('Error')
        
        plt.savefig(f'etc/results/imgs/{model_name}/{metric}.png')
        plt.close()

def plot_local_train_rounds(history, model_name):
    mkdir_if_not_exists('etc/')
    mkdir_if_not_exists('etc/results/')
    mkdir_if_not_exists('etc/results/imgs')
    mkdir_if_not_exists(f'etc/results/imgs/{model_name}')

    cids = [participant for participant in history.keys()]
    counts = [len(participant) for participant in history.values()]
    plt.title('Count of local trainings')
    plt.bar(cids, counts)
    plt.xlabel('Participants')
    plt.ylabel('Training times')
    plt.xticks(rotation=45)
    
    plt.savefig(f'etc/results/imgs/{model_name}/training_times.png')
    plt.close()

def plot_test_prediction(y_true, y_pred, cid):
    mkdir_if_not_exists('etc/')
    mkdir_if_not_exists('etc/results/')
    mkdir_if_not_exists('etc/results/imgs/')
    mkdir_if_not_exists('etc/results/imgs/preds/')
    plt.title(f"Prediction of {cid}")
    plt.plot(y_true, label='True')
    plt.plot(y_pred, label='Predicted')
    plt.legend()
    plt.savefig(f'etc/results/imgs/preds/{cid}_pred.png')
    plt.close()


def transform_preds_test(y_pred_test):
    if not isinstance(y_pred_test, np.ndarray):
        y_pred_test = y_pred_test.cpu().numpy()
    return y_pred_test

def round_predictions_test(y_pred_test, dims):
    # round to closest integer
    if dims is None or len(dims) == 0:
        return y_pred_test
    for dim in dims:
        y_pred_test[:, dim] = np.rint(y_pred_test[:, dim])
    return y_pred_test



def inverse_transform_test(
        y_test, y_pred_test,
        y_scaler=None,
        round_preds=False,
        dims=None):
    y_pred_test = transform_preds_test(y_pred_test)

    if y_scaler is not None:
        y_test = y_scaler.inverse_transform(y_test)
        y_pred_test = y_scaler.inverse_transform(y_pred_test)

    # to zeroes
    # y_pred_test[y_pred_test < 0.] = 0.

    if round_preds:
        y_pred_test = round_predictions_test(y_pred_test, dims)

    return y_test, y_pred_test


def make_plot(y_true, y_pred, model_name,
              title,
              feature_names=None,
              client=None, individual=False):
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(y_pred.shape[1])]
    assert len(feature_names) == y_pred.shape[1]

    for i in range(y_pred.shape[1]):
        client_preds = {"y_true": y_true[:, i].tolist(), "y_pred": y_pred[:, i].tolist(), "client": client}
        mkdir_if_not_exists('etc/')
        mkdir_if_not_exists('etc/results/')
        mkdir_if_not_exists(f'etc/results/{model_name}/')
        mkdir_if_not_exists(f'etc/results/{model_name}/predictions/')
        mkdir_if_not_exists(f'etc/results/{model_name}/predictions/individual/')
        path = f'etc/results/{model_name}/predictions/{client}.json'
        if individual:
            path = f'etc/results/{model_name}/predictions/individual/{client}.json'
        with open(path, 'w') as file:
            json.dump(client_preds, file)
        log(INFO, f"json file created on etc/results/{model_name}/predictions/{client}.json")

        plt.figure(figsize=(8, 6))
        plt.ticklabel_format(style='plain')
        plt.plot(y_true[:, i][:96], label="Actual")
        plt.plot(y_pred[:, i][:96], label="Predicted")
        if client is not None:
            plt.title(f"[{client} {title}] {feature_names[i]} prediction")
        else:
            plt.title(f"[{title}] {feature_names[i]} prediction")
        plt.legend()

        mkdir_if_not_exists('etc/')
        mkdir_if_not_exists('etc/imgs')
        mkdir_if_not_exists('etc/imgs/preds/')
        mkdir_if_not_exists(f'etc/imgs/preds/{model_name}')
        mkdir_if_not_exists(f'etc/imgs/preds/{model_name}/individual/')
        if not individual:
            plt.savefig(f'etc/imgs/preds/{model_name}/{client}.png')
        else:
            plt.savefig(f'etc/imgs/preds/{model_name}/individual/{client}.png')
        plt.close()

def generate_train_test_collections(path):
    files = glob.glob(f"{path}/*.csv", recursive=True)
    mkdir_if_not_exists(f'{path}/train/')
    mkdir_if_not_exists(f'{path}/test/')
    for file in files:
        filename = file.split('/')[-1]
        data = pd.read_csv(file)
        data = data.sort_values(by='Date').reset_index(drop=True)
        data['Date'] = pd.to_datetime(data['Date'])
        train_df = data.loc[(data['Date'] >= '2019-01-01') & (data['Date'] < '2019-12-30')].reset_index(drop=True)
        train_df.to_csv(f'dataset/FLHousesData/train/{filename}', index_label=False)
        test_df = data.loc[data['Date'] >= '2019-12-30'].reset_index(drop=True)
        test_df.to_csv(f'dataset/FLHousesData/test/{filename}', index_label=False)
    log(INFO, f"Train and test collections saved on {path}")

