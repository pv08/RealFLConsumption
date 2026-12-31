import copy
import json
import os
import numpy as np
import torch as T
import pickle
import optuna
import wandb
from collections import defaultdict
from logging import INFO, WARNING, ERROR
from typing import List, Dict, Tuple
from collections import OrderedDict
from src.utils.functions import mkdir_if_not_exists, get_model, seed_all
from src.base.selection_strategy import TimeVAEWeeklyRepresentativeSelection
from src.structure.blockchain import Blockchain
from src.utils.logger import log
from src.utils.notifier import send_webhook_notification

class FLServerState:
    def __init__(self, selection_strategy, aggr_strategy, required_clients=5, clients_per_round=2, max_rounds=10, optimize_clients: bool=True, wandb_config: dict=None, seed: int=0, disable_blockchain: bool=False, epochs=None, loc=None, enable_notifications: bool=False, enable_wandb: bool=False, run_dir: str='etc/fl'):
        self.global_model = None
        # Raiz das saidas; o padrao 'etc/fl' reproduz o layout antigo.
        self.run_dir = run_dir.rstrip('/')
        self.global_weights = None
        self.disable_blockchain = disable_blockchain
        self.epochs = epochs
        self.loc = loc
        self.enable_notifications = enable_notifications
        self.enable_wandb = enable_wandb
        self.ledger = None
        self.wandb_config = wandb_config or {}
        self.seed = seed
        seed_all(self.seed)
        if self.enable_wandb:
            wandb.init(
                project=self.wandb_config.get('project', 'fl_simulation'),
                group=self.wandb_config.get('group', 'experiment_1'),
                name=f"{loc}-{aggr_strategy}-seed{seed}",
                job_type="server",
                config={
                    "strategy": str(selection_strategy),
                    "aggregation": str(aggr_strategy),
                    "clients_per_round": clients_per_round,
                    "required_clients": required_clients,
                    "max_rounds": max_rounds,
                    "optimize_clients": optimize_clients,
                    "seed": seed,
                    "loc": loc,
                    "epochs": epochs,
                },
                reinit=True
            )
        self.phase = "WAITING_CLIENTS" # WAITING_CLIENTS, INITIAL_EVAL, TRAINING, GLOBAL_EVAL
        self.selection_strategy = selection_strategy
        self.aggr_strategy = aggr_strategy
        self.required_clients = required_clients
        self.clients_per_round = clients_per_round
        self.max_rounds = max_rounds
        self.simulation_over = False
        self.current_round = 0
        self.registered_clients = defaultdict()
        self.selected_clients = set()
        self.round_in_progress = False
        self.model_name = None
        self.pending_messages = []
        self.updates_received = {}
        self.evaluations_received = {}
        self.tests_received = {}

        self.optimize_clients = optimize_clients
        if self.optimize_clients:
            log(WARNING, f"[Optuna] Optimizing procedure activated: all clients available will receive hparams from Optuna")
        else:
            log(WARNING, f"No optimization procedure activated. Hparams will be fixed")

        if self.disable_blockchain:
            log(WARNING, f"Blockchain ledger disabled: client updates will not be hashed or checked for duplicate/replay contributions")
        self.client_studies = {}
        self.client_active_trials = {}
        # Quantas entradas de selection_log ja foram para o .jsonl (escrita incremental).
        self._selection_log_written = 0

        self.history = defaultdict(list)
        self.history["seed"] = self.seed
        self.history["run_dir"] = self.run_dir
        # Comite fixo: guarda de onde veio e o meta do clustering (ld, distancia, assinatura,
        # config do gerador), para o resultado ser atribuivel ao comite sem o JSON ao lado.
        if hasattr(selection_strategy, "committee_file"):
            self.history["committee"] = {"file": selection_strategy.committee_file,
                                         "representatives": list(selection_strategy.representatives),
                                         "labels": dict(selection_strategy.labels),
                                         "meta": selection_strategy.meta}
        # Melhor rodada pela perda de validacao ponderada da avaliacao global. So rodadas de
        # treino concorrem: o modelo inicial (aleatorio) e salvo, mas nunca vira o "melhor".
        self.best_loss, self.best_round = np.inf, -1
        log(INFO, f"Aggregation Algorithm: {repr(self.aggr_strategy)}")
        log(INFO, f"Client Selection Mechanism: {repr(self.selection_strategy)}")

    def _wlog(self, payload: dict):
        """Loga no W&B se habilitado. Sem step explícito: o step interno do W&B
        auto-incrementa e `round` é usado como eixo-x no dashboard, evitando
        colisão entre INITIAL_EVAL e GLOBAL_EVAL da mesma rodada."""
        if not self.enable_wandb:
            return
        wandb.log({**payload, "round": self.current_round, "phase": self.phase})

    def finish_wandb(self):
        """Encerra o run do W&B, se habilitado."""
        if self.enable_wandb:
            wandb.finish()

    def _get_or_create_study(self, client_id):
        """Cria um estudo do Optuna para o cliente, se ainda não existir."""
        mkdir_if_not_exists("optuna_db/")

        storage_url = f"sqlite:///optuna_db/fl_simulation_{self.model_name}.db"

        study_name = f"study_{client_id}"

        if client_id not in self.client_studies:
            log(INFO, f"[Optuna] Creating new study for client {client_id}")
            self.client_studies[client_id] = optuna.create_study(
                study_name=study_name,
                storage=storage_url,
                direction="minimize",
                load_if_exists=True
            )
        return self.client_studies[client_id]

    def _get_hparams_from_optuna(self, client_id):
        """Pede ao Optuna uma nova configuração de hiperparâmetros."""
        study = self._get_or_create_study(client_id)

        # O Optuna gera um novo 'trial' (uma tentativa)
        trial = study.ask()

        # Definimos o espaço de busca
        hparams = {
            "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024]),
            "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw", "sgd"])
        }

        # Otimiza o fedprox_mu apenas se a agregação for FedProx
        if self.aggr_strategy.alg == "fedprox":
            hparams["fedprox_mu"] = trial.suggest_float("fedprox_mu", 0.001, 0.1)

        # Guardamos o trial ativo para podermos reportar a 'loss' mais tarde
        log(INFO, f"[Optuna] Client {client_id} | Trial {trial.number} | New suggestion generated: {hparams}")
        self.client_active_trials[client_id] = trial

        return hparams


    @staticmethod
    def weighted_loss_avg(n_per_client: List[int], losses: List[float]) -> float:
        """Aggregates losses received from clients"""
        n = sum(n_per_client)
        weighted_losses = [n_k * loss for n_k, loss in zip(n_per_client, losses)]
        return sum(weighted_losses) / n

    @staticmethod
    def weighted_metrics_avg(n_per_client: List[int], metrics_per_client: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        n = sum(n_per_client)
        metrics = dict()
        for cid in metrics_per_client:
            for metric in metrics_per_client[cid]:
                if metric not in metrics:
                    metrics[metric] = []
                metrics[metric].append(metrics_per_client[cid][metric])
        weighted_metrics = dict()
        for metric in metrics:
            weighted_metric = [n_k * m for n_k, m in zip(n_per_client, metrics[metric])]
            weighted_metrics[metric] = sum(weighted_metric) / n
        return weighted_metrics


    def _get_parameters(self, model):
        return [val.cpu().numpy() for _, val in model.state_dict().items()]

    def _define_global_model_architecture(self):
        assert all(set(v['model_name'] for v in self.registered_clients.values())), f"Make sure all the clients have the same architecture"
        _tmp_obj = next(iter(self.registered_clients.values()))
        self.global_model = get_model(device=_tmp_obj["device"], model=_tmp_obj["model_name"], input_dim=_tmp_obj["input_dim"],
                  out_dim=_tmp_obj["output_dim"],
                  lags=_tmp_obj["lags"])
        self.global_weights = [val.cpu().numpy() for _, val in self.global_model.state_dict().items()]
        self.model_name = type(self.global_model).__name__
        if not self.disable_blockchain:
            self.ledger = Blockchain(log_dir=f'{self.run_dir}/logs/{self.model_name}/')
        log(INFO, f"Global model architecture defined as {type(self.global_model).__name__}")

    def register_client(self, client_id, message_obj):
        if client_id not in self.registered_clients:
            log(INFO, f"Client {client_id} assigned using {message_obj['model_name'].upper()} architecture -> {list(self.registered_clients.keys())}")
            self.registered_clients[client_id]= message_obj

        if self.phase == "WAITING_CLIENTS" and len(self.registered_clients) >= self.required_clients:
            self._define_global_model_architecture()
            self.phase = "INITIAL_EVAL"
            if self.enable_notifications:
                send_webhook_notification(
                    f"FL simulation starting — loc={self.loc if self.loc is not None else 'N/A'}, "
                    f"model={self.model_name}, aggregation={self.aggr_strategy.alg}, "
                    f"selection_strategy={type(self.selection_strategy).__name__}, rounds={self.max_rounds}, "
                    f"epochs={self.epochs if self.epochs is not None else 'N/A'}, "
                    f"required_clients={self.required_clients}, clients_per_round={self.clients_per_round}"
                )
            self._notify_pending_clients()

    def _add_to_waitlist(self, message_obj):
        """Guarda a conexão para usar depois"""
        if message_obj not in self.pending_messages:
            log(INFO, f"Waiting more clients to start training (Long Polling)...")
            self.pending_messages.append(message_obj)

    def check_task(self, client_id, message_obj=None):
        """
        Agora aceita o objeto da mensagem para guardá-lo se necessário.
        """
        if self.simulation_over:
            return "stop", {"architecture": self.global_model, "weights": self.global_weights}

        # Espera até que a quantidade de clientes seja o suficiente
        if self.phase == "WAITING_CLIENTS":
            self._add_to_waitlist(message_obj)
            return "defer", None

        if self.phase in ["INITIAL_EVAL", "GLOBAL_EVAL"]:
            if client_id not in self.evaluations_received:
                req_latent_space = (self.phase == "INITIAL_EVAL" and "TimeVAE" in type(self.selection_strategy).__name__)
                latent_mode = "weekly" if isinstance(self.selection_strategy, TimeVAEWeeklyRepresentativeSelection) else "fixed"

                return "evaluate", {
                    "phase": self.phase,
                    "architecture": self.global_model,
                    "weights": self.global_weights,
                    "req_latent_space": req_latent_space,
                    "latent_mode": latent_mode
                }
            else:
                self._add_to_waitlist(message_obj)
                return "defer", None

        if self.phase == "TRAINING":
            if client_id in self.selected_clients:
                if client_id not in self.updates_received:
                    hparams = {}
                    if self.optimize_clients:
                        hparams = self._get_hparams_from_optuna(client_id)
                    data = {
                        "current_round": self.current_round,
                        "weights": self.global_weights,
                        "hparams": hparams
                    }
                    return "train", data
                else:
                    self._add_to_waitlist(message_obj)
                    return "defer", None
            else:
                # NÃO SELECIONADO: Fica em Long Polling até a fase mudar para GLOBAL_EVAL
                self._add_to_waitlist(message_obj)
                return "defer", None
        return "defer", None

    def _log_and_save_evaluation_procedure(self):
        _losses = [v["loss"] for k, v in self.evaluations_received.items()]
        _instances = [v["instances"] for k, v in self.evaluations_received.items()]
        _metrics = {k: v["metrics"] for k, v in self.evaluations_received.items()}
        _weighted_losses = self.weighted_loss_avg(_instances, _losses)
        _weighted_metrics = self.weighted_metrics_avg(_instances, _metrics)
        self.history["evaluation"].append({"round": self.current_round, "round_eval": self.evaluations_received, "weighted_loss": _weighted_losses,
                                            "weighted_metrics": _weighted_metrics})
        self._save_global_checkpoint(_weighted_losses, _weighted_metrics)

        log_dict = {
            "server/global_loss": _weighted_losses,
            "server/round": self.current_round,
            "server/best_loss": self.best_loss
        }
        for metric_name, metric_val in _weighted_metrics.items():
            log_dict[f"server/global_{metric_name}"] = metric_val

        self._wlog(log_dict)

    def _save_global_checkpoint(self, weighted_loss, weighted_metrics):
        """Salva o modelo global que acabou de ser avaliado, em TODA avaliacao.

        INITIAL_EVAL -> `global_model_init.pth`; GLOBAL_EVAL da rodada r (0-based, a mesma
        numeracao do history) -> `global_model_round-<r>.pth`. Cada avaliacao acrescenta uma
        linha a `index.jsonl` (escrita incremental: sobrevive a uma simulacao interrompida) com a
        perda/metricas ponderadas de validacao e se a rodada passou a ser a melhor; o teste
        offline (`eval_global_rounds.py`) le dali qual e a melhor. Antes de 2026-12-29 so se
        salvava quando a perda melhorava, e com `self.global_model`, que nunca recebia os pesos
        agregados: todo checkpoint continha o modelo inicial."""
        ckpt_dir = f'{self.run_dir}/server/ckpt/{self.model_name}'
        mkdir_if_not_exists(ckpt_dir)
        initial = self.phase == "INITIAL_EVAL"
        fname = "global_model_init.pth" if initial else f"global_model_round-{self.current_round}.pth"
        # Atomico (temporario + rename): uma simulacao interrompida no meio do save deixava um
        # .pth de 0 bytes com o nome da rodada (visto em 2026-12-29).
        tmp_path = f"{ckpt_dir}/.{fname}.tmp"
        with open(tmp_path, "wb") as f:
            T.save(self.global_model.state_dict(), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, f"{ckpt_dir}/{fname}")

        new_best = (not initial) and weighted_loss < self.best_loss
        if new_best:
            self.best_loss, self.best_round = weighted_loss, self.current_round
            self.history["best"] = {"round": self.best_round, "weighted_loss": self.best_loss, "ckpt": fname}

        entry = {"round": None if initial else self.current_round, "phase": self.phase, "ckpt": fname,
                 "weighted_loss": float(weighted_loss),
                 "weighted_metrics": {k: float(v) for k, v in weighted_metrics.items()},
                 "new_best": new_best}
        self.history["evaluation"][-1].update({"phase": self.phase, "ckpt": fname})
        try:
            # Depois do checkpoint: uma linha no indice implica o arquivo completo no disco.
            with open(f"{ckpt_dir}/index.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            log(ERROR, f"Failed to append checkpoint index: {e}")
        log(INFO, f"Global model saved on {ckpt_dir}/{fname} (weighted val loss {weighted_loss:.6g}"
                  f"{', new best' if new_best else ''})")

    def _load_global_weights(self):
        """Carrega `self.global_weights` (lista de arrays, na ordem do state_dict) no
        `self.global_model`, para que o checkpoint salvo seja o modelo agregado."""
        keys = list(self.global_model.state_dict().keys())
        if len(keys) != len(self.global_weights):
            raise ValueError(f"Aggregated weights have {len(self.global_weights)} arrays, "
                             f"global model state_dict has {len(keys)}")
        state_dict = OrderedDict((k, T.as_tensor(np.asarray(w))) for k, w in zip(keys, self.global_weights))
        self.global_model.load_state_dict(state_dict, strict=True)

    def receive_test(self, client_id, results):
        if client_id not in self.tests_received:
            self.tests_received[client_id] = results
            log(INFO, f"Results from client {client_id} received ")

            # Se todos avaliaram
        if len(self.tests_received) >= self.required_clients:
            mkdir_if_not_exists(f'{self.run_dir}/results/{self.model_name}/')
            with open(f'{self.run_dir}/logs/{self.model_name}/history_simulation.pkl', "wb") as f:
                pickle.dump(self.history, f)
            log(INFO, f"Simulation history saved on {self.run_dir}/logs/{self.model_name}/history_simulation.pkl")
            with open(f'{self.run_dir}/results/{self.model_name}/global_model_cids_tests.pkl', "wb") as f:
                pickle.dump(self.tests_received, f)
                log(INFO, f"Simulation testing saved on {self.run_dir}/results/{self.model_name}/global_model_cids_tests.pkl")

    def receive_metrics(self, client_id, metrics):
        # `pop` incondicional: com indexacao dura, um cliente que nao mandasse a chave derrubava
        # o servidor com KeyError; e quando o valor era None a chave NAO era removida, entao o
        # None vazava para `evaluations_received` e para a linha de log das metricas.
        latent_space = metrics.pop("latent_space", None)
        if latent_space is not None and client_id in self.registered_clients:
            self.registered_clients[client_id]["latent_space"] = latent_space

        if client_id not in self.evaluations_received:
            self.evaluations_received[client_id] = metrics
            # Ultima loss (validacao do cliente sob o modelo global) — o sinal do ranking da
            # PerformanceSelection. Gravada so na 1a mensagem da fase, como as metricas.
            if client_id in self.registered_clients and metrics.get("loss") is not None:
                self.registered_clients[client_id]["last_eval_loss"] = metrics["loss"]
            log(INFO, f"Metrics from client {client_id} on fase {self.phase}: {metrics} ")

            # Se todos avaliaram
        if len(self.evaluations_received) >= self.required_clients:
            self._log_and_save_evaluation_procedure()
            if self.phase == "INITIAL_EVAL":
                log(INFO, "Initial evaluation completed. Turning to TRAIN")
                # Antes de selecionar: o despejo tem de refletir exatamente o que a selecao viu.
                self._dump_client_latents()
                self._start_training_phase()
                self.evaluations_received = {}
            elif self.phase == "GLOBAL_EVAL":
                self.current_round += 1
                if self.current_round >= self.max_rounds:
                    self.simulation_over = True
                    self._notify_all_stop()
                else:
                    self._start_training_phase()  # Próxima rodada, novo sorteio
                    self.evaluations_received = {}

    def _log_and_save_update_procedure(self):
        _train_losses = [v["train_loss"] for k, v in self.updates_received.items()]
        _train_instances = [v["train_instances"] for k, v in self.updates_received.items()]
        _train_metrics = {k: v["train_metrics"] for k, v in self.updates_received.items()}
        _train_weighted_losses = self.weighted_loss_avg(_train_instances, _train_losses)
        _train_weighted_metrics = self.weighted_metrics_avg(_train_instances, _train_metrics)


        _val_losses = [v["val_loss"] for k, v in self.updates_received.items()]
        _val_instances = [v["val_instances"] for k, v in self.updates_received.items()]
        _val_metrics = {k: v["val_metrics"] for k, v in self.updates_received.items()}

        _val_weighted_losses = self.weighted_loss_avg(_val_instances, _val_losses)
        _val_weighted_metrics = self.weighted_metrics_avg(_val_instances, _val_metrics)

        self.history["update"].append({"round": self.current_round, "round_update": self.updates_received, "train_weighted_loss": _train_weighted_losses,
                                            "train_weighted_metrics": _train_weighted_metrics, "val_weighted_loss": _val_weighted_losses,
                                            "val_weighted_metrics": _val_weighted_metrics})

        update_log = {
            "server/train_loss": _train_weighted_losses,
            "server/val_loss": _val_weighted_losses,
        }
        for metric_name, metric_val in _train_weighted_metrics.items():
            update_log[f"server/train_{metric_name}"] = metric_val
        for metric_name, metric_val in _val_weighted_metrics.items():
            update_log[f"server/val_{metric_name}"] = metric_val
        for cid, v in self.updates_received.items():
            update_log[f"client/{cid}/train_loss"] = v["train_loss"]
            update_log[f"client/{cid}/val_loss"] = v["val_loss"]
            update_log[f"client/{cid}/time_spent"] = v["time_spent"]
        self._wlog(update_log)

        mkdir_if_not_exists(f'{self.run_dir}/local/ckpt/{self.model_name}/')
        mkdir_if_not_exists(f'{self.run_dir}/logs/{self.model_name}/local/')

        for k, v in self.updates_received.items():
            mkdir_if_not_exists(f'{self.run_dir}/logs/{self.model_name}/local/{k}')
            with open(f'{self.run_dir}/logs/{self.model_name}/local/{k}/fl_round_{self.current_round}_local_train_loss.npy', 'wb') as f:
                np.save(f, np.array(v["train_history"]))
            with open(f'{self.run_dir}/logs/{self.model_name}/local/{k}/fl_round_{self.current_round}_local_val_loss.npy', 'wb') as f:
                np.save(f, np.array(v["val_history"]))

            _tmp_model = copy.deepcopy(self.global_model)
            params_dict = zip(_tmp_model.state_dict().keys(), v["params"])
            state_dict = OrderedDict({k: T.Tensor(v) for k, v in params_dict})
            _tmp_model.load_state_dict(state_dict, strict=True)
            mkdir_if_not_exists(f'{self.run_dir}/local/ckpt/{self.model_name}/{k}')
            T.save(_tmp_model.state_dict(),
                   f"{self.run_dir}/local/ckpt/{self.model_name}/{k}/local_model_loss-{v['val_loss']}_round-{self.current_round}.pth")

            log(INFO, f"{self.run_dir}/local/ckpt/{self.model_name}/{k}/local_model_loss-{v['val_loss']}_round-{self.current_round}.pth")

    def receive_update(self, client_id, client_res):
        """Recebe pesos treinados e verifica agregação."""
        model_params, train_history, num_train, train_loss, train_metrics, val_history, num_val, val_loss, val_metrics, time_spent = client_res

        if self.ledger is not None and not self.ledger.add_block(client_id=client_id, model_weights=model_params):
            log(WARNING, f"Update from {client_id} rejected by Blockchain Protocol.")
            return False

        if self.optimize_clients and client_id in self.client_active_trials:
            trial = self.client_active_trials[client_id]
            study = self.client_studies[client_id]
            study.tell(trial, val_loss)

            log(INFO, f"[Optuna] Client {client_id} | Trial {trial.number} finished with val_Loss: {val_loss:.6f}")
            log(INFO, f"[Optuna] Client {client_id} | Best val_loss so far: {study.best_value:.6f}")
            log(INFO, f"[Optuna] Client {client_id} | Best hparams so far: {study.best_params}")

            del self.client_active_trials[client_id]

        if client_id not in self.updates_received:
            self.updates_received[client_id] = {"params": model_params, "train_history": train_history, "train_instances": num_train, "train_loss": train_loss,
                                                "train_metrics": train_metrics, "val_history":val_history, "val_instances": num_val,
                                                "val_loss": val_loss, "val_metrics": val_metrics, "time_spent": time_spent}
            log(INFO, f"Update received from client {client_id}")

        # Se todos treinaram, agrega e vai para avaliação global
        if len(self.updates_received) >= len(self.selected_clients):
            self._log_and_save_update_procedure()
            log(INFO, "All selected clients trained.")
            weight_list = [(v["params"], v["train_instances"]) for k, v in self.updates_received.items()]
            self.global_weights = self._aggregate_models(weight_list)
            self._load_global_weights()
            self.updates_received = {}
            self.phase = "GLOBAL_EVAL"
            self._notify_pending_clients()
        return True


    def _notify_all_stop(self):
        """Acorda TODOS os clientes na fila de espera e manda parar"""
        log(WARNING, f"Sending stop signal to {len(self.pending_messages)} waiting.")
        for msg in self.pending_messages:
            # Envia a ordem de parada
            content = {"action": "stop", "data": {"architecture": self.global_model, "weights": self.global_weights}}
            msg.trigger_delayed_response(content)

        # Limpa a lista
        self.pending_messages = []

    def _dump_client_latents(self):
        """Despeja as assinaturas latentes recebidas, uma vez, ao fim do INITIAL_EVAL.

        Os latentes sao calculados UMA unica vez (no INITIAL_EVAL) e vivem so na memoria do
        servidor: sem este despejo, o clustering de uma simulacao nao e reproduzivel depois, e
        nao da para reanalisar a selecao offline sem reexecutar tudo."""
        latents = {cid: v["latent_space"] for cid, v in self.registered_clients.items()
                   if isinstance(v, dict) and "latent_space" in v}
        if not latents:
            return
        mkdir_if_not_exists(f'{self.run_dir}/logs/{self.model_name}/')
        path = f'{self.run_dir}/logs/{self.model_name}/client_latents.pkl'
        try:
            with open(path, "wb") as f:
                pickle.dump({"seed": self.seed,
                             "strategy": repr(self.selection_strategy),
                             "latents": latents}, f)
            log(INFO, f"Client latent signatures saved on {path} ({len(latents)} clients)")
        except Exception as e:
            log(ERROR, f"Failed to dump client latents: {e}")

    def _append_selection_log(self):
        """Persiste em JSON Lines as entradas novas do `selection_log` da estrategia.

        Incremental, como o ledger da blockchain: uma linha por chamada de `select()`, com a
        metrica vencedora, o custo, a janela semanal e os rotulos de cluster por cliente.
        Devolve as entradas novas."""
        entries = getattr(self.selection_strategy, "selection_log", None)
        if not entries:
            return []
        new_entries = entries[self._selection_log_written:]
        self._selection_log_written = len(entries)
        if not new_entries:
            return []
        mkdir_if_not_exists(f'{self.run_dir}/logs/{self.model_name}/')
        path = f'{self.run_dir}/logs/{self.model_name}/selection_log.jsonl'
        try:
            with open(path, 'a') as f:
                for entry in new_entries:
                    f.write(json.dumps({**entry, "fl_round": self.current_round}) + "\n")
        except Exception as e:
            log(ERROR, f"Failed to append selection log: {e}")
        return new_entries

    def _start_training_phase(self):
        """Sorteia os clientes que vão participar desta rodada de treino."""
        self.selected_clients = set(
            self.selection_strategy.select(self.registered_clients, self.clients_per_round)
        )

        if self.enable_notifications:
            send_webhook_notification(
                f"FL round {self.current_round + 1}/{self.max_rounds} started — "
                f"selected clients: {sorted(self.selected_clients)}"
            )

        selection_log = {"server/round": self.current_round}

        new_entries = self._append_selection_log()
        last = new_entries[-1] if new_entries else None
        if last is not None and last.get("metric") is not None:
            log(INFO, f"Selecao da rodada {self.current_round}: janela={last['week_key']}, "
                      f"metrica={last['metric']}, custo normalizado={last['normalized_cost']:.4f}")
        elif last is not None and last.get("fallback") is not None:
            log(WARNING, f"Selecao da rodada {self.current_round} caiu em fallback: {last['fallback']}")
        self.history["client_selection"].append({"round": self.current_round,
                                                 "clients": list(self.selected_clients),
                                                 "selection": last})
        for cid in self.registered_clients.keys():
            selection_log[f"selection/client_{cid}"] = 1 if cid in self.selected_clients else 0

        self.phase = "TRAINING"

        self._wlog(selection_log)

        log(INFO, f"Starting round {self.current_round}...")
        log(INFO, f"Clients selected: {self.selected_clients}")
        self._notify_pending_clients()


    def _notify_pending_clients(self):
        """Acorda os clientes em Long Polling para a próxima tarefa."""
        log(INFO, f"Waking up {len(self.pending_messages)} clients...")
        temp_list = self.pending_messages[:]
        self.pending_messages = []
        for msg in temp_list:
            # Pegamos o ID do cliente que está associado a esta conexão
            # (Assumindo que você passou o client_id na request de check_in)
            client_id = msg.request['content'].get("client_id")

            # Reavaliamos a tarefa para este cliente específico
            task, data = self.check_task(client_id, msg)
            log(INFO, f"Telling client {client_id} to {task}")
            if task != "defer":
                # CHAMADA CRUCIAL: Envia os dados para o socket que estava esperando
                msg.trigger_delayed_response({"action": task, "data": data})

    def _aggregate_models(self, weights_list: List[Tuple[List[np.ndarray], int]]):
        # Os agregadores com estado (fedadam, fedyogi, fedadagrad, fedavgm, fednova) esperam o
        # modelo anterior como lista de arrays; antes recebiam o nn.Module.
        new_weights = self.aggr_strategy.aggregate(weights_list, self.global_weights)
        return new_weights
