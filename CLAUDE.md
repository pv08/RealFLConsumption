# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RealFLConsumption is a federated learning (FL) simulation framework for energy consumption forecasting. It uses the **Pecan Street dataset** (15-minute resolution smart meter data) from four locations: `austin`, `california`, `newyork`, `puertorico` (~23–25 clients each). The FL system is built on **raw Python TCP sockets with a long-polling protocol** — there is no gRPC/Flower/PySyft dependency; the coordination logic is hand-rolled.

The user refers to the transport as "websocket" communication, but the actual implementation is a custom binary protocol over `socket` + `selectors` (see Communication Layer below).

## Commands

### Install dependencies
```bash
pip install -r requirements.txt
```

### Data preparation (CSV → NumPy, required before any training)
```bash
# One client
python migrate_data_numpy.py --loc austin --filter_bs 661 \
  --data_path "dataset/pecanstreet/15min/austin/train/" \
  --test_path "dataset/pecanstreet/15min/austin/test/"

# All clients for a location (valid: austin | newyork | california | puertorico)
bash migrate_to_numpy.sh --loc austin
```
This produces per-client `{cid}-{train,val,test}-{X,y}.npy` files plus `{cid}_metadata.pkl` (holds pickled `x_scaler`/`y_scaler` and `input_dim`/`output_dim`).

### Run a simulation locally (server + one process per client)
```bash
# Terminal 1 — server
python app-server.py \
  --required_clients 5 \
  --clients_per_round 3 \
  --max_rounds 10 \
  --client_strategy random \      # or: all | committee (+ --committee_file) | fixed-representativeness | weekly-representativeness
  --aggregation fedavg            # or: avg | medianavg | fedprox | fedadagrad | fedyogi | fedadam | fedavgm
  # add --optimize_clients to enable per-client Optuna hyperparameter search

# Terminal 2..N — one client per process (change --filter_bs each time)
python app-client.py \
  --filter_bs 661 \
  --model_name lstm \             # or: rnn | gru | cnn
  --loc austin \
  --epochs 10 \
  --data_path "dataset/pecanstreet/15min/austin/train/" \
  --test_path "dataset/pecanstreet/15min/austin/test/"
```
`required_clients` gates the start of training; `clients_per_round` is how many the selection strategy picks per round. The server process exits by itself once the simulation is over **and** every required client has returned its final test results.

### Generate a Docker Compose cluster (server + all clients as GPU services)
```bash
python generate_simulation.py --loc austin --model_name lstm \
  --max_rounds 10 --epochs 200 --clients_per_round 5 [--optimize_clients] \
  [--client_strategy all] \
  [--client_strategy committee --latent_dim 2 [--committee_distance euclidean-squared] [--signature test_curve] | --committee_file <json>]
# writes docker-compose.gpu.<model>.<loc>.<tag>.seed<seed>.yml  (tag = random | all | committee_ld<d>_<dist>_<sig>)

docker compose -f docker-compose.gpu.lstm.austin.random.seed0.yml up --build

# batch: one simulation per (loc x ld x model), same client seed per model across loc/ld/strategies
bash run_all_models.sh -loc austin [california ...] [-models rnn lstm gru] [-strategy random|all|committee] [-latent_dim 2 8 16 32 64 96] \
  [-committee_distance euclidean-squared] [-signature test_curve] [-server_seed <n>|same] \
  [-epochs 200] [-clients_per_round 5] [-max_rounds 10] [-gpu_slots 1] [-notify] [-wandb]
```
`generate_simulation.py` reads the client id list per location from `get_available_clients_location()` in `src/utils/functions.py` and sets `--required_clients` to the full list size. It passes the server a per-run `--run_dir etc/fl/<loc>/<tag>/cseed<c>-sseed<s>` (see Output Structure). With `all`, `generate_simulation.py` replaces `--clients_per_round` with the location's client count (california 23, the others 25) and the server's `AllSelection` trains every registered client every round; `run_all_models.sh -strategy all` still builds the client seed from `-clients_per_round`, so an `all` run shares the client seed of the `random`/`committee` runs of the same model. `run_all_models.sh` gives each model the client seed `<clients_per_round><epochs><max_rounds> + idx` with idx = position in `rnn lstm gru cnn` (1-based) — the same seeds as before `-models` existed. Without `-server_seed`, `generate_simulation.py` draws a random server seed (global init + random selection), so committees of different ld also differ in their initial global model; `-server_seed same` sets it equal to the client seed.

### Optuna dashboard (only relevant with --optimize_clients)
```bash
optuna-dashboard sqlite:///optuna_db/fl_simulation_<ModelName>.db
```

There is **no test suite, linter, or build step** in this repo — validation is done by running a simulation end-to-end.

## Architecture

### Communication Layer (`src/comm/`)

Server (`libserver.Message`) and clients (`libclient.Message`) talk over raw TCP using a custom framing: `ProtoHeader (2-byte big-endian length) + pickled JSON-header + pickled payload`. **Everything is serialized with `pickle`** (numpy arrays, torch state, dicts all flow directly).

**Long-polling is the core coordination primitive.** When a client checks in and the server has no task ready (waiting for more clients, or a round hasn't started), the server returns `task == "defer"` and **holds the TCP connection open without replying**. Connections are parked in `FLServerState.pending_messages`. When state changes, `_notify_pending_clients()` / `_notify_all_stop()` re-evaluate each parked connection and push the response via `trigger_delayed_response()`. There are **no threads and no asyncio** — a single-threaded `selectors.DefaultSelector` loop (`app-server.py:main`) drives non-blocking I/O for every connection.

The client side (`app-client.py:send_and_wait`) is fully **synchronous**: it opens a fresh connection per request and blocks its own selector loop until a response arrives.

### FL Orchestration (`src/fl_manager.py`)

`FLServerState` is the single shared state machine. All connections mutate it. It advances through four phases:

```
WAITING_CLIENTS → INITIAL_EVAL → TRAINING → GLOBAL_EVAL → (loop to TRAINING, or stop)
```

- **WAITING_CLIENTS** — defers everyone until `required_clients` have registered; then builds the global model architecture from the first client's reported dims.
- **INITIAL_EVAL** — every client evaluates the randomly-initialized global model. For `TimeVAE`-based selection, clients additionally return a latent-space signature here.
- **TRAINING** — the selection strategy picks `clients_per_round`; selected clients get global weights (+ Optuna hparams if enabled) and train locally; non-selected clients are deferred.
- **GLOBAL_EVAL** — all clients evaluate the freshly aggregated model; then either a new round starts or `max_rounds` is hit and `stop` is broadcast.

The `check_task(client_id, message_obj)` method is the router that maps `(phase, client_id)` → one of `"defer" | "evaluate" | "train" | "stop"`. Every client update is passed through the **Blockchain ledger** (`src/structure/blockchain.py`): a SHA-256 hashed directly over each weight array's raw bytes (no pickling) is checked against seen hashes to reject duplicate/replay contributions before aggregation. The ledger itself is appended to incrementally as JSON Lines, not rewritten in full on every block.

### Client Learning (`src/client_learning.py`, `src/utils/process_executor.py`)

`ClientLearning` owns local training, evaluation, final test, and TimeVAE latent extraction. Training and evaluation are launched in **isolated subprocesses** via `ProcessExecutor` (`torch.multiprocessing` with the `spawn` context) so CUDA memory is fully reclaimed between rounds. Results are returned through a `mp.Queue`.

**GPU slot arbitration** (`src/utils/gpu_lock.py`): a file-lock mutex (`fcntl.flock` on `<lock_dir>/gpu_{i}.lock`) serializes CUDA work across co-located client processes. Slot count = `--gpu_slots`. The default `lock_dir` is `/app/lock_dir` (a Docker path) — running locally outside Docker requires that path to be writable or the default changed.

### Client Selection Strategies (`src/base/selection_strategy.py`)

| CLI value | Class | Behavior |
|---|---|---|
| `random` | `RandomSelection` | Uniform random sample each round |
| `all` | `AllSelection` | Every registered client trains every round (no selection); the server refuses `--clients_per_round` ≠ `--required_clients` |
| `committee` | `CommitteeSelection` | **The thesis flow.** Always the same representatives, read from the `cluster_latents.py` JSON (`--committee_file`); no latents requested, no re-clustering, no checking of the committee during the run (decided 2026-12-19) |
| `fixed-representativeness` | `TimeVAE` | Cluster clients by latent signature **once**, cache the committee permanently |
| `weekly-representativeness` | `TimeVAEWeeklyRepresentativeSelection` | Re-cluster every `rounds_per_week` rounds |

TimeVAE strategies sweep 8 distance metrics (euclidean, squared-euclidean, manhattan, cosine, hassanat, minkowski, chebyshev, canberra) and pick the one with the best **bootstrap centroid stability** (`BaseClustering.centroid_stability` in `src/base/clustering.py`), then take the medoid of each cluster as its representative. `BaseClustering` wraps agglomerative clustering on a precomputed distance matrix and enforces `min_cluster_size` by stealing members from larger clusters.

#### Fixed committee from the offline clustering (`committee`) — the thesis flow

`cluster_latents.py` writes `etc/TimeVAE/<loc>/results/clusters/representative_in_<k>_clusters_ld<d>_<dist>_<sig>.json`; `CommitteeSelection` (`selection_strategy.py`) loads it and returns the `cluster_representative` clients **every round**. All clients still register, evaluate every round (INITIAL_EVAL/GLOBAL_EVAL) and run the final test — only the committee trains; the rest long-poll through TRAINING. The class name has no `"TimeVAE"`, so `check_task` never sets `req_latent_space` and clients do not train a selection VAE. Cids are compared as strings (`--filter_bs` arrives as a string, JSON keys are strings).

Fail-loud checks, all raising `CommitteeError`: missing file / no `clients` key / no representative (construction); `--clients_per_round` ≠ number of representatives (`validate`, at server start); a representative not registered, or a registered client absent from the file (first `select`, i.e. end of INITIAL_EVAL). `app-server.py` re-raises `CommitteeError` from the selector loop — every other exception there only closes the offending connection, which would leave the server waiting forever. `generate_simulation.py --client_strategy committee` runs the same checks (plus `meta.loc` = `--loc`, and the file must be under `etc/`, the only thing mounted) **before** any container starts. The run records `history["committee"]` (file, representatives, labels, the JSON's `meta`: ld, distance, signature, generator config) and one `selection_log.jsonl` line per round with the labels and ld. Test: `python tools/test_committee_selection.py` (CPU, fake clients).

#### TimeVAE selection — end-to-end flow

Both TimeVAE strategies (`fixed-representativeness`, `weekly-representativeness`) hinge on a **per-client latent signature** produced once, during `INITIAL_EVAL`:

1. **Server → client.** During `INITIAL_EVAL`, `check_task` sets `req_latent_space=True` (because the strategy class name contains `"TimeVAE"`) and `latent_mode` (`"weekly"` iff the strategy is `TimeVAEWeeklyRepresentativeSelection`, else `"fixed"`) in the `evaluate` payload.
2. **Client trains/loads a per-client TimeVAE.** `ClientLearning.get_latent_space(latent_dim, timevae_epochs, mode, samples_per_week)` (run inside the isolated evaluate subprocess, under `GPULock`) looks for a cached checkpoint at `etc/TimeVAE/<loc>/ckpt/<cid>-latent_dim_<d>.pth`. If missing it trains a TimeVAE (`train_timevae`, a proper `for epoch in range(timevae_epochs)` loop, AdamW + `ReduceLROnPlateau`, best-by-val-loss) and saves it; otherwise it loads it. The forecasting model is never used here — TimeVAE is only for signatures.
3. **Client emits the signature** from the encoder's `z_mean` over its (chronologically-ordered) training windows:
   - `mode="fixed"` → a single flat mean vector.
   - `mode="weekly"` → a dict `{f"week_{i}": mean_vector}`, slicing the ordered windows into consecutive blocks of `samples_per_week` (default 672 = 7 days × 96 steps/day at 15 min).
4. **Server clusters and selects.** `receive_metrics` pops `latent_space` into `registered_clients[cid]`. `_start_training_phase` calls `selection_strategy.select(registered_clients, clients_per_round)`, which builds `X_latents`, sweeps the 8 metrics for best centroid stability, clusters into `clients_per_round` clusters, and returns one **medoid** per cluster. Selected clients get `train`; the rest stay long-polling.
   - `fixed` caches the committee **permanently** (computed once, round 0).
   - `weekly` recomputes per window: `week_idx = ((round_counter-1)//rounds_per_week)+1`, clamped to the max week index actually present in the clients' dicts (so late rounds saturate on the last week instead of falling back to random), and re-clusters when the window changes.

**Relevant flags.** Server: `--client_strategy {fixed,weekly}-representativeness`, `--min_cluster_size`, `--rounds_per_week` (weekly only). Client: `--latent_dim`, `--timevae_epochs`, `--hidden_dims`, `--samples_per_week` (weekly only), `--reconstruction_wt`, `--trend_poly`, `--use_residual_conn`.

**Caveats / recommended values.**
- The client-side defaults are intentionally tiny for smoke tests (`--timevae_epochs 1`, `--hidden_dims [2,4,8]`, `--latent_dim 8`); for meaningful signatures pass e.g. `--timevae_epochs 50 --hidden_dims 128,256,512`. (Note `--hidden_dims` uses argparse `type=list`, so a CLI string is split per-character — set the default in code or pass a real list.) **The reference repo's own default is `[50,100,200]`, not `[128,256,512]`** — worth sweeping both.
- **All clients must use the same `--latent_dim`** — it is the clustering space dimension and must match across clients.
- The **selection** checkpoint filename encodes only `latent_dim`, **not** `hidden_dims`/`trend_poly`/etc. Changing the TimeVAE architecture while keeping the same `latent_dim` will make `load_state_dict(strict=True)` fail against a stale cached checkpoint — **clear `etc/TimeVAE/<loc>/ckpt/` when you change the architecture.** (The *generative* checkpoints no longer have this problem: they are verified against a sidecar `-config.json` — see "Checkpoints" below.)
- Signatures are only collected at `INITIAL_EVAL`; weekly re-clustering reuses those once-computed per-week vectors (it does not re-extract latents mid-simulation).

#### TimeVAE generative evaluation (TSTR / TRTS) — `eval_timevae.py`

A **standalone, offline, per-client** script (`eval_timevae.py`, repo root) that assesses how good the TimeVAE is as a **generative** model, independent of the FL loop. Two frameworks:
- **TSTR** (Train-on-Synthetic, Test-on-Real): fit a generator on real train data, sample synthetic windows, train a forecaster on them, and evaluate on the **real test set**. Measures whether generated data can train a useful model.
- **TRTS** (Train-on-Real, Test-on-Synthetic): train a forecaster on real train data and evaluate it on **synthetic** windows (generator fit on real test data). Measures whether a real-trained model performs on generated data.

**Generative representation (replaces the reference repo's `concat_X_y` hack).** The reference appended the scalar target `y` as a constant 45th channel repeated across all lags — degenerate (the VAE sees a flat line) and redundant (`consumption` is already a channel of `X`). Instead, the generator here models a window of the **real** multivariate series of length `num_lags + output_dim` (97) over the `input_dim` (44) real channels. Synthetic `X`/`y` are then split **by time**: `X_syn = W[:, :num_lags]`, `y_syn = W[:, num_lags:, cons_idx]`. The 97-step windows are stitched from consecutive real windows (`W[i] = concat(X[i], X[i+1][-1:])`, exploiting stride-1 overlap) so the extra step carries **real** features — nothing fabricated. `cons_idx` (the consumption channel, index 40 for austin) is derived robustly by the exact match `X[i,-1,c] == y[i-1]`. All of this lives in `ClientLearning`: `_derive_consumption_index`, `_stitch_windows`, `build_generative_windows`, `train_generative_timevae`, `sample_synthetic`.

**Generation is by prior sampling** (`z ~ N(0, I) → decoder(z)`), not reconstruction — truly novel windows. The regressor reuses `ClientLearning` (`get_model`/`train`/`test`/`accumulate_metrics`/`inverse_transform_test`).

**Configurable VAE training.** `ClientLearning.train_timevae` takes `lr`, `beta` (β-VAE KL weight), `kl_anneal_epochs` (linearly ramp KL 0→beta to avoid prior collapse/spread), and `reconstruction_wt`. Defaults (`lr=1e-3, beta=1.0, kl_anneal_epochs=0, reconstruction_wt=None→args`) reproduce the selection-VAE behavior exactly. `best_model` is selected by validation loss evaluated at the **final** beta (fair across annealing epochs).

**Hyperparameter optimization (Optuna, per-client).** `ClientLearning.optimize_generative_timevae` runs a per-client study (`gen_study_<cid>_<split>` in `optuna_db/timevae_generation_<loc>.db`) searching `latent_dim ∈ {8,16,32,64}`, `lr`, `reconstruction_wt`, `beta`, and `kl_anneal_frac`. The **objective is a TSTR-style real-validation MSE**: each trial trains the generator (reduced epochs, no cache), prior-samples synthetic, trains a quick regressor on it, and evaluates on the **real val set** (`_tstr_val_score`) — this penalizes both poor reconstruction and a degenerate prior. The regressor's `best_model` is picked on an **inner split of the synthetic data**, so the real val set is used only for scoring (it used to do both, making the objective optimistic). The search space also covers `mean_time_wt`/`mean_feat_wt` separately and `cons_wt` (consumption channel weight). The best config is retrained for full epochs and cached with a `-opt` tag; best params are written to `etc/TimeVAE/<loc>/logs/<cid>-gen-<split>-opt-best_params.json`. Enable via `--optimize` in `eval_timevae.py`.

**Generator train/val split.** `_generative_loaders` shuffles before holding out 20% (seeded by `args.seed`), matching the reference's `split_data(shuffle=True)`. It used to take the chronological tail, so the generator never saw the most recent period and its val loss came from a different regime — which biased both `best_model` selection and the HPO. `eval_timevae.py` pins it on (`gen_val_shuffle=True` in `GENERATOR_FIXED`); the `--no_gen_val_shuffle` flag that restored the old behavior was retired.

**Diagnostic plots (`src/utils/graphs.py`).** `plot_baseline_vs_opt` (2×2: target curve real vs reconstructed with MSE/Pearson r, marginal distribution, mean ±1σ profile, individual windows) and `plot_loss_ablation` (1×2) compare two generators on the same client/split; both build on `reconstruct_windows` (deterministic, decodes `z_mean`), `prior_windows`, and `to_kw`. `plot_tsne` ports the reference's `visualize_and_save_tsne` — real windows vs prior samples in t-SNE space; unlike the reference it defaults to the **consumption channel only** (`channel=None` reproduces the reference's mean over all channels, which with 44 channels dilutes the one that matters). `plot_pca` uses the **same points** (shared `_projection_inputs`: same sampling, seed and channel reduction) but fits PCA **on the real windows only** and projects the prior into that space (TimeGAN convention), so the axes are the real data's main directions and a shifted/shrunk prior shows up as such; explained variance (of the real) is on the axis labels. `eval_timevae.py --plots` writes both, `<cid>_{tsne,pca}_<split>_{consumption,meanchannels}[_opt][_h<d>]_ld<d>.png`; `--tsne_max_samples` caps both. Output goes to `etc/TimeVAE/<loc>/results/plots/`.

**Checkpoints.** The generative TimeVAE is cached separately from the selection one, at `etc/TimeVAE/<loc>/ckpt/<cid>-gen-<split><tag>[-h<days>]-ld<d>.pth` (`split` ∈ `train`/`test`; `tag` empty or `-opt`; `-h<days>` only with `--gen_holdout_days`), with `seq_len = num_lags + output_dim` (97) vs the selection VAE's `seq_len = num_lags` (96) — they are **not** interchangeable. The name does **not** identify the whole config (the `<hash8>` suffix was dropped on 2026-12-14). Instead, the full config — everything that changes the resulting weights (latent_dim, epochs, seed, hidden_dims, seq_len, channel weights, all loss weights, batch size, window options, gen_channels/cond_dim, holdout) — is written to `etc/TimeVAE/<loc>/logs/<same-stem>-config.json`, and a cached checkpoint is loaded **only if that file equals the requested config**; otherwise the generator is retrained and the file overwritten (the log names the differing keys). Consequence: one file per (client, split, ld, holdout) — a run with another seed/epochs/loss replaces the previous generator instead of coexisting with it. Generators cached under the old `…-cond-ld<d>-<hash8>.pth` names are no longer found. The **selection** VAE keeps the hash in its name (`<cid>-sel[-cond]-ld<d>-<hash8>.pth`), so that changing its config never silently reloads a stale checkpoint; it is trained only by the simulation (`get_latent_space`, at `INITIAL_EVAL`). The offline pre-training script (`pretrain_selection_vae.py`) and `eval_selection.py` were removed on 2026-12-14 — offline signatures now come from the generator, see "Latent signatures" below. Pre-hash checkpoints named `<cid>-gen-<split><tag>-latent_dim_<d>.pth` are **never** loaded by `eval_timevae.py` (`allow_legacy_ckpt=False` is pinned in `GENERATOR_FIXED`); `ClientLearning` still has the opt-in fallback, but no generative entry point turns it on. Metrics (scaled + inverse-transformed) are written to `etc/TimeVAE/<loc>/results/<Model>/` — naming below, under "single supported generator configuration".

**Channel weighting — the dominant knob.** The generator models all `input_dim` (44) channels and the reconstruction loss sums uniformly over `97 × 44 = 4268` elements, so **consumption gets ~1% of the objective** (measured: 1.11%, rank 25/44). The single most expensive channel is `minute` at **16.4%** — a deterministic 4-value sawtooth. Of the 44 channels, ~30 are weather and 8 are deterministic calendar fields. `--channel_wt "consumption=20,generation=5"` reweights the loss per channel (unnamed channels stay at 1.0). Measured at a matched 20-epoch budget: consumption MSE 0.02484 → 0.02000 (R² vs mean 0.727 → 0.780), generation 0.02459 → 0.01897, other channels 0.02213 → 0.02973, `minute` 0.129 → 0.362 — capacity moves off the channels nobody needs. **Note the share of the unweighted error is a misleading metric** (it falls when consumption improves and the rest degrades); compare absolute per-channel MSE.

Channel names come from `ClientLearning.channel_names()`: the window channel index maps to `x_scaler.feature_names_in_` **reversed** (`canal_j ↔ feature_names_in_[F-1-j]`), because `Processing.generate_time_lags` reverses columns before `to_timeseries_rep`. A constructor-time assertion cross-checks `channel_index("consumption")` against `_derive_consumption_index()` and fails loudly if the preprocessing order ever changes.

**Reconstruction loss terms.** `mean_axis_wt` used to weight **both** mean-matching terms; they are now independent — `--mean_feat_wt` (reduces `dim=2`, keeps the time axis; the term the reference **enables**) and `--mean_time_wt` (reduces `dim=1`; the term the reference leaves **commented out**, since a flat reconstruction at the right level satisfies it). Generative default is the reference's (`mean_time_wt=0, mean_feat_wt=1`). The legacy `--mean_axis_wt` (one value for both) was removed from `eval_timevae.py`; it survives only on the selection side (`app-client.py`). The **selection** VAE keeps `1.0/1.0` and is bit-for-bit unchanged (verified numerically, including the summation order).

**Trend/Seasonal are now real layers.** They used to be instantiated inside `TimeVAEDecoder.forward()` (a bug inherited from the reference): fresh random weights every call, never registered as parameters, never trained, never saved. With the defaults (`trend_poly=0`, `custom_seas=None`) it stayed latent and the model was effectively `level + residual conv` — a plain conv VAE, **not** TimeVAE. They are built in `__init__` now, so `trend_poly > 0` and `custom_seas` actually work. Caveat: `SeasonalLayer` indexes by **position in the window**, so it only means "time of day" with `align_to_day`. On the **generative** side they are off and no longer exposed (the only variant that used them was retired: `trend_poly=0`, `custom_seas=None` in `GENERATOR_FIXED`); the layers stay in the model, and the selection VAE still exposes `--trend_poly`/`--custom_seas` in `app-client.py`.

**Window sampling.** `window_stride` / `align_to_day` (in `ClientLearning._subsample_windows`) control which stitched windows are kept. `eval_timevae.py` pins them to `1` / `False` (all windows); the flags were retired with the trend/seasonality variant. Background, if they are ever revived: `--align_to_day` selects windows starting at 00:00 **by predicate** on the `hour`/`minute` channels, not by arithmetic stride — client 661's series has a discontinuity (one 92-step gap), so `W[start::96]` drifts out of phase (only 114/325 windows landed at midnight; by predicate it is 325/325). Cost: 31,248 → 325 training windows.

**Conditional generation (`--gen_channels`) — the only supported generator.** The decoder models only the 6 endogenous meter channels (`consumption`, `generation`, `leg1v`, `leg2v`, `prev_consumption`, `consumption_change`) and is **conditioned** on the other 38 (30 weather + 8 calendar), which are exogenous or deterministic. `ConditionEncoder` (`inner_layers.py`) compresses the exogenous slice to a `--cond_dim` (32) vector; the decoder sub-layers are built with `latent_dim + cond_dim` and receive `cat([z, c])`, so **no sub-layer changed**. At sampling time the context comes from a real window (cycled through a seeded permutation so every context is used before any repeats) and the output is reassembled to the full 44 channels — everything downstream keeps the same shape. `--gen_channels` must include `consumption` (else `y_syn` would be copied from real data) and cannot cover all channels; both fail loudly. `TimeVAE(gen_idx=None)` is the unconditional model, byte-identical to before; `eval_timevae.py` refuses `--gen_channels none` (the unconditional generator was retired), but the model keeps the path because the selection VAE uses it under `--sel_channels none`. The **selection** VAE is otherwise untouched (`app-client.py` has its own parser and never sets these flags).

**Held-out evaluation (`--gen_holdout_days`).** Reserves the last N days of the train+val series and excludes them from `build_generative_windows`, **plus a `seq_len-1` window buffer** — without the buffer the last training window shares 96 of 97 steps with the first reserved one. This matters more than it sounds: evaluating on the generator's own random 80/20 split showed a memorisation gap of only +0.09/+0.17, while the contiguous block showed reconstruction degrading **10–17×** (r 0.96 → 0.60/0.66). Random splits over stride-1 windows cannot measure generalisation. Measured on the block, **resampling real training windows (W1 = 0.382) beats both generators (0.478 / 0.624)** — the generator does not beat the trivial baseline on an unseen period. Off by default (0), since training on everything is the operational config; turn it on to evaluate.

**Flags.** Core: `--loc --filter_bs --model_name --mode {TSTR,TRTS,both,baseline,latent} --latent_dim --timevae_epochs --n_synthetic --hidden_dims --r_epochs --r_batch_size --batch_size`. Generator training: `--gen_lr --beta --kl_anneal_frac --reconstruction_wt --channel_wt --mean_time_wt --mean_feat_wt --var_wt --grad_wt`. Conditional/held-out: `--gen_channels --cond_dim --gen_holdout_days`. Latent: `--no_latents --min_week_windows --latent_x_samples`. GPU arbitration: `--gpu_slots --lock_dir` (below). Without CUDA the script aborts in `parse_args` (a container that lost the GPU used to fall back to CPU silently); `--allow_cpu` permits it on purpose. Each phase logs its device (`log_device`, in `run_phase_body`, so the GPU name — which needs a CUDA context — is only queried in the process that uses it, not in the parent waiting on the lock).

**Latent signatures (`--mode latent`).** The **same** train-split generator that TSTR evaluates also produces the client's latent signature — one model per client, no separate selection VAE in this flow (it is a *different* model from the simulation's `-sel` VAE: 97-step windows incl. the target, vs 96). Phase `latent` (`eval_timevae.run_latent`, dispatched like the other phases, so it runs under `GPULock` with `--gpu_slots`) runs automatically after TSTR (`--mode TSTR|both`, skip with `--no_latents`), or alone with `--mode latent` (trains the generator if missing, no regressor). It loads the generator from cache, encodes `build_generative_windows("train")` (the windows it trained on; holdout excluded) and writes:
- `etc/TimeVAE/<loc>/latents/<cid>[_opt][_h<d>]_ld<d>.pkl` — `fixed` (mean `z_mean`), `weekly` (`{"week_<n>": mean}`), the per-window `z_mean` + `week_of_year` (to re-aggregate without retraining), and the generator's `config`/`ckpt` (`train_generative_timevae` attaches `gen_config`/`ckpt_path` to the model it returns); plus, for the reference-repo clustering products, the **test-day** windows encoded by this train generator (`test_z_mean`, `test_z_log_var`, `test_week_of_year`), the test target real vs reconstructed (`y_true`/`y_generated`, scaled, step `num_lags`) and `--latent_x_samples` (100) evenly spaced train windows real vs reconstructed (`x_true`/`x_generated`, `x_idx`). None of these enter the checkpoint config, so re-running `--mode latent` on cached generators adds them without retraining;
- `etc/TimeVAE/<loc>/results/latent/<cid>[_opt][_h<d>]_LATENT_metrics_ld<d>.csv` — active units (var(`z_mean`) > 0.01), KL, consumption reconstruction MSE/r in-sample and on the test day, and the **z effect** (output variation when only z changes, context fixed): the posterior-collapse alarm, which reconstruction metrics do not show.

**Weeks are calendar weeks**, not index blocks: `ClientLearning.calendar_week` reads `week_of_year` at the last input step (inverse-scaled). Clients have different window counts (gaps removed; austin ~30.1k–31.3k), so "block N of 672 windows" falls on different dates per client. Val follows train chronologically (week 42 → 47 on 661); `year` is constant. Weeks with fewer than `--min_week_windows` (336) windows are dropped. Measured on 661/8156 (ld8, 200 epochs): 47 weeks, the fixed signature's norm is ~0.06 std(z) — the KL pulls each client's mean `z_mean` to ~0, so **the fixed signature carries almost nothing; use the weekly one**.

**Clustering is not part of the training flow** (decided 2026-12-14: the scripts only train and extract). It runs afterwards, on CPU, with **`cluster_latents.py`** (added 2026-12-19), which reproduces every product of the reference repo (FederatedLearning-Consumption-Forecasting: `timevae_generate_latents.py` + `clustering.py` + its notebooks). For each `--latent_dims` (default `2 8 16 32 64 96`, the reference sweep) × each of the 8 distances: agglomerative clustering on the precomputed matrix (`--linkage average`), `--n_clusters 5`, `--min_cluster_size 3`, bootstrap centroid stability (`--n_bootstrap 100`), silhouette/CH/DB and medoid representatives. `--signature`: `test_curve` (default, the reference's: test-day `z_mean` per window averaged over the latent dims, ~95 values; the reference used the *sampled* z), `test_full` (no averaging), `weekly_concat` (train weekly means concatenated — no test data), `fixed` (≈0, see below). Missing ld/clients/old `.pkl` without the test fields are listed and skipped (`failed_cids_*.json`), never fatal; an ld with fewer than `n_clusters × min_cluster_size` usable clients is skipped. Outputs in `etc/TimeVAE/<loc>/results/clusters/` with `{tag} = {suffix}_<signature>[_legacy]`: `latent_dimensions_evaluation_<dist>{tag}_k<k>.csv` (reference columns first, plus `cids` — the order the `clusters` labels refer to — and `normalized_cost`), `..._all_metrics{tag}_k<k>.csv`, `client_latents_by_dim_<loc>{tag}.pkl`, `failed_cids_<loc>{tag}.json`, the **fixed committee** `representative_in_<k>_clusters_ld<d>_<dist>{tag}.json` (`{"meta": …, "clients": {cid: {cluster, cluster_representative}}}` — the reference's `TimeVAEClientManager` format under `clients`; distance from `--committee_distance`, default `euclidean-squared` as the reference chose by hand, `auto` = the simulation's min-normalized-cost criterion), and figures in `imgs/` (`--fig_formats png pdf eps`, `--no_plots`; code in `src/utils/cluster_graphs.py`): silhouette radar (distance × ld), stability-vs-silhouette trade-off over ld, PCA of the signatures with representatives, KDE of real consumption per latent cluster, PCA/t-SNE real vs reconstructed for the committee (`--x_channel consumption` by default; `mean` is the reference's but hides the error, since the conditional generator copies the 38 exogenous channels), y real vs generated grid, KDE real vs generated grid, and the real-data KMeans baseline (`pdf_by_cluster_reals`, silhouettes for `--real_k_range 2 3 4 5` in `real_data_clustering_silhouette_<loc>.csv`). `--legacy_stability` reproduces the reference's stability (euclidean `cdist` cost, cosine as similarity, hassanat without the negative branch). The weekly-window functions of `src/base/latent_clustering.py` (`cluster_signatures`/`summarize`/`save_outputs`, Jaccard between weeks) remain a library with no entry point. Workflow on the training server: train, then `bash run_all_timevae.sh -loc <loc> -models lstm -mode latent -latent_dim <d>` for each ld with the training flags (re-extracts from cache, seconds per client), then `python cluster_latents.py --loc <loc>`. Batch driver: `bash run_all_clustering.sh [-loc …] [-signatures …] [-committee_distance <dist>|auto …] [-latent_dims …] [-suffix …] [-no_plots] [-notify]` (default: the 4 locations × `test_curve` × the 8 distances). It loops over committee distances because one `cluster_latents.py` run writes the CSVs of all 8 distances but the committee JSON and the figures for only one. There is no model loop, because the signatures do not depend on the regressor. A location with no `.pkl` is SKIPPED, and each run's log goes to `results/clusters/logs/`.

**Caveat — the per-client latent spaces are not aligned (decided to accept on 2026-12-14).** Each client trains its own VAE, and the N(0, I) prior is rotation-invariant, so each model's latent axes are arbitrary. Measured (ld8): the same client with another seed was *farther* from itself (0.586) than from another client (0.334); passing both clients through **one** encoder separated them 2.7×. Distances between signatures of different clients therefore partly reflect initialization. Clustering them is still planned; a shared latent space (e.g. a federated TimeVAE) is the known fix if the committees turn out unstable.

**Running many clients in parallel (`--gpu_slots`).** `eval_timevae.py` is one client per invocation, so evaluating a whole location means many concurrent processes on one GPU. It reuses the FL simulation's mechanism: with `--gpu_slots N` (N ≥ 1) each **phase** — `optimize`, `TSTR`, `TRTS`, `baseline`, `plots` — runs in an isolated `spawn` subprocess (`ProcessExecutor.run_timevae_phase`) held by a `GPULock`, so only N runs touch the GPU at a time and CUDA memory is fully reclaimed between phases. `--gpu_slots 0` (**the default**) keeps the old behavior: everything inline in the current process, no lock, no subprocess — verified to produce bit-identical CSVs to the isolated path. **Caveat (observed 2026-12-14, not yet investigated):** a TSTR run that *loaded* the generator from cache gave different metrics from one that had just *trained* it (same client, seed and flags; identical before and after the A6 cleanup) — so bit-identity seems to hold only when both runs take the same cache path. `--lock_dir` defaults to the Docker path `/app/lock_dir`; pass a writable directory to run locally. `eval_timevae.run_phase_body` is the single phase-dispatch point — the subprocess wrapper calls it too, so inline and isolated cannot drift.

**There is a single supported generator configuration** (`--hidden_dims 50 100 200 --batch_size 16 --channel_wt "consumption=20,generation=5" --gen_channels <the 6 endogenous> --cond_dim 32`), the best one measured on the contiguous held-out block; there are no arm labels any more — the code just *is* that configuration. (History: during the investigation it was called arm **A6**, and arms A0–A5 — A0 pre-fix baseline, A1 reference loss + shuffled split, A2 +channel weight, A3 +trend/seasonality aligned to day, A4 reference architecture, A5 = A2+A4 — were retired on 2026-12-14; the A6/arm labels themselves were dropped the same day. Older CSVs/notes/memories that say "A6" mean this configuration. To reproduce a retired arm, check out a commit before the cleanup: `git log -- generate_timevae_experiments.py`.) What only the retired variants varied is no longer a flag: `eval_timevae.py` pins it in `GENERATOR_FIXED` (`trend_poly=0`, `custom_seas=None`, `use_residual_conn=True`, `window_stride=1`, `align_to_day=False`, `gen_val_shuffle=True`, `mean_axis_wt=None`, `allow_legacy_ckpt=False`), and `--channel_wt none` / `--gen_channels none` are refused. **Those pinned values are part of the checkpoint's config — changing any of them makes every cached generator retrain.** `generate_timevae_experiments.py` states the generator flags explicitly (`GENERATOR_FLAGS`) instead of inheriting defaults, so that a default change can't silently redefine past runs. **Output names are derived from the run itself, not from a label** (`--arm`/`--run_tag` were removed): `eval_timevae.run_suffix` adds `_opt` (HPO generator) and `_h<days>` (`--gen_holdout_days`), giving `<cid>_<TSTR|TRTS>[_opt][_h<days>]_metrics_ld<d>.csv` and `<cid>_tsne_<split>_<channel>[_opt][_h<days>]_ld<d>.png`; the baseline is `<cid>_BASELINE_metrics.csv` (no `ld`, no generator). The CSV (`eval_timevae.generator_columns`) records the **effective** generator config, not raw argparse values: `mean_time_wt`/`mean_feat_wt` as resolved by `resolve_mean_wts` (argparse holds `None` when the flags are omitted), `n_synthetic` as the number of windows actually sampled (`None` on the CLI means "as many as the split's real windows" — 95 on the test day), the optimisation hparams (`gen_lr`, `beta`, `kl_anneal_frac`, `reconstruction_wt`, `var_wt`, `grad_wt` — overridden by `--optimize`, so an `_opt` CSV needs them) and the pinned `GENERATOR_FIXED` values; plus `seed`, `r_epochs`, `r_batch_size`. Next to each `*_R2` there is a `*_r` (Pearson, `functions.pearson`, added 2026-12-14): R² ≤ r² always (r² is the best R² an affine correction of the forecast could reach), so r high with R² negative means right shape but wrong level/amplitude, and r low means wrong shape. The test set is a single day (95 points), so R² is volatile — even the real-trained baseline goes negative; r is a complement, not a replacement. Minmax scaling is affine, so `scaled_r == inv_r` (as with R²); `scaled_NRMSE` divides by the mean of `y` in [-1, 1] and is meaningless — read `inv_NRMSE`. `BASELINE` rows leave every generator column empty (incl. `latent_dim` and the pinned ones). CSVs written before 2026-12-14 show `n_synthetic`/`mean_*_wt` empty and have no `gen_lr`…`grad_wt` columns. HPO: `--optimize --n_trials --hpo_epochs --hpo_r_epochs --hpo_n_synthetic` (HPO overrides the generator hparams and uses the `-opt` generator for eval; its space now includes the two mean terms separately plus `cons_wt`). Example: `python eval_timevae.py --loc austin --filter_bs 661 --model_name lstm --mode both --timevae_epochs 200 --r_epochs 20`. `--mode baseline` (train real → test real, no generator) is the reference the notebook reads (`*_BASELINE_metrics.csv`). Running outside Docker: `etc/TimeVAE/<loc>/` may be root-owned from a container run (`PermissionError` on save) — `chown` it back first. **Export `CUBLAS_WORKSPACE_CONFIG=:4096:8`** or the deterministic-algorithms setting crashes the backward pass on GPU.

#### Running the generative evaluation for a whole location

`generate_timevae_experiments.py` builds the compose with **one service per client** (`tv-<cid>`, container `timevae-<loc>-<cid>` — no model in the name, like `fl_client_<cid>`, so the next model's compose recreates the client's container instead of adding 25 more), each also extracting its latent signature (`--min_week_windows`, `--no_latents`); `--mode baseline` yields baseline runs with no generator flags and no latents. No clustering service: clustering is done later, outside this flow. It mirrors `generate_simulation.py`. There is a single `--seed` (default 0) — seed replicas were dropped on 2026-12-14. `--latent_dim` takes one or more values (`--latent_dim 2 8 16 32 64 96`): with several, each client's container runs them **sequentially** (`sh -c` loop; a failed ld does not stop the others but the container exits 1) — one container per client, not per (client, ld), so 25 processes load data instead of 150; ignored under `--mode baseline`. `--mode latent` only extracts signatures (trains the generator only if missing from cache); `--batch_size N` replaces the generator's 16.

```bash
python generate_timevae_experiments.py --loc austin --model_name lstm --seed 0 --gpu_slots 3
python generate_timevae_experiments.py --loc austin --model_name lstm --seed 0 --gpu_slots 3 --mode baseline
docker compose -f docker-compose.timevae.austin.lstm.yml up --build
```

Only the **first** service carries `build:`; the rest reference `image: timevae-eval-img` (as `generate_simulation.py` does with `fl-server`). Giving every service `build:` makes `up --build` open one build target per client, each unpacking the ~7.7 GB pip layer in parallel (containerd shares layers only after extraction) — that exhausted the disk (`no space left on device`, fixed 2026-12-15).

Omitting `--filter_bs` covers **every** client of the location (`get_available_clients_location`); pass a list (`--filter_bs 661 8156`) to restrict it. Every service mounts the same host `./lock_dir` so the `flock` is genuinely cross-container, and gets `--gpu_slots` — so `--gpu_slots 3` means at most 3 of the 25 containers train at once. All clients start in parallel; the lock, not the container count, bounds GPU concurrency. Output file is `docker-compose.timevae.<loc>.<model>.yml`.

`run_all_timevae.sh` is the batch driver, in the mold of `run_all_models.sh` (same arg parsing, `.env` sourcing, `--notify`, `trap cleanup EXIT`): it sweeps locations (`-loc` takes a list, all validated before the first run) × models, generating and running one compose each. The generator and signatures do not depend on the regressor, so the 2nd/3rd model of the sweep reload the generators from cache and rewrite the same latent files.

```bash
bash run_all_timevae.sh -loc austin [california ...] -gpu_slots 3 [-models rnn lstm gru] [-mode both|TSTR|TRTS|baseline|latent] \
  [-seed 0] [-timevae_epochs 200] [-r_epochs 20] [-r_batch_size n] [-batch_size n] [-latent_dim n ...] \
  [-gen_holdout_days 0] [-no_latents] [-no_plots] [-notify]
```

(The older duplicate driver `run_timevae_experiments.sh` was removed in the same cleanup.)

Unlike the FL script it **cannot** use `--exit-code-from` / `--abort-on-container-exit`: there is no coordinator service like `fl-server`, just N sibling clients, and either flag would tear down the other 24 as soon as the first finished. `docker compose up` therefore exits 0 even when a client failed, so the script collects the per-container exit codes afterwards (`compose ps -aq | xargs docker inspect -f '{{.Name}} {{.State.ExitCode}}'`) and reports `FAILED (n)` with the offending container names.

### Aggregation (`src/base/aggregation_strategy.py`, `src/utils/aggregation_functions.py`)

`Aggregator.aggregate(weights_list, current_model)` dispatches on `self.alg`. Weighted/simple/median variants are stateless; `fedadagrad`, `fedyogi`, `fedadam`, `fedavgm` are **stateful** — they persist momentum/variance vectors (`m_t`, `v_t`, `momentum_vector`) on the `Aggregator` instance across rounds. `fedprox` uses plain FedAvg aggregation on the server; its proximal `mu` term is applied **client-side** in `ClientLearning.train`.

### Forecasting Models (`src/models/`)

`RNN`, `LSTM`, `GRU`, `CNN` all take `(batch, lags, input_dim)` and output `output_dim` steps; built via `get_model()` in `src/utils/functions.py` (hidden size 128, 1 layer by default, `matrix_rep=True`). `input_dim`/`output_dim` come from each client's metadata, computed at preprocessing time.

**TimeVAE** (`src/models/timeVAE/`) is a variational autoencoder for time series — it is **never** the forecasting model. It serves two distinct roles: (1) **client selection**, producing latent signatures for clustering (`seq_len=num_lags`, feat on `X` only), cached at `etc/TimeVAE/<loc>/ckpt/{cid}-sel[-cond]-ld{d}-{hash8}.pth`; and (2) **generative evaluation** (TSTR/TRTS via `eval_timevae.py`), modelling the full multivariate window incl. the target (`seq_len=num_lags+output_dim`), cached at `etc/TimeVAE/<loc>/ckpt/{cid}-gen-{split}[-h{days}]-ld{d}.pth`. The two checkpoints are not interchangeable.

### Dataset Pipeline (`src/dataset/`)

`participant_preprocessing.py` (`ParticipantData`) turns raw Pecan Street CSVs into feature frames (grid→`consumption`, solar→`generation`, temporal fields, weather join via `dataset/pecanstreet/weather_data/open-meteo-<loc>.csv`). `processing.py` (`Processing`, subclass of `Data`) handles NaN imputation, train/val split, scaling (default `minmax` to `[-1, 1]`), time-lag generation (default `num_lags=96` = 24h at 15-min sampling), and reshaping to `(samples, lags, features)`. The single default target is `consumption`. `LocalFileDataset` (`src/data.py`) just loads the resulting `.npy` tensors.

### Output Structure (all under `etc/`, gitignored)
FL outputs live under the server's `--run_dir` (default `etc/fl`, the old layout). `generate_simulation.py` passes `etc/fl/<loc>/<tag>/cseed<c>-sseed<s>` (`tag` = `random`, `all` or `committee_ld<d>_<dist>_<sig>`, the last from the committee file name), because the old layout had neither location nor strategy in the path and each run overwrote the previous one. Results from before 2026-12-19 are still in the old layout. Inside `<run_dir>`:
- `server/ckpt/<Model>/` — best global checkpoints (`.pth`, keyed by loss/round)
- `local/ckpt/<Model>/<cid>/` — per-client local checkpoints
- `logs/<Model>/` — `history_simulation.pkl`, `selection_log.jsonl`, per-round local loss `.npy`, `blockchain_ledger.jsonl`
- `results/<Model>/` — final `global_model_cids_tests.pkl`
- `etc/TimeVAE/<loc>/` — cached TimeVAE checkpoints (`ckpt/`) + logs/configs (`logs/`); generative evaluation results (`results/<Model>/`, `results/plots/`); latent signatures (`latents/`), latent quality (`results/latent/`); client clusters/committees (`results/clusters/`) once clustering is run
- `optuna_db/` — per-model SQLite Optuna studies

### Hyperparameter Optimization

With `--optimize_clients`, the server keeps a **per-client Optuna study** (`study_<cid>` in `optuna_db/fl_simulation_<Model>.db`). Before each training assignment it `ask()`s for `lr`, `batch_size`, `optimizer` (+ `fedprox_mu` when aggregation is `fedprox`), ships them to the client, and `tell()`s the study the returned **validation loss** after the update arrives.

## Non-obvious behaviors & gotchas

These are things that will bite during new implementations — verify against the code before relying on them:

- **`fednova` is broken via CLI.** `Aggregator.aggregate()` matches the key `"fednova_aggregate"`, but `get_params()`/`__repr__()` use `"fednova"`. Passing `--aggregation fednova` silently returns empty weights; passing `fednova_aggregate` raises `NotImplementedError` in `__repr__`. Fix the key mismatch before using FedNova.
- **Aggregator hyperparameters are initialized as a side effect of `__repr__()`.** `self.mu/rho/beta_1/eta/tau/...` are only set inside `Aggregator.__repr__`. It works today only because `FLServerState.__init__` logs `repr(self.aggr_strategy)` at startup. Do **not** remove that log call, or move the assignments into `__init__`, or stateful aggregators will `AttributeError` in `aggregate()`.
- **`weekly-representativeness` is now wired end-to-end** (branch `feature/timevae-selection`). The server sends `latent_mode="weekly"` at `INITIAL_EVAL`, the client's `get_latent_space(..., mode="weekly", samples_per_week=...)` emits a per-week dict `{"week_N": vector}`, and `TimeVAEWeeklyRepresentativeSelection.select()` indexes it (clamping `week_idx` to the max available week). See "TimeVAE selection — end-to-end flow" above. A client whose data yields fewer weeks than a given round's window is skipped for that window; if too few remain it still falls back to random.
- **`--optimize` across parallel clients relies on `optuna_db/` NOT being mounted.** `optimize_generative_timevae` uses one SQLite file per location (`optuna_db/timevae_generation_<loc>.db`), separated only logically by `study_name` (`gen_study_<cid>_<split>`). The TimeVAE compose deliberately mounts only `./etc`, `./lock_dir` and `./dataset`, so each container gets a private, ephemeral DB and there is no contention. Mounting `optuna_db/` to persist the studies would put N concurrent writers on one SQLite file (`database is locked`) — switch to a per-client DB file first.
- **`RoundRobinSelection` exists but is unreachable.** It's defined in `selection_strategy.py` but not wired into `get_select_strategy()` in `app-server.py`; only `random`/`fixed-representativeness`/`weekly-representativeness` are selectable.
- **Determinism requires a CUBLAS env var on GPU.** `seed_all()` calls `torch.use_deterministic_algorithms(True)`. On CUDA this needs `CUBLAS_WORKSPACE_CONFIG=:4096:8` (set only in the *client* Docker env in `generate_simulation.py`). Local GPU runs may crash without exporting it.
- **WandB logging is entirely commented out.** Every `wandb.init/log` block in `fl_manager.py` and `client_learning.py` is disabled, even though `WANDB_*` args/env are still wired. Re-enabling means uncommenting those blocks, not just setting env vars.
- **The evaluate path no longer recomputes the latent space** (branch `feature/timevae-selection`). `app-client.py` now uses the `latent_space` returned by `ProcessExecutor.run_evaluate` (computed once in the isolated subprocess under `GPULock`); the old main-process recompute was removed. The subprocess wrappers in `process_executor.py` also call `seed_all(args.seed)` so TimeVAE first-time training / model init is reproducible across the `spawn` boundary.
- **`.env` is committed to git** (despite `.gitignore` listing `*.env`, because it was already tracked). It previously held a live `WANDB_API_KEY`, which has since been removed from the file — but the key is still recoverable from git history and must be treated as compromised (revoke/rotate it on wandb.ai; deleting it from the current file does not undo the leak). Do not add new secrets to a tracked file without accepting the same risk.

## Environment Variables

`.env` / Docker environment:
- `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_GROUP` — WandB integration (wired but currently disabled in code); currently unset
- `NOTIFY_WEBHOOK_URL` — Slack- or Discord-compatible incoming webhook URL used by `src/utils/notifier.py` to post a message when a simulation finishes/is interrupted/crashes. **Opt-in only**: nothing is sent unless `--enable_notifications` (`app-server.py`, `generate_simulation.py`) or `--notify` (`run_all_models.sh`, `run_all_timevae.sh`) is passed, even if this var is set. With `--notify`, both batch scripts check the URL first (`python3 -m src.utils.notifier --check`): they **abort** if it is missing (it used to drop every message silently) and otherwise send a "batch started" message, so a broken webhook shows up at once. The notifier also logs a warning when called without a URL, and reads quoted values from `.env`. **`.env` must end with a newline**: it used to lack one, so `echo NOTIFY_WEBHOOK_URL=... >> .env` glued the variable onto the previous line and it was never read. Both scripts source `.env` automatically; running `docker compose up` directly (outside that script) requires exporting it into the shell first, since compose's `${...}` substitution reads from the invoking shell's environment, not the container's.
- `PYTORCH_ALLOC_CONF=expandable_segments:True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS`, `MALLOC_ARENA_MAX` — GPU stability/determinism knobs set in the generated Docker Compose (`CUDA_LAUNCH_BLOCKING=1` is intentionally not set by default — it forces synchronous kernel launches and was killing training throughput; set it manually only when debugging an async CUDA error)
