#!/bin/bash

# Parse --loc / -loc, --epochs / -epochs, --clients_per_round / -clients_per_round, --max_rounds / -max_rounds, --gpu_slots / -gpu_slots, --notify / -notify, --wandb / -wandb,
# --models / -models, --strategy / -strategy, --latent_dim / -latent_dim, --committee_distance / -committee_distance,
# --signature / -signature, --server_seed / -server_seed
LOCS=()
MODELS=(rnn lstm gru)
STRATEGY=random
LATENT_DIMS=()
COMMITTEE_DISTANCE=euclidean-squared
SIGNATURE=test_curve
SERVER_SEED=""
EPOCHS=200
CLIENTS_PER_ROUND=5
MAX_ROUNDS=10
GPU_SLOTS=1
NOTIFY=false
WANDB=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --loc|-loc)
            # Aceita lista: -loc austin california (uma localidade depois da outra)
            shift
            LOCS=()
            while [[ $# -gt 0 && "$1" != -* ]]; do LOCS+=("$1"); shift; done
            ;;
        --epochs|-epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --clients_per_round|-clients_per_round)
            CLIENTS_PER_ROUND="$2"
            shift 2
            ;;
        --max_rounds|-max_rounds)
            MAX_ROUNDS="$2"
            shift 2
            ;;
        --gpu_slots|-gpu_slots)
            GPU_SLOTS="$2"
            shift 2
            ;;
        --notify|-notify)
            NOTIFY=true
            shift
            ;;
        --wandb|-wandb)
            WANDB=true
            shift
            ;;
        --models|-models)
            shift
            MODELS=()
            while [[ $# -gt 0 && "$1" != -* ]]; do MODELS+=("$1"); shift; done
            ;;
        --strategy|-strategy)
            STRATEGY="$2"
            shift 2
            ;;
        --latent_dim|-latent_dim)
            shift
            LATENT_DIMS=()
            while [[ $# -gt 0 && "$1" != -* ]]; do LATENT_DIMS+=("$1"); shift; done
            ;;
        --committee_distance|-committee_distance)
            COMMITTEE_DISTANCE="$2"
            shift 2
            ;;
        --signature|-signature)
            SIGNATURE="$2"
            shift 2
            ;;
        --server_seed|-server_seed)
            SERVER_SEED="$2"
            shift 2
            ;;
        *)
            echo "[!] - Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Notifications are opt-in (--notify). When enabled, NOTIFY_WEBHOOK_URL must be
# set in .env for both this script and the containerized fl-server to pick up.
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

source "$(dirname "${BASH_SOURCE[0]}")/tools/python_env.sh"
resolve_python
check_python_module generate_simulation

notify() {
    if [[ "$NOTIFY" == "true" ]]; then
        "$PYTHON" -m src.utils.notifier "$1"
    fi
}

if [[ ${#LOCS[@]} -eq 0 ]]; then
    echo "[!] - Usage: bash $0 -loc <austin|california|newyork|puertorico> [<loc> ...] [-epochs <n>] [-clients_per_round <n>] [-max_rounds <n>] [-gpu_slots <n>] [-models rnn lstm gru] [-strategy random|all|committee|performance] [-latent_dim <d> ...] [-committee_distance <dist>] [-signature <sig>] [-server_seed <n>|same] [-notify] [-wandb]"
    exit 1
fi

case "$STRATEGY" in
    random|all|performance)
        # performance: the clients_per_round with the worst validation loss of the last global
        # evaluation train (greedy top-k, no randomness in the selection itself).
        # all: every client of the location trains every round; generate_simulation.py sets
        # clients_per_round to the location's client count (california 23, the others 25).
        # -clients_per_round still enters the client seed, so 'all' shares the seed of the
        # random/committee runs of each model.
        if [[ ${#LATENT_DIMS[@]} -gt 0 ]]; then
            echo "[!] - -latent_dim only applies to -strategy committee."
            exit 1
        fi
        LATENT_DIMS=("")   # one pass, no committee
        ;;
    committee)
        if [[ ${#LATENT_DIMS[@]} -eq 0 ]]; then
            echo "[!] - -strategy committee needs -latent_dim <d> [<d> ...] (one simulation per ld x model)."
            exit 1
        fi
        ;;
    *)
        echo "[!] - Unknown strategy '$STRATEGY'. Valid options: random, all, committee, performance"
        exit 1
        ;;
esac

# Valida todas antes de rodar qualquer uma: um erro de digitacao na ultima nao pode aparecer horas depois.
for LOC in "${LOCS[@]}"; do
    case "$LOC" in
        austin|california|newyork|puertorico) ;;
        *)
            echo "[!] - Unknown location '$LOC'. Valid options: austin, california, newyork, puertorico"
            exit 1
            ;;
    esac
done

echo "[!] - Target location(s): ${LOCS[*]}"
echo "[!] - Epochs: $EPOCHS | Clients per round: $CLIENTS_PER_ROUND | Max rounds: $MAX_ROUNDS | GPU slots: $GPU_SLOTS"
echo "[!] - Models: ${MODELS[*]} | Strategy: $STRATEGY${LATENT_DIMS[0]:+ | latent_dim: ${LATENT_DIMS[*]} | distance: $COMMITTEE_DISTANCE | signature: $SIGNATURE} | Server seed: ${SERVER_SEED:-random}"

# Fail fast: with -notify but no webhook, every notification used to be dropped silently.
# The start message also confirms right away that the webhook works.
if [[ "$NOTIFY" == "true" ]]; then
    if ! "$PYTHON" -m src.utils.notifier --check; then
        echo "[!] - -notify was passed but NOTIFY_WEBHOOK_URL is not set (environment or .env). Aborting."
        exit 1
    fi
    notify "FL batch started for ${LOCS[*]}: strategy ${STRATEGY}${LATENT_DIMS[0]:+ ld ${LATENT_DIMS[*]}}, models ${MODELS[*]}, epochs ${EPOCHS}, clients/round ${CLIENTS_PER_ROUND}, max rounds ${MAX_ROUNDS}" || echo "[!] - WARNING: start notification failed (see error above)."
fi

# Seed pattern: <fraction><epochs><fl_rounds> concatenated (fraction=clients_per_round,
# fl_rounds=max_rounds), plus the model index so each model keeps a distinct seed.
# e.g. clients_per_round=5, epochs=200, max_rounds=10 -> base 520010 -> rnn=520011, lstm=520012, gru=520013.
# The index is the model's position in the canonical list (rnn lstm gru cnn), not in -models, so a
# model keeps its seed when run alone, and every ld / strategy of a model shares the client seed.
CANONICAL_MODELS=(rnn lstm gru cnn)
BASE_SEED="${CLIENTS_PER_ROUND}${EPOCHS}${MAX_ROUNDS}"
echo "[!] - Base seed (<clients_per_round><epochs><max_rounds>): $BASE_SEED"
TOTAL=$(( ${#LOCS[@]} * ${#MODELS[@]} * ${#LATENT_DIMS[@]} ))
RESULTS=()
NOTIFY_ARG=""
if [[ "$NOTIFY" == "true" ]]; then
    NOTIFY_ARG="--enable_notifications"
fi
WANDB_ARG=""
if [[ "$WANDB" == "true" ]]; then
    WANDB_ARG="--enable_wandb"
fi

# Safety net: if the script gets interrupted mid-run, still tear down
# whichever compose stack is currently up so container names are freed.
cleanup() {
    if [[ -n "${CURRENT_COMPOSE_FILE:-}" ]]; then
        echo "[!] - Cleaning up ${CURRENT_COMPOSE_FILE}..."
        docker compose -f "$CURRENT_COMPOSE_FILE" down
    fi
}
trap cleanup EXIT

RUN=0
for LOC in "${LOCS[@]}"; do
for LD in "${LATENT_DIMS[@]}"; do
for MODEL in "${MODELS[@]}"; do
    MODEL_IDX=-1
    for j in "${!CANONICAL_MODELS[@]}"; do
        [[ "${CANONICAL_MODELS[$j]}" == "$MODEL" ]] && MODEL_IDX=$j
    done
    if [[ $MODEL_IDX -lt 0 ]]; then
        echo "[!] - Unknown model '$MODEL'. Valid options: ${CANONICAL_MODELS[*]}"
        RESULTS+=("${LOC} ${MODEL}: FAILED (unknown model)")
        continue
    fi
    SEED=$((BASE_SEED + MODEL_IDX + 1))
    RUN=$((RUN + 1))

    # -server_seed same: server seed = client seed, so the global init is the same for every
    # ld / strategy of a model. Empty: generate_simulation.py draws a random one (old behavior).
    SERVER_SEED_ARG=""
    if [[ "$SERVER_SEED" == "same" ]]; then
        SERVER_SEED_ARG="--server_seed $SEED"
    elif [[ -n "$SERVER_SEED" ]]; then
        SERVER_SEED_ARG="--server_seed $SERVER_SEED"
    fi

    STRATEGY_ARGS="--client_strategy $STRATEGY"
    TAG="$STRATEGY"
    LABEL="${LOC} ${MODEL}"
    [[ "$STRATEGY" == "all" || "$STRATEGY" == "performance" ]] && LABEL="${LABEL} ${STRATEGY}"
    if [[ "$STRATEGY" == "committee" ]]; then
        STRATEGY_ARGS="$STRATEGY_ARGS --latent_dim $LD --committee_distance $COMMITTEE_DISTANCE --signature $SIGNATURE"
        TAG="committee_ld${LD}_${COMMITTEE_DISTANCE}_${SIGNATURE}"
        LABEL="${LOC} ${MODEL} ld${LD}"
    fi
    # Must match generate_simulation.py: docker-compose.gpu.<model>.<loc>.<tag>.seed<client_seed>.yml
    COMPOSE_FILE="docker-compose.gpu.${MODEL}.${LOC}.${TAG}.seed${SEED}.yml"
    rm -f "$COMPOSE_FILE"   # a stale file from an earlier run must not pass for a fresh one

    echo "------------------------------------------------"
    echo "[$RUN/$TOTAL] - Generating simulation for model=${MODEL} loc=${LOC} strategy=${TAG} seed=${SEED}"

    "$PYTHON" generate_simulation.py --loc "$LOC" --model_name "$MODEL" --seed "$SEED" $SERVER_SEED_ARG \
        --epochs "$EPOCHS" --clients_per_round "$CLIENTS_PER_ROUND" --max_rounds "$MAX_ROUNDS" \
        --gpu_slots "$GPU_SLOTS" $STRATEGY_ARGS $NOTIFY_ARG $WANDB_ARG

    if [[ ! -f "$COMPOSE_FILE" ]]; then
        echo "[!] - Expected compose file ${COMPOSE_FILE} was not generated. Skipping..."
        RESULTS+=("${LABEL}: FAILED (compose not generated)")
        notify "FL batch: ${LABEL} (seed ${SEED}) not generated (see log). Continuing."
        continue
    fi

    echo "[$RUN/$TOTAL] - Running docker compose: ${COMPOSE_FILE}"
    CURRENT_COMPOSE_FILE="$COMPOSE_FILE"

    # --exit-code-from fl-server waits for the server (which only exits once
    # every client has returned its final test results) instead of aborting
    # as soon as the first client container exits.
    docker compose -f "$COMPOSE_FILE" up --build --exit-code-from fl-server

    if [ $? -eq 0 ]; then
        echo "[*] - Finished ${LABEL} (seed ${SEED})."
        RESULTS+=("${LABEL}: OK")
    else
        echo "[!] - Simulation failed for ${LABEL} (seed ${SEED}). Starting the next..."
        RESULTS+=("${LABEL}: FAILED")
        notify "FL batch: ${LABEL} (seed ${SEED}) FAILED. Continuing with the next."
    fi

    echo "[!] - Tearing down ${COMPOSE_FILE}..."
    docker compose -f "$COMPOSE_FILE" down
    unset CURRENT_COMPOSE_FILE

    echo "------------------------------------------------"
done
done
done

echo "[!] - All models finished for location(s): ${LOCS[*]}"
SUMMARY="FL batch finished for ${LOCS[*]}: $(printf '%s | ' "${RESULTS[@]}")"
notify "$SUMMARY"
