#!/bin/bash

# Roda a avaliacao generativa do TimeVAE (TSTR/TRTS) para TODOS os clientes de uma ou mais
# localidades (-loc austin california ...), uma localidade e um modelo de cada vez. Espelha o run_all_models.sh, que faz o mesmo para a simulacao FL.
#
#   bash run_all_timevae.sh -loc austin -gpu_slots 3
#   bash run_all_timevae.sh -loc austin -gpu_slots 3 -mode baseline   # real -> real, sem gerador
#   bash run_all_timevae.sh -loc austin -gpu_slots 3 -models lstm -mode latent -latent_dim 2 8 16 32 64 96  # so extrai os .pkl latentes (treina o gerador se faltar)
#
# Cada modelo gera o seu docker-compose (generate_timevae_experiments.py) e sobe todos os
# clientes juntos; quem limita a GPU e o GPULock, via -gpu_slots. O gerador e sempre o
# mesmo (geracao condicional; as variantes antigas estao no historico do git, ver CLAUDE.md).
#
# Cada cliente tambem extrai a sua assinatura latente (etc/TimeVAE/<loc>/latents/); -no_latents
# pula essa fase. O clustering dos clientes fica fora deste script.
#
# Com -notify: mensagem no inicio e no fim do lote e de cada etapa (localidade x modelo, com
# duracao e clientes OK/falhos), aviso imediato quando um cliente sai com erro e progresso a cada
# -progress_step % dos clientes concluidos (default 25; 0 = sem progresso, so inicio/fim/falhas).

LOCS=()
MODELS=(rnn lstm gru)
SEED=0
GPU_SLOTS=1
TIMEVAE_EPOCHS=200
R_EPOCHS=20
GEN_HOLDOUT_DAYS=0
PLOTS=true
NOTIFY=false
MODE="both"
R_BATCH_SIZE=""
BATCH_SIZE=""
LATENT_DIM=""          # vazio = default do eval_timevae.py
LATENTS=true
PROGRESS_STEP=25
PROGRESS_POLL=${PROGRESS_POLL:-60}   # segundos entre consultas ao estado dos conteineres (so com -notify)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --loc|-loc)
            # Aceita lista: -loc austin california (uma localidade depois da outra)
            shift
            LOCS=()
            while [[ $# -gt 0 && "$1" != -* ]]; do LOCS+=("$1"); shift; done
            ;;
        --models|-models)
            # Aceita lista: -models lstm gru
            shift
            MODELS=()
            while [[ $# -gt 0 && "$1" != -* ]]; do
                MODELS+=("$1")
                shift
            done
            ;;
        --seed|-seed)
            SEED="$2"
            shift 2
            ;;
        --gpu_slots|-gpu_slots)
            GPU_SLOTS="$2"
            shift 2
            ;;
        --timevae_epochs|-timevae_epochs)
            TIMEVAE_EPOCHS="$2"
            shift 2
            ;;
        --r_epochs|-r_epochs)
            R_EPOCHS="$2"
            shift 2
            ;;
        --gen_holdout_days|-gen_holdout_days)
            GEN_HOLDOUT_DAYS="$2"
            shift 2
            ;;
        --no_plots|-no_plots)
            PLOTS=false
            shift
            ;;
        --notify|-notify)
            NOTIFY=true
            shift
            ;;
        --mode|-mode)
            MODE="$2"
            shift 2
            ;;
        --r_batch_size|-r_batch_size)
            R_BATCH_SIZE="$2"
            shift 2
            ;;
        --batch_size|-batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --latent_dim|-latent_dim)
            # Aceita lista: -latent_dim 2 8 16 32 64 96 (cada contêiner roda os ld em sequência)
            shift
            LATENT_DIM=""
            while [[ $# -gt 0 && "$1" != -* ]]; do
                LATENT_DIM="$LATENT_DIM $1"
                shift
            done
            ;;
        --no_latents|-no_latents)
            LATENTS=false
            shift
            ;;
        --progress_step|-progress_step)
            PROGRESS_STEP="$2"
            shift 2
            ;;
        *)
            echo "[!] - Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Notifications are opt-in (--notify). When enabled, NOTIFY_WEBHOOK_URL must be
# set in .env for this script to pick up.
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

source "$(dirname "${BASH_SOURCE[0]}")/tools/python_env.sh"
resolve_python
check_python_module generate_timevae_experiments

notify() {
    if [[ "$NOTIFY" == "true" ]]; then
        "$PYTHON" -m src.utils.notifier "$1"
    fi
}

if [[ ${#LOCS[@]} -eq 0 ]]; then
    echo "[!] - Usage: bash $0 -loc <austin|california|newyork|puertorico> [<loc> ...] [-models rnn lstm gru]"
    echo "            [-mode both|TSTR|TRTS|baseline|latent] [-seed 0] [-gpu_slots <n>] [-timevae_epochs <n>]"
    echo "            [-r_epochs <n>] [-r_batch_size <n>] [-batch_size <n>] [-latent_dim <n> ...] [-gen_holdout_days <n>]"
    echo "            [-no_latents] [-no_plots] [-notify] [-progress_step <pct>]"
    exit 1
fi

if ! [[ "$PROGRESS_STEP" =~ ^[0-9]+$ ]] || (( PROGRESS_STEP > 100 )); then
    echo "[!] - -progress_step must be an integer between 0 and 100 (got '$PROGRESS_STEP')."
    exit 1
fi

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

LD_TXT="${LATENT_DIM# }"; LD_TXT="${LD_TXT:-default}"
echo "[!] - Target location(s): ${LOCS[*]}"
echo "[!] - Models: ${MODELS[*]} | Mode: $MODE | Seed: $SEED"
echo "[!] - GPU slots: $GPU_SLOTS | TimeVAE epochs: $TIMEVAE_EPOCHS | Regressor epochs: $R_EPOCHS | latent_dim: ${LD_TXT}"

# Fail fast: with -notify but no webhook, every notification used to be dropped silently.
# The start message also confirms right away that the webhook works.
if [[ "$NOTIFY" == "true" ]]; then
    if ! "$PYTHON" -m src.utils.notifier --check; then
        echo "[!] - -notify was passed but NOTIFY_WEBHOOK_URL is not set (environment or .env). Aborting."
        exit 1
    fi
    notify "TimeVAE batch started for ${LOCS[*]}: models ${MODELS[*]}, mode ${MODE}, latent_dim ${LD_TXT}" || echo "[!] - WARNING: start notification failed (see error above)."
fi

TOTAL=$(( ${#LOCS[@]} * ${#MODELS[@]} ))
RESULTS=()
HOLDOUT_ARG=""
if [[ "$GEN_HOLDOUT_DAYS" -gt 0 ]]; then
    HOLDOUT_ARG="--gen_holdout_days $GEN_HOLDOUT_DAYS"
fi
PLOTS_ARG=""
if [[ "$PLOTS" == "false" ]]; then
    PLOTS_ARG="--no_plots"
fi
R_BATCH_SIZE_ARG=""
if [[ -n "$R_BATCH_SIZE" ]]; then
    R_BATCH_SIZE_ARG="--r_batch_size $R_BATCH_SIZE"
fi
BATCH_SIZE_ARG=""
if [[ -n "$BATCH_SIZE" ]]; then
    BATCH_SIZE_ARG="--batch_size $BATCH_SIZE"
fi
# Omitido = default do eval_timevae.py (8). O ld entra no nome dos CSVs e PNGs.
LATENT_DIM_ARG=""
if [[ -n "$LATENT_DIM" ]]; then
    LATENT_DIM_ARG="--latent_dim $LATENT_DIM"
fi
LATENT_ARGS=""
if [[ "$LATENTS" == "false" ]]; then
    LATENT_ARGS="--no_latents"
fi

fmt_elapsed() {
    printf '%dh%02dm' $(($1 / 3600)) $((($1 % 3600) / 60))
}

# "<name> <status> <exit_code>" for each container of a compose (name with docker's leading "/").
container_states() {
    docker compose -f "$1" ps -aq | xargs -r docker inspect -f '{{.Name}} {{.State.Status}} {{.State.ExitCode}}'
}

# Runs in the background while `up` is attached: a client that exits with an error is reported
# at once, and progress every PROGRESS_STEP % of finished clients. The end of the step itself is
# reported by the main loop, so 100% is left to it.
watch_progress() {
    trap - EXIT   # the parent's cleanup must not run when this watcher is killed
    local compose="$1" label="$2" total="$3" t0="$4"
    local next_pct=$PROGRESS_STEP reported=" " states done_n pct name code
    while sleep "$PROGRESS_POLL"; do
        states=$(container_states "$compose" 2>/dev/null) || continue
        done_n=$(awk '$2 == "exited"' <<< "$states" | grep -c .)
        while read -r name code; do
            [[ -z "$name" || "$reported" == *" $name "* ]] && continue
            reported+="$name "
            notify "TimeVAE ${label}: client ${name#/} FAILED (exit ${code}) - ${done_n}/${total} done, $(fmt_elapsed $(( $(date +%s) - t0 )))"
        done < <(awk '$2 == "exited" && $3 != 0 { print $1, $3 }' <<< "$states")
        if (( PROGRESS_STEP > 0 && total > 0 )); then
            pct=$(( done_n * 100 / total ))
            if (( pct >= next_pct && done_n < total )); then
                notify "TimeVAE ${label}: ${done_n}/${total} clients done (${pct}%), $(fmt_elapsed $(( $(date +%s) - t0 )))"
                while (( next_pct <= pct )); do next_pct=$(( next_pct + PROGRESS_STEP )); done
            fi
        fi
    done
}

stop_watcher() {
    if [[ -n "${WATCH_PID:-}" ]]; then
        kill "$WATCH_PID" 2>/dev/null
        wait "$WATCH_PID" 2>/dev/null
        WATCH_PID=""
    fi
}

# Safety net: if the script gets interrupted mid-run, still tear down
# whichever compose stack is currently up so container names are freed.
cleanup() {
    stop_watcher
    if [[ -n "${CURRENT_COMPOSE_FILE:-}" ]]; then
        echo "[!] - Cleaning up ${CURRENT_COMPOSE_FILE}..."
        docker compose -f "$CURRENT_COMPOSE_FILE" down
    fi
}
trap cleanup EXIT

T_BATCH=$(date +%s)
CURRENT=0
for LOC in "${LOCS[@]}"; do
for MODEL in "${MODELS[@]}"; do
    CURRENT=$((CURRENT + 1))
    COMPOSE_FILE="docker-compose.timevae.${LOC}.${MODEL}.yml"
    LABEL="[$CURRENT/$TOTAL] ${LOC} ${MODEL}"

    echo "------------------------------------------------"
    echo "[$CURRENT/$TOTAL] - Generating TimeVAE experiments for model=${MODEL} loc=${LOC}"

    "$PYTHON" generate_timevae_experiments.py --loc "$LOC" --model_name "$MODEL" \
        --seed "$SEED" --gpu_slots "$GPU_SLOTS" \
        --timevae_epochs "$TIMEVAE_EPOCHS" --r_epochs "$R_EPOCHS" \
        --mode "$MODE" \
        --out "$COMPOSE_FILE" $HOLDOUT_ARG $PLOTS_ARG $R_BATCH_SIZE_ARG $BATCH_SIZE_ARG $LATENT_DIM_ARG \
        $LATENT_ARGS

    if [[ ! -f "$COMPOSE_FILE" ]]; then
        echo "[!] - Expected compose file ${COMPOSE_FILE} was not generated. Skipping..."
        RESULTS+=("${LOC} ${MODEL}: FAILED (compose not generated)")
        notify "TimeVAE ${LABEL}: compose not generated (see log). Continuing."
        continue
    fi

    echo "[$CURRENT/$TOTAL] - Running docker compose: ${COMPOSE_FILE}"
    CURRENT_COMPOSE_FILE="$COMPOSE_FILE"
    T_STEP=$(date +%s)
    N_CLIENTS=$(docker compose -f "$COMPOSE_FILE" config --services 2>/dev/null | grep -c .)
    notify "TimeVAE ${LABEL}: started (${N_CLIENTS} clients, mode ${MODE}, latent_dim ${LD_TXT})"
    if [[ "$NOTIFY" == "true" ]]; then
        watch_progress "$COMPOSE_FILE" "$LABEL" "$N_CLIENTS" "$T_STEP" &
        WATCH_PID=$!
    fi

    # Sem --exit-code-from / --abort-on-container-exit: aqui nao existe um servico "coordenador"
    # como o fl-server, sao N clientes irmaos, e qualquer uma dessas flags derrubaria os demais
    # assim que o primeiro terminasse. `up` volta quando todos pararem.
    docker compose -f "$COMPOSE_FILE" up --build
    stop_watcher
    STEP_TIME=$(fmt_elapsed $(( $(date +%s) - T_STEP )))

    # `up` sai com 0 mesmo que um cliente tenha falhado, entao o veredito vem dos codigos de
    # saida individuais.
    FAILED=$(container_states "$COMPOSE_FILE" | awk '$3 != 0 { print $1 }')
    N_FAILED=$(echo -n "$FAILED" | grep -c . )

    if [[ "$N_FAILED" -eq 0 ]]; then
        echo "[*] - Finished ${LOC} model ${MODEL} (all clients OK) in ${STEP_TIME}."
        RESULTS+=("${LOC} ${MODEL}: OK")
        notify "TimeVAE ${LABEL}: finished, all ${N_CLIENTS} clients OK in ${STEP_TIME}."
    else
        echo "[!] - ${N_FAILED} container(s) failed for ${LOC} model ${MODEL}:"
        echo "$FAILED" | sed 's/^/        /'
        RESULTS+=("${LOC} ${MODEL}: FAILED (${N_FAILED})")
        notify "TimeVAE ${LABEL}: finished in ${STEP_TIME} with ${N_FAILED}/${N_CLIENTS} failed client(s): $(echo "$FAILED" | sed 's#^/##' | paste -sd ' ' -). Continuing."
    fi

    echo "[!] - Tearing down ${COMPOSE_FILE}..."
    docker compose -f "$COMPOSE_FILE" down
    unset CURRENT_COMPOSE_FILE

    echo "------------------------------------------------"
done
done

echo "[!] - All models finished for location(s): ${LOCS[*]}"
SUMMARY="TimeVAE batch finished for ${LOCS[*]} in $(fmt_elapsed $(( $(date +%s) - T_BATCH ))): $(printf '%s | ' "${RESULTS[@]}")"
echo "[!] - $SUMMARY"
notify "$SUMMARY"
