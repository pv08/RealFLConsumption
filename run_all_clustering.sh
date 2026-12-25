#!/bin/bash

# Roda o clustering das assinaturas latentes (cluster_latents.py) para varias localidades,
# assinaturas e distancias de comite, uma combinacao de cada vez. CPU apenas, sem Docker.
#
#   bash run_all_clustering.sh                                   # 4 localidades x test_curve x 8 distancias
#   bash run_all_clustering.sh -loc austin -signatures test_curve weekly_concat -committee_distance euclidean-squared auto
#   bash run_all_clustering.sh -latent_dims 2 8 16 -no_plots
#
# Nao ha laco de modelo: o gerador e as assinaturas nao dependem do regressor (rnn/lstm/gru),
# entao o clustering de uma localidade e o mesmo para todos os modelos.
#
# Cada execucao do cluster_latents.py ja varre as 8 distancias e grava os CSVs de todas
# (latent_dimensions_evaluation_<dist>..., ..._all_metrics...), mas grava o comite
# (representative_in_<k>_clusters_ld<d>_<dist>...json) e as figuras so para UMA distancia,
# a de --committee_distance. Por isso o laco de distancias: um comite (e um jogo de figuras)
# por distancia. Os CSVs sao reescritos iguais a cada passada (mesma semente).
#
# Uma localidade sem nenhum .pkl em etc/TimeVAE/<loc>/latents/ e pulada (SKIPPED), sem abortar o
# lote. O log de cada execucao vai para etc/TimeVAE/<loc>/results/clusters/logs/.

LOCS=(austin california newyork puertorico)
SIGNATURES=(test_curve)
COMMITTEE_DISTANCES=()     # vazio = as 8 (ou as legadas com -legacy_stability)
LATENT_DIMS=""             # vazio = default do cluster_latents.py (2 8 16 32 64 96)
SUFFIX=""
N_CLUSTERS=""
MIN_CLUSTER_SIZE=""
N_BOOTSTRAP=""
LINKAGE=""
SEED=""
FIG_FORMATS=""
X_CHANNEL=""
LEGACY=false
PLOTS=true
NOTIFY=false

VALID_LOCS=(austin california newyork puertorico)
VALID_SIGNATURES=(test_curve test_full weekly_concat fixed)
DISTANCES=(euclidean euclidean-squared manhattan cosine hassanat minkowski chebyshev canberra)
LEGACY_DISTANCES=(euclidean euclidean-squared manhattan cosine-similarity hassanat minkowski chebyshev canberra)

# Le uma lista de valores ate o proximo -flag.
read_list() {
    local -n _out=$1
    shift
    _out=()
    while [[ $# -gt 0 && "$1" != -* ]]; do _out+=("$1"); shift; done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --loc|-loc)
            shift; read_list LOCS "$@"; shift ${#LOCS[@]} ;;
        --signatures|-signatures|--signature|-signature)
            shift; read_list SIGNATURES "$@"; shift ${#SIGNATURES[@]} ;;
        --committee_distance|-committee_distance)
            shift; read_list COMMITTEE_DISTANCES "$@"; shift ${#COMMITTEE_DISTANCES[@]} ;;
        --latent_dims|-latent_dims)
            shift; read_list _LD "$@"; shift ${#_LD[@]}; LATENT_DIMS="${_LD[*]}" ;;
        --fig_formats|-fig_formats)
            shift; read_list _FF "$@"; shift ${#_FF[@]}; FIG_FORMATS="${_FF[*]}" ;;
        --suffix|-suffix)                     SUFFIX="$2"; shift 2 ;;
        --n_clusters|-n_clusters)             N_CLUSTERS="$2"; shift 2 ;;
        --min_cluster_size|-min_cluster_size) MIN_CLUSTER_SIZE="$2"; shift 2 ;;
        --n_bootstrap|-n_bootstrap)           N_BOOTSTRAP="$2"; shift 2 ;;
        --linkage|-linkage)                   LINKAGE="$2"; shift 2 ;;
        --seed|-seed)                         SEED="$2"; shift 2 ;;
        --x_channel|-x_channel)               X_CHANNEL="$2"; shift 2 ;;
        --legacy_stability|-legacy_stability) LEGACY=true; shift ;;
        --no_plots|-no_plots)                 PLOTS=false; shift ;;
        --notify|-notify)                     NOTIFY=true; shift ;;
        -h|--help)
            sed -n '3,21p' "$0" | sed 's/^# \{0,1\}//'
            echo
            echo "Usage: bash $0 [-loc <loc> ...] [-signatures test_curve|test_full|weekly_concat|fixed ...]"
            echo "            [-committee_distance <dist>|auto ...] [-latent_dims <n> ...] [-suffix _opt|_h<d>]"
            echo "            [-n_clusters <k>] [-min_cluster_size <n>] [-n_bootstrap <n>] [-linkage average|complete|single]"
            echo "            [-seed <n>] [-legacy_stability] [-no_plots] [-fig_formats png pdf eps] [-x_channel consumption|mean] [-notify]"
            exit 0 ;;
        *)
            echo "[!] - Unknown argument: $1 (see -h)"; exit 1 ;;
    esac
done

if [[ ${#COMMITTEE_DISTANCES[@]} -eq 0 ]]; then
    if [[ "$LEGACY" == "true" ]]; then COMMITTEE_DISTANCES=("${LEGACY_DISTANCES[@]}")
    else COMMITTEE_DISTANCES=("${DISTANCES[@]}"); fi
fi

# --- validacao de tudo antes da primeira execucao ------------------------------------------
in_list() { local x="$1"; shift; for v in "$@"; do [[ "$v" == "$x" ]] && return 0; done; return 1; }

for loc in "${LOCS[@]}"; do
    in_list "$loc" "${VALID_LOCS[@]}" || { echo "[!] - Invalid location: $loc (valid: ${VALID_LOCS[*]})"; exit 1; }
done
for sig in "${SIGNATURES[@]}"; do
    in_list "$sig" "${VALID_SIGNATURES[@]}" || { echo "[!] - Invalid signature: $sig (valid: ${VALID_SIGNATURES[*]})"; exit 1; }
done
if [[ "$LEGACY" == "true" ]]; then ALLOWED=("${LEGACY_DISTANCES[@]}" auto); else ALLOWED=("${DISTANCES[@]}" auto); fi
for d in "${COMMITTEE_DISTANCES[@]}"; do
    in_list "$d" "${ALLOWED[@]}" || { echo "[!] - Invalid committee distance: $d (valid: ${ALLOWED[*]})"; exit 1; }
done

# Notificacoes: mesmo esquema do run_all_timevae.sh (opt-in, URL em .env).
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

source "$(dirname "${BASH_SOURCE[0]}")/tools/python_env.sh"
resolve_python
check_python_module cluster_latents
notify() {
    if [[ "$NOTIFY" == "true" ]]; then
        "$PYTHON" -m src.utils.notifier "$1"
    fi
}
if [[ "$NOTIFY" == "true" ]]; then
    if ! "$PYTHON" -m src.utils.notifier --check; then
        echo "[!] - -notify was passed but NOTIFY_WEBHOOK_URL is not set (environment or .env). Aborting."
        exit 1
    fi
fi

fmt_elapsed() {
    printf '%dh%02dm%02ds' $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60))
}

# --- argumentos comuns a todas as execucoes ------------------------------------------------
COMMON=()
[[ -n "$LATENT_DIMS" ]]      && COMMON+=(--latent_dims $LATENT_DIMS)
[[ -n "$SUFFIX" ]]           && COMMON+=(--suffix "$SUFFIX")
[[ -n "$N_CLUSTERS" ]]       && COMMON+=(--n_clusters "$N_CLUSTERS")
[[ -n "$MIN_CLUSTER_SIZE" ]] && COMMON+=(--min_cluster_size "$MIN_CLUSTER_SIZE")
[[ -n "$N_BOOTSTRAP" ]]      && COMMON+=(--n_bootstrap "$N_BOOTSTRAP")
[[ -n "$LINKAGE" ]]          && COMMON+=(--linkage "$LINKAGE")
[[ -n "$SEED" ]]             && COMMON+=(--seed "$SEED")
[[ -n "$FIG_FORMATS" ]]      && COMMON+=(--fig_formats $FIG_FORMATS)
[[ -n "$X_CHANNEL" ]]        && COMMON+=(--x_channel "$X_CHANNEL")
[[ "$LEGACY" == "true" ]]    && COMMON+=(--legacy_stability)
[[ "$PLOTS" == "false" ]]    && COMMON+=(--no_plots)

N_TOTAL=$(( ${#LOCS[@]} * ${#SIGNATURES[@]} * ${#COMMITTEE_DISTANCES[@]} ))
echo "[*] - Clustering batch: locs [${LOCS[*]}] x signatures [${SIGNATURES[*]}] x committee distances [${COMMITTEE_DISTANCES[*]}] = ${N_TOTAL} run(s)"
echo "[*] - Common args: ${COMMON[*]:-(defaults)}"
notify "Clustering batch started: locs ${LOCS[*]}, signatures ${SIGNATURES[*]}, ${#COMMITTEE_DISTANCES[@]} committee distance(s) (${N_TOTAL} runs)."

T_BATCH=$(date +%s)
RESULTS=()
N_FAILED=0
I=0

for LOC in "${LOCS[@]}"; do
    if ! compgen -G "etc/TimeVAE/${LOC}/latents/*${SUFFIX}_ld*.pkl" > /dev/null; then
        echo "[!] - ${LOC}: no latent .pkl in etc/TimeVAE/${LOC}/latents/ (suffix '${SUFFIX}') — skipping."
        RESULTS+=("${LOC}: SKIPPED (no latents)")
        I=$(( I + ${#SIGNATURES[@]} * ${#COMMITTEE_DISTANCES[@]} ))
        continue
    fi
    LOG_DIR="etc/TimeVAE/${LOC}/results/clusters/logs"
    mkdir -p "$LOG_DIR"

    for SIG in "${SIGNATURES[@]}"; do
    for DIST in "${COMMITTEE_DISTANCES[@]}"; do
        I=$(( I + 1 ))
        LABEL="${LOC} ${SIG} ${DIST}"
        LOG="${LOG_DIR}/cluster${SUFFIX}_${SIG}$([[ "$LEGACY" == "true" ]] && echo _legacy)_${DIST}.log"
        echo "================================================"
        echo "[*] - (${I}/${N_TOTAL}) ${LABEL} -> ${LOG}"
        T_RUN=$(date +%s)

        set -o pipefail
        "$PYTHON" cluster_latents.py --loc "$LOC" --signature "$SIG" --committee_distance "$DIST" \
            "${COMMON[@]}" 2>&1 | tee "$LOG"
        RC=$?
        set +o pipefail

        ELAPSED=$(fmt_elapsed $(( $(date +%s) - T_RUN )))
        if [[ $RC -eq 0 ]]; then
            RESULTS+=("${LABEL}: OK (${ELAPSED})")
        else
            N_FAILED=$(( N_FAILED + 1 ))
            RESULTS+=("${LABEL}: FAILED (exit ${RC})")
            echo "[!] - ${LABEL} failed with exit ${RC} (log: ${LOG}). Continuing."
            notify "Clustering ${LABEL}: FAILED (exit ${RC}). Continuing."
        fi
    done
    done
done

echo "================================================"
echo "[!] - Summary ($(fmt_elapsed $(( $(date +%s) - T_BATCH )))):"
printf '        %s\n' "${RESULTS[@]}"
notify "Clustering batch finished in $(fmt_elapsed $(( $(date +%s) - T_BATCH ))): ${N_FAILED} failed run(s). $(printf '%s | ' "${RESULTS[@]}")"
[[ $N_FAILED -eq 0 ]]
