# Sourced by the run_all_*.sh / migrate_to_numpy.sh batch scripts; not meant to be run directly.
#
# Picks the Python interpreter once, so the scripts do not hard-code `python` (missing on
# systems that only ship `python3`, or when the conda env is not activated) and so the
# notifier and the generators run under the same interpreter.
# Order: $PYTHON if set (e.g. PYTHON=~/anaconda3/envs/FLConsumption/bin/python), else
# `python`, else `python3`.

resolve_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        if ! command -v "$PYTHON" >/dev/null 2>&1; then
            echo "[!] - PYTHON='$PYTHON' was not found. Aborting."
            exit 1
        fi
    elif command -v python >/dev/null 2>&1; then
        PYTHON=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON=python3
    else
        echo "[!] - Neither python nor python3 found in PATH. Activate the project env" \
             "(e.g. conda activate FLConsumption) or set PYTHON=/path/to/python. Aborting."
        exit 1
    fi
    echo "[!] - Python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
}

# Fail fast if the interpreter cannot import the entry point (missing yaml/torch/...):
# otherwise every run of the batch fails the same way, one after the other.
check_python_module() {
    if ! "$PYTHON" -c "import $1" >/dev/null; then
        echo "[!] - '$PYTHON' cannot import $1 (see the error above). Activate the project env" \
             "(e.g. conda activate FLConsumption), install requirements.txt, or set PYTHON=/path/to/python. Aborting."
        exit 1
    fi
}
