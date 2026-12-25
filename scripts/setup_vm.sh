#!/bin/bash
# One-shot environment setup for a fresh Ubuntu 22.04/24.04 VM.
#
# Run once after `git clone` (or rsync) on a new machine:
#
#   cd ~/NeuCast && bash scripts/setup_vm.sh
#
# What it does
# ============
#
# 1. apt-installs Python venv tooling, tmux, htop, build essentials.
# 2. Creates ./venv with system python3 (whatever's available).
# 3. Installs requirements.txt (core deps).
# 4. Tries requirements-foundation.txt (Chronos / TimesFM / etc.) — failures
#    are non-fatal because foundation models are opt-in.
# 5. Smoke-tests: imports + TCN weight load with TF_USE_LEGACY_KERAS=1.
#
# Idempotent — safe to re-run on top of an existing venv. Will not
# rebuild venv if ./venv already exists, just upgrades inside it.

set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
echo "═══════════════════════════════════════════════"
echo "  NeuCast VM setup — using $($PY --version)"
echo "═══════════════════════════════════════════════"

# ─── 1. apt deps ──────────────────────────────────────────────────
if command -v apt-get >/dev/null; then
  echo ""
  echo "[1/5] Installing apt packages…"
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3-venv python3-pip build-essential libpq-dev \
    tmux htop jq 2>&1 | tail -5
else
  echo "[1/5] Non-apt system — skipping system packages (install python3-venv manually)"
fi

# ─── 2. venv ──────────────────────────────────────────────────────
echo ""
echo "[2/5] Python venv at ./venv"
if [ ! -d venv ]; then
  $PY -m venv venv
  echo "  created"
else
  echo "  already exists — reusing"
fi
source venv/bin/activate
pip install --upgrade -q pip wheel

# ─── 3. core deps ─────────────────────────────────────────────────
echo ""
echo "[3/5] pip install -r requirements.txt (core)"
pip install -q -r requirements.txt
echo "  done"

# ─── 4. optional foundation models ────────────────────────────────
echo ""
echo "[4/5] pip install -r requirements-foundation.txt (optional — failures OK)"
if pip install -q -r requirements-foundation.txt 2>&1 | tail -3; then
  echo "  all optional deps installed"
else
  echo "  some optional foundation packages failed — pipelines still work because"
  echo "  app.foundation does graceful fallback. To investigate, run:"
  echo "    pip install -r requirements-foundation.txt"
fi

# ─── 5. smoke test ────────────────────────────────────────────────
echo ""
echo "[5/5] Smoke test — imports + TCN weight load"
python - <<'PYEOF'
import os, sys
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf
import catboost, optuna, xgboost, lightgbm, hmmlearn, pyarrow
print(f"  TF        {tf.__version__}")
print(f"  CatBoost  {catboost.__version__}")
print(f"  Optuna    {optuna.__version__}")
print(f"  pyarrow   {pyarrow.__version__}")
try:
    from app.layers import CUSTOM_OBJECTS
    m = tf.keras.models.load_model("weights/best_model.h5",
                                    compile=False, custom_objects=CUSTOM_OBJECTS)
    print(f"  TCN load  OK  ({len(m.layers)} layers, input {m.input_shape})")
except FileNotFoundError:
    print("  TCN load  SKIP — weights/best_model.h5 not in repo (download or train first)")
except Exception as e:
    print(f"  TCN load  FAIL — {e}")
    sys.exit(1)
PYEOF

echo ""
echo "═══════════════════════════════════════════════"
echo "  Setup complete."
echo ""
echo "  Activate venv:    source venv/bin/activate"
echo "  Launch pipeline:  bash tools/run_all_experiments.sh"
echo "═══════════════════════════════════════════════"
