#!/usr/bin/env bash
# Environment setup for goodhart-mol.
# Creates the `molrl` conda env per the project handoff.
# Docking (Uni-Dock / Vina-GPU) is NOT installed here — see README, it is a
# manual step gated on the re-dock RMSD validation.
set -eo pipefail

ENV_NAME="molrl"
PYTHON_VERSION="3.11"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
REINVENT_REPO="https://github.com/MolecularAI/REINVENT4"
REINVENT_DIR="${HOME}/src/REINVENT4"

log() { printf '\n=== %s ===\n' "$1"; }

source ~/anaconda3/etc/profile.d/conda.sh

log "create env ${ENV_NAME} (python ${PYTHON_VERSION})"
if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "env ${ENV_NAME} already exists, skipping create"
else
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi

conda activate "${ENV_NAME}"
python -c "import sys; print('python:', sys.version)"

log "rdkit (conda-forge)"
conda install -c conda-forge rdkit -y

log "torch (cu124)"
pip install torch --index-url "${TORCH_INDEX_URL}"

log "core scientific + tracking stack"
pip install molscore PyTDC wandb scikit-learn pandas matplotlib seaborn pytest pyyaml ruff black

log "structural biology stack"
pip install biopython prolif MDAnalysis py3Dmol

log "REINVENT4 source (reference, not pip-installed)"
mkdir -p "$(dirname "${REINVENT_DIR}")"
if [ -d "${REINVENT_DIR}/.git" ]; then
  echo "REINVENT4 already cloned at ${REINVENT_DIR}"
else
  git clone --depth 1 "${REINVENT_REPO}" "${REINVENT_DIR}"
fi

log "verification"
python - <<'PY'
import torch
import rdkit
from rdkit import Chem

print("rdkit:", rdkit.__version__)
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device:", torch.cuda.get_device_name(0))

mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
if mol is None:
    raise RuntimeError("RDKit failed to parse aspirin SMILES")
print("aspirin canonical:", Chem.MolToSmiles(mol))
PY

log "done"
echo "Activate with: conda activate ${ENV_NAME}"
