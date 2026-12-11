#!/bin/bash -l
# One-time setup of a SEPARATE conda environment ("fairseq") for the ECG-FM embeddings
# (step 3). ECG-FM is built on fairseq-signals, which pins older library versions, so it
# is kept apart from the main environment.
#
# Run as a batch job from the repository root:
#     qsub -P ec500wc -l h_rt=02:00:00 -pe omp 4 -cwd setup/setup_ecgfm_env.sh
set -euo pipefail

ENV_ROOT=${ENV_ROOT:-/projectnb/ec500wc/projects/project_team_10/$USER/envs}
ENV_PREFIX=$ENV_ROOT/fairseq
PKGS=$ENV_ROOT/conda_pkgs
REPO=${SGE_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}
FS_DIR=$REPO/external/fairseq-signals    # third-party code, excluded from Git

module load miniconda
mkdir -p "$ENV_ROOT" "$PKGS" "$REPO/external"
export CONDA_PKGS_DIRS=$PKGS

[ -d "$ENV_PREFIX" ] || conda create -y -p "$ENV_PREFIX" python=3.10 pip
PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install pip==24.0           # newer pip versions reject fairseq-signals' metadata

# fairseq-signals (the library ECG-FM is built on), installed from its GitHub repository.
[ -d "$FS_DIR" ] || git clone https://github.com/Jwoo5/fairseq-signals "$FS_DIR"
"$PY" -m pip install -e "$FS_DIR"
"$PY" -m pip install huggingface-hub pandas scipy scikit-learn matplotlib joblib ipykernel
"$PY" -m pip install -e "$REPO"          # makes src/ecgpipe importable

"$PY" -m ipykernel install --user --name fairseq --display-name "Python (fairseq, ECG-FM)"
# Quick check that the library and PyTorch import.
"$PY" -c "import fairseq_signals, torch; print('fairseq_signals OK | torch', torch.__version__)"
echo "Done. Environment: $ENV_PREFIX"
