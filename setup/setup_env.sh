#!/bin/bash -l
# One-time setup of the main conda environment ("ecgpipe") on the BU SCC.
# Following the SCC guidance, nothing large goes into $HOME (10 GB limit): the
# environment and the conda package cache live in the project space instead.
#
# Run as a batch job from the repository root (output in setup_env.sh.o<jobid>):
#     qsub -P ec500wc -l h_rt=02:00:00 -pe omp 4 -cwd setup/setup_env.sh
# or directly in an interactive session:  bash setup/setup_env.sh
set -euo pipefail

ENV_ROOT=${ENV_ROOT:-/projectnb/ec500wc/projects/project_team_10/$USER/envs}
ENV_PREFIX=$ENV_ROOT/ecgpipe             # the environment itself
PKGS=$ENV_ROOT/conda_pkgs                # conda download cache
# qsub runs a copy of the script, so use the folder the job was submitted from.
REPO=${SGE_O_WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}

module load miniconda
mkdir -p "$ENV_ROOT" "$PKGS"
export CONDA_PKGS_DIRS=$PKGS

# Create the environment, or update it if it already exists.
if [ -d "$ENV_PREFIX" ]; then
    conda env update -p "$ENV_PREFIX" -f "$REPO/environment.yml" --prune
else
    conda env create -p "$ENV_PREFIX" -f "$REPO/environment.yml"
fi

# Install our own package (src/ecgpipe) in editable mode, so code changes apply at once.
"$ENV_PREFIX/bin/pip" install -e "$REPO"
"$ENV_PREFIX/bin/python" -m ipykernel install --user --name ecgpipe --display-name "Python (ecgpipe)"
echo "Done. Activate with:  module load miniconda && conda activate $ENV_PREFIX"
