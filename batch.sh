#!/bin/bash
#SBATCH -o %j_hmmtrain.out
#SBATCH -e %j_hmmtrain.err
#SBATCH -D ./
#SBATCH -J numpyro_train
#SBATCH --partition=CPU-long
# --gpus=4
#SBATCH --nodes=1
#SBATCH --time=0-04:30:00
#SBATCH --mem=350G

source .venv/bin/activate

python -u durHMM_WTboth.py -s ${1} -l $SLURM_JOB_ID"_hmmtrain.out"

mv $SLURM_JOB_ID"_hmmtrain.out" $SLURM_JOB_ID"_"${1}"_hmmtrain.out"
mv $SLURM_JOB_ID"_hmmtrain.err" $SLURM_JOB_ID"_"${1}"_hmmtrain.err"