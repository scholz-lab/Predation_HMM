#!/bin/bash
#SBATCH -o %j_hmmtrain.out  #output file
#SBATCH -e %j_hmmtrain.err  #error file
#SBATCH -D ./               #working directory
#SBATCH -J numpyro_train    #job name
#SBATCH --partition=CPU     #partition
#SBATCH --nodes=1           #number of nodes
#SBATCH --cpus-per-task=4   #number of cpus requested per task
##SBATCH --gpus=4            #number of gpus per node
#SBATCH --mem=0             #real memory required per node, 0 grants access to all memory on each node
#SBATCH --time=1-00:00:00   #runtime

source .venv/bin/activate

srun python -u durHMM_WTboth.py -s ${1} -l $SLURM_JOB_ID"_hmmtrain.out" -i "/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508" -o "/gpfs/soma_fs/scratch/src/boeger/LB015" -p Exp1_WT_larvae Exp1_WT_OP50

mv $SLURM_JOB_ID"_hmmtrain.out" $SLURM_JOB_ID"_"${1}"_hmmtrain.out"
mv $SLURM_JOB_ID"_hmmtrain.err" $SLURM_JOB_ID"_"${1}"_hmmtrain.err"