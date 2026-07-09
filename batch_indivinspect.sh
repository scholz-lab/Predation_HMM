#!/bin/bash
#SBATCH -o inspectindiv/%j_hmminspect.out  #output file
#SBATCH -e inspectindiv/%j_hmminspect.err  #error file
#SBATCH -D ./               #working directory
#SBATCH -J numpyro    #job name
#SBATCH --partition=CPU     #partition
#SBATCH --nodes=1           #number of nodes
#SBATCH --cpus-per-task=1   #number of cpus requested per task
#SBATCH --mem=0             #real memory required per node, 0 grants access to all memory on each node
#SBATCH --time=0-01:00:00   #runtime

source .venv/bin/activate

basemodel='None'
OPTIND=1
while getopts 'm:p:' flag; do
  case $flag in
    m) basemodel="${OPTARG}" ;;
    p) pattern="${OPTARG}" ;;
  esac
done
mcmcpath=${@:$OPTIND:1}

srun python -u inspect_modelindiv.py --mpath $mcmcpath --basemodel $basemodel --pattern $pattern

mv inspectindiv/$SLURM_JOB_ID"_hmminspect.out" inspectindiv/$SLURM_JOB_ID"_hmminspect_indiv.out"
mv inspectindiv/$SLURM_JOB_ID"_hmminspect.err" inspectindiv/$SLURM_JOB_ID"_hmminspect_indiv.err"