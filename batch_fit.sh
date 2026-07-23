#!/bin/bash
#SBATCH -o logs/%j_hmm.out  #output file
#SBATCH -e logs/%j_hmm.err  #error file
#SBATCH -D ./               #working directory
#SBATCH -J numpyro_train    #job name
#SBATCH --partition=CPU     #partition
#SBATCH --nodes=1           #number of nodes
#SBATCH --cpus-per-task=4   #number of cpus requested per task
#SBATCH --mem=0             #real memory required per node, 0 grants access to all memory on each node
#SBATCH --time=1-00:00:00   #runtime

dur_scale=False
dur_dist='lognormal'
kernel_type='barkermh'
iterator_index=0
while getopts p:o:s:W:S:m:T:E:D:t:d:v:k:x:K:I: flag; do
  case $flag in
    p) pattern="${OPTARG}" ;;
    o) outid="${OPTARG}" ;;
    s) states="${OPTARG}" ;;
    W) warmup="${OPTARG}" ;;
    S) samples="${OPTARG}" ;;
    m) model="${OPTARG}" ;;
    T) fix_transition="${OPTARG}" ;;
    E) fix_emission="${OPTARG}" ;;
    D) fix_duration="${OPTARG}" ;;
    t) transition="${OPTARG}" ;;
    d) duration="${OPTARG}" ;;
    k) randomkey="${OPTARG}" ;;
    x) dur_dist="${OPTARG}" ;;
    K) kernel_type="${OPTARG}" ;;
    I) iterator_index="${OPTARG}" ;;
  esac
done

source .venv/bin/activate
srun python -u durHMM_WTboth_fixedargs.py -j $SLURM_JOB_ID -l $SLURM_JOB_ID"_hmm.out" \
-i "/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508" \
-o "/gpfs/soma_fs/scratch/src/boeger/LB015/"$outid"" \
-p $pattern \
--states $states \
--num_warmup $warmup \
--num_samples $samples \
--model_file $model \
--fix_transition $fix_transition \
--fix_emission $fix_emission \
--fix_duration $fix_duration \
--transition  $transition \
--duration $duration \
--dur_dist $dur_dist \
--randomkey $randomkey \
--kernel_type $kernel_type \
--iterator_index $iterator_index


mv logs/$SLURM_JOB_ID"_hmm.out" logs/$SLURM_JOB_ID"_hmm_"$outid"_n"$states".out"
mv logs/$SLURM_JOB_ID"_hmm.err" logs/$SLURM_JOB_ID"_hmm_"$outid"_n"$states".err"
