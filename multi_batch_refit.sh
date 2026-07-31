#!/bin/bash

### refit WT for tE #####################################
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3params.json"
for DATASET in Exp1_WT_OP50 Exp1supp_WT_mixed 
do
    echo $DATASET
    sbatch batch_fit.sh -p $DATASET -o $DATASET"_tE_20260729" -s 3 -W 20000 -S 10000 -T False -E True -D False -t eye_init -d exclude -k 20260729 -x weibull -m $M_te
    :
done

### refit mutants for tE from WT larvae ##################
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3params.json"
for DATASET in Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    echo $DATASET
    sbatch batch_fit.sh -p $DATASET -o $DATASET"_tE_20260729" -s 3 -W 20000 -S 10000 -T False -E True -D False -t eye_init -d exclude -k 20260729 -x weibull -m $M_te
    :
done