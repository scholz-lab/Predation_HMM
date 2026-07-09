#!/bin/bash

### refit WT for tE #####################################
#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260623_noconst/33108617_hmm_base_te_20260623_noconst_n3_params_bestgroup.json"
#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260624/33162038_hmm_base_te_20260624_n3_params_bestgroup.json"
for DATASET in Exp1_WT_larvae Exp1_WT_OP50 Exp1supp_WT_mixed 
do
    #echo $DATASET
    #sbatch batch_fit.sh -p $DATASET -o $DATASET"_tE_20260624" -s 3 -W 20000 -S 10000 -T False -E True -D False -t eye_init -d exclude -k 20260623 -x weibull -m $M_te
    :
done

### refit WT for tEd #####################################
M_ted="/gpfs/soma_fs/scratch/src/boeger/LB015/base_ted_20260624/33279251_hmm_base_ted_20260624_n3_params_bestgroup.json"
for DATASET in Exp1_WT_larvae Exp1_WT_OP50 Exp1supp_WT_mixed Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    echo $DATASET
    sbatch batch_fit.sh -p $DATASET -o $DATASET"_tEd_20260624_refit33279251" -s 3 -W 20000 -S 10000 -T False -E True -D False -t eye_init -d data_init -k 20260619 -x weibull -m $M_ted
    :
done

### refit mutants for tE from WT larvae ##################
#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tE_20260624/33173820_hmm_Exp1_WT_larvae_tE_20260624_n3_params_bestgroup.json"
for DATASET in Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    #echo $DATASET
    #sbatch batch_fit.sh -p $DATASET -o $DATASET"_tE_20260624" -s 3 -W 20000 -S 10000 -T False -E True -D False -t eye_init -d exclude -k 260624 -x weibull -m $M_te
    :
done

### refit mutants for tEd from WT larvae ##################
M_tEd="/gpfs/soma_fs/scratch/src/boeger/LB015/base_tEd_20260624/33279255_hmm_base_tEd_20260624_n3_params_bestgroup.json"
for DATASET in Exp1_WT_larvae Exp1_WT_OP50 Exp1supp_WT_mixed Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    echo $DATASET
    sbatch batch_fit.sh -p $DATASET -o $DATASET"_tEd_20260624_refit33279255" -s 3 -W 10000 -S 10000 -T False -E True -D False -t eye_init -d data_init -k 20260619 -x weibull -m $M_tEd
    :
done