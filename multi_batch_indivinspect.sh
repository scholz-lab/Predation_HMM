#!/bin/bash
BASE="/gpfs/soma_fs/scratch/src/boeger/LB015/"
for FOLDER in base_te_20260729 #base_te_20260624 #base_ted_20260624 base_tEd_20260624 # base_te_20260623_noconst
do
    #echo $path
    for FILE in `find $BASE$FOLDER -name "*n3.pkl" -not -name "*warmup*"`
    do
        #echo $FILE
        #sbatch batch_indivinspect.sh -p "Exp1_WT_larvae" $FILE
        :
    done
done

### INDIV mutants for tE from WT larvae ##################
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3params.json"
for DATASET in Exp1_WT_OP50 Exp1supp_WT_mixed Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    #echo $DATASET
    for path in `find $BASE -maxdepth 1 -type d -name "*$DATASET*mala"`
    do
        for FILE in `find $path -name "*.pkl" -not -name "*warmup*"`
        do
            #echo $FILE
            #sbatch batch_indivinspect.sh -m $M_te -p $DATASET $FILE
            :
        done
    done
done

### INDIV receptor mutants for tE from WT larvae ##################
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3params.json"
for DATASET in Exp3_ser3_larvae Exp3_ser6_larvae Exp3_lgc55_larvae Exp3_ser2_larvae Exp3_octr1_larvae
do
    #echo $DATASET
    for path in `find $BASE -maxdepth 1 -type d -name "*$DATASET*mala"`
    do
        for FILE in `find $path -name "*.pkl" -not -name "*warmup*"`
        do
            #echo $FILE
            #sbatch batch_indivinspect.sh -m $M_te -p $DATASET $FILE
            :
        done
    done
done

### INDIV receptor mutants for tE from WT larvae ##################
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/Exp2_tbh1_larvae_tE_20260729_mala/36322657_hmm_Exp2_tbh1_larvae_tE_20260729_mala_n3params.json"
for DATASET in Exp3_ser3_larvae Exp3_ser6_larvae Exp3_lgc55_larvae #Exp3_ser2_larvae Exp3_octr1_larvae
do
    #echo $DATASET
    for path in `find $BASE -maxdepth 1 -type d -name "*$DATASET*mala"`
    do
        for FILE in `find $path -name "*.pkl" -not -name "*warmup*"`
        do
            #echo $FILE
            #sbatch batch_indivinspect.sh -m $M_te -p $DATASET $FILE
            :
        done
    done
done