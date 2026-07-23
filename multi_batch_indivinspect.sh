#!/bin/bash
BASE="/gpfs/soma_fs/scratch/src/boeger/LB015/"
for path in base_te_20260721_noexsample #base_te_20260624 #base_ted_20260624 base_tEd_20260624 # base_te_20260623_noconst
do
    #echo $path
    for FILE in `find $BASE$path -name "*.pkl" -not -name "*warmup*"`
    do
        echo $FILE
        sbatch batch_indivinspect.sh -p "Exp1_WT_larvae Exp1_WT_OP50" $FILE
        :
    done
done

### te WT from 23.06
#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260623_noconst/33108617_hmm_base_te_20260623_noconst_n3_params_bestgroup.json"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp1supp_WT_mixed" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1supp_WT_mixed_tE_20260623_noconst/33162042_hmm_Exp1supp_WT_mixed_tE_20260623_noconst_n3.pkl"
#sbatch batch_indivinspect.sh -m $M_te -p "Exp1_WT_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tE_20260623_noconst/33162040_hmm_Exp1_WT_larvae_tE_20260623_noconst_n3.pkl"
#sbatch batch_indivinspect.sh -m $M_te -p "Exp1_WT_OP50" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_OP50_tE_20260623_noconst/33162041_hmm_Exp1_WT_OP50_tE_20260623_noconst_n3.pkl"

### te WT from 24.06
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260624/33162038_hmm_base_te_20260624_n3_params_bestgroup.json"
#sbatch batch_indivinspect.sh -m $M_te -p "Exp1_WT_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tE_20260624/33173820_hmm_Exp1_WT_larvae_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh -m $M_te -p "Exp1_WT_OP50" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_OP50_tE_20260624/33173821_hmm_Exp1_WT_OP50_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp1supp_WT_mixed" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1supp_WT_mixed_tE_20260624/33173822_hmm_Exp1supp_WT_mixed_tE_20260624_n3.pkl"

### te mutants from 24.06
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tE_20260624/33173820_hmm_Exp1_WT_larvae_tE_20260624_n3_params_bestgroup.json"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp2_cat2_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp2_cat2_larvae_tE_20260624/33191999_hmm_Exp2_cat2_larvae_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp2_tbh1_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp2_tbh1_larvae_tE_20260624/33192000_hmm_Exp2_tbh1_larvae_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp2_tdc1_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp2_tdc1_larvae_tE_20260624/33192001_hmm_Exp2_tdc1_larvae_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp2_tph1_larvae" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp2_tph1_larvae_tE_20260624/33192002_hmm_Exp2_tph1_larvae_tE_20260624_n3.pkl"
#sbatch batch_indivinspect.sh  -m $M_te -p "Exp4_klp6HisCl_his10" "/gpfs/soma_fs/scratch/src/boeger/LB015/Exp4_klp6HisCl_his10_tE_20260624/33192003_hmm_Exp4_klp6HisCl_his10_tE_20260624_n3.pkl"

### tEd refit WT from 24.06
M_tEd="/gpfs/soma_fs/scratch/src/boeger/LB015/base_ted_20260624/33279251_hmm_base_ted_20260624_n3_params_bestgroup.json"
#M_tEd="/gpfs/soma_fs/scratch/src/boeger/LB015/base_tEd_20260624/33279255_hmm_base_tEd_20260624_n3_params_bestgroup.json"
BASE="/gpfs/soma_fs/scratch/src/boeger/LB015/"
pathpostfix=_tEd_20260624_refit33279251
#pathpostfix=_tEd_20260624_refit33279255
for path in Exp1_WT_larvae Exp1_WT_OP50 Exp1supp_WT_mixed
do
    #echo $path
    for FILE in `find $BASE$path$pathpostfix -name "*.pkl" -not -name "*warmup*"`
    do
        #echo sbatch batch_indivinspect.sh '-p' $path '-m' $M_tEd $FILE
        #sbatch batch_indivinspect.sh -p $path -m $M_tEd $FILE
        :
    done
done

### tEd refit mutants from 24.06
#M_tEd="/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tEd_20260624_refit33279251/33396875_hmm_Exp1_WT_larvae_tEd_20260624_refit33279251_n3_params_bestgroup.json"
M_tEd="/gpfs/soma_fs/scratch/src/boeger/LB015/Exp1_WT_larvae_tEd_20260624_refit33279255/33396883_hmm_Exp1_WT_larvae_tEd_20260624_refit33279255_n3_params_bestgroup.json"
BASE="/gpfs/soma_fs/scratch/src/boeger/LB015/"
#pathpostfix=_tEd_20260624_refit33279251
pathpostfix=_tEd_20260624_refit33279255
for path in Exp2_cat2_larvae Exp2_tbh1_larvae Exp2_tdc1_larvae Exp2_tph1_larvae Exp4_klp6HisCl_his10
do
    #echo $path
    for FILE in `find $BASE$path$pathpostfix -name "*.pkl" -not -name "*warmup*"`
    do
        #echo $FILE
        #sbatch batch_indivinspect.sh -p $path -m $M_tEd $FILE
        :
    done
done
