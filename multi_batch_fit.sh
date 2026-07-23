#!/bin/bash

for N_LATENT in 3 #2 3 4 5 6
do
    # BASELINE MODEL ####################################
    # classic hmm
    #barkermh: -W 50000 -S 20000
    #nuts: -W 5000 -S 1000
    #sbatch batch_fit.sh -p "Exp1_WT_larvae Exp1_WT_OP50" -o base_te_20260721_yesexsample -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d exclude -k 20260721 -x weibull -K replicaexchangemc_mala
    # estimate all including duration 
    sbatch batch_fit.sh -p "Exp1_WT_larvae Exp1_WT_OP50" -o base_ted_20260721_yesexsample -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d data_init -k 20260721 -x weibull -K replicaexchangemc_mala
    # estimate transition and duration fixing providing emission
    :
done

#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260623_noconst/33108617_hmm_base_te_20260623_noconst_n3_params_bestgroup.json"
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260624/33162038_hmm_base_te_20260624_n3_params_bestgroup.json"
#sbatch batch_fit.sh -p "Exp1_WT_larvae Exp1_WT_OP50" -o base_tEd_20260624 -s 3 -W 20000 -S 20000 -m $M_te -T False -E True -D False -t eye_init -d data_init -k 260623 -x weibull
