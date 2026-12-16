#!/bin/bash
#N_LATENT=3
#for STEP_SIZE in 0.1 0.05 0.01 0.005 0.001 0.0005 0.0001
for N_LATENT in 2 3 4 #5 6
do
    # BASELINE MODEL ####################################
    # classic hmm
    #barkermh: -W 50000 -S 20000
    #nuts: -W 5000 -S 1000
    #sbatch batch_fit.sh -p "Exp1_WT_larvae" -o base_te_20260729 -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d exclude -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.001
    #sbatch batch_fit.sh -p "Exp1_WT_larvae Exp1_WT_OP50" -o base_te_20260729_celop50 -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d exclude -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.001
    #sbatch batch_fit.sh -p "Exp1_WT_OP50" -o base_te_20260729_op50 -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d exclude -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.001
    #sbatch batch_fit.sh -p "Exp1supp_WT_mixed" -o base_te_20260729_op50 -s $N_LATENT -W 50000 -S 10000 -m None -T False -E False -D False -t eye_init -d exclude -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.001
    # estimate all including duration 
    #sbatch batch_fit.sh -p "Exp1_WT_larvae" -o base_ted_20260729 -s $N_LATENT -W 30000 -S 10000 -m None -T False -E False -D False -t eye_init -d data_init -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.0001
    # estimate transition and duration fixing providing emission
    :
done

#M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260623_noconst/33108617_hmm_base_te_20260623_noconst_n3_params_bestgroup.json"
M_te="/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3params.json"
sbatch batch_fit.sh -p "Exp1_WT_larvae" -o base_tEd_20260729 -s 3 -W 20000 -S 10000 -m $M_te -T False -E True -D False -t eye_init -d data_init -k 20260729 -x weibull -K replicaexchangemc_mala -Z 0.001
