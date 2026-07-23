#!/bin/bash
#sbatch batch_batchinspect.sh -m "20260624 te_" -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tE_ Exp1" -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tE_ " -o "Exp2 Exp4" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 ted " -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tEd " -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tEd Exp1 refit33279251" -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tEd Exp1 refit33279255" -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tEd refit33279251" -o "Exp2 Exp4" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260624 tEd refit33279255" -o "Exp2 Exp4" -a "warmup"


#sbatch batch_batchinspect.sh -m "20260714 te_" -o "_" -a "warmup"
#sbatch batch_batchinspect.sh -m "20260721 te_ yesexsample" -o "3562329 35623421" -a "warmup"
sbatch batch_batchinspect.sh -m "20260721 te_ noexsample" -o "3560782" -a "warmup"