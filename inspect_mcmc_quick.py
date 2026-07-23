import os
import numpy as np
import pickle
import dill

import numpyro

import jax
import jax.numpy as jnp

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model_fb, viterbi, trace_posterior_distplot, ModelUtils, init_to_custom

jax.config.update("jax_platforms", 'cpu')

mpath = '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample'
mfile = ['35623291_hmm_base_te_20260721_yesexsample_n3.pkl']

for fn in mfile:
    mfile_path = os.path.join(mpath,fn)
    with open(mfile_path, 'rb') as f:
        mcmc = pickle.load(f)
    #print(mcmc.last_state.adapt_state.step_size)
    #print(mcmc.post_warmup_state.z['emission_logits'])
    print(mcmc._kwargs)