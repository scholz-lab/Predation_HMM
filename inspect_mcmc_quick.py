import os
import numpy as np
import pickle
import dill
import arviz as az

import numpyro

import jax
import jax.numpy as jnp

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model_fb, viterbi, trace_posterior_distplot, ModelUtils, init_to_custom
import matplotlib.pyplot as plt
from numpyro_stats import waic

jax.config.update("jax_platforms", 'cpu')

mpath = '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260728_larvaeonly'
mfile = ['36165316_hmm_base_te_20260728_n3.pkl']

for fn in mfile:
    mfile_path = os.path.join(mpath,fn)
    with open(mfile_path, 'rb') as f:
        mcmc = pickle.load(f)
    #print(mcmc.last_state.adapt_state.step_size)
    #print(mcmc.post_warmup_state.z['emission_logits'])
    #print(mcmc._kwargs)
    #posterior_samples = mcmc.get_samples(group_by_chain=True)
    #print({k: posterior_samples[k].shape for k in posterior_samples.keys()})
    #mean_posterior_perchain = {k: jnp.mean(v.reshape(mcmc.num_chains, -1, *v.shape[2:]),axis=1) for k, v in posterior_samples.items()}
    #print({k: mean_posterior_perchain[k].shape for k in mean_posterior_perchain.keys()})

    mcmc_az = az.from_numpyro(mcmc)
    posterior_samples = mcmc.get_samples(group_by_chain=True)
    print('logp shape ', posterior_samples['logp'].shape)
    print('')
    waic_data = az.waic(mcmc_az, var_name='logp_factor', scale='deviance')
    print(waic_data)
    print('')
    waic_own = waic(posterior_samples['logp'], pointwise=False)
    print(waic_own)
    print('')
    data_fitted = mcmc._args[0]
    len_data_fitted = jnp.sum(data_fitted>=0, axis=1)
    log_posterior_rescaled = posterior_samples['logp'] / jnp.array(len_data_fitted)[...,None]
    waic_scaled = waic(log_posterior_rescaled, pointwise=False)
    print(waic_scaled)
    print('')
