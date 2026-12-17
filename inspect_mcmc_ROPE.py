import os
import numpy as np
import pickle
import dill
import arviz as az
import json

import numpyro

import jax
import jax.numpy as jnp

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model_fb, viterbi, trace_posterior_distplot, ModelUtils, init_to_custom
import matplotlib.pyplot as plt
from numpyro_stats import waic

jax.config.update("jax_platforms", 'cpu')

def rope_analysis(posterior, r_low=-0.1, r_high=.1):
    """
    Perform ROPE analysis on a posterior distribution.

    Parameters:
    posterior (array-like): The posterior samples.
    r_low (float): The lower bound of the ROPE.
    r_high (float): The upper bound of the ROPE.

    Returns:
    dict: A dictionary containing the proportion of samples within the ROPE,
          below the ROPE, and above the ROPE.
    """
    r_low = np.array(r_low)*np.std(posterior)
    r_high = np.array(r_high)*np.std(posterior)
    in_rope = np.mean((posterior >= r_low) & (posterior <= r_high))
    below_rope = np.mean(posterior < r_low)
    above_rope = np.mean(posterior > r_high)

    interval = np.percentile(posterior, [2.5, 97.5])
    decision = 'Practically non-equivalent to 0' if (interval[0] > r_high or interval[1] < r_low) else 'Fail to reject null hypothesis'
    return {
        'rope': (r_low.tolist(), r_high.tolist()),
        'in_rope': in_rope.tolist(),
        'below_rope': below_rope.tolist(),
        'above_rope': above_rope.tolist(),
        'posterior_interval': interval.tolist(),
        'decision': decision
    }

def plot_hist_with_rope(posterior, r_low=-0.1, r_high=0.1, title='Histogram with 95% CI and ROPE'):
    """
    Plot histogram of posterior samples with ROPE highlighted.
    Parameters:
    posterior (array-like): The posterior samples.
    r_low (float): The lower bound of the ROPE.
    r_high (float): The upper bound of the ROPE.
    title (str): title for the histogram.
    """
    r_low = np.array(r_low)*np.std(posterior)
    r_high = np.array(r_high)*np.std(posterior)
    interval = np.percentile(posterior, [2.5, 97.5])
    posterior_conf = posterior[(posterior >= interval[0]) & (posterior <= interval[1])]
    interval_org = np.percentile(posterior, [0,100])

    fig = plt.figure(figsize=(8, 6))
    plt.hist(posterior, bins=30, ec='orange', histtype='step', label='Posterior Histogram')
    plt.hist(posterior_conf, bins=30, range=interval_org, ec='orange', fc='orange', histtype='stepfilled', label='95% CI')
    ylim = plt.ylim()
    plt.bar(r_low, ylim[1], r_high-r_low, ylim[0], align='edge', 
            ec='blue', fc='None', alpha=0.5, label='ROPE')
    plt.ylim(ylim)
    plt.title(title)
    plt.legend()
    return fig

base_mpath = '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260729/36208419_hmm_base_te_20260729_n3.pkl'
with open(base_mpath, 'rb') as f:
    base_mcmc = pickle.load(f)
base_posterior = base_mcmc.get_samples()
base_transition = base_posterior['transition']
base_transition_mean = jnp.mean(base_transition, axis=0)
base_transition_cent = base_transition - base_transition_mean[None]

mpath = '/gpfs/soma_fs/scratch/src/boeger/LB015/'
mfile = ['Exp1_WT_OP50_tE_20260729_mala/36321749_hmm_Exp1_WT_OP50_tE_20260729_mala_n3.pkl', 
         'Exp1supp_WT_mixed_tE_20260729_mala/36322655_hmm_Exp1supp_WT_mixed_tE_20260729_mala_n3.pkl', 
         'Exp2_cat2_larvae_tE_20260729_mala/36322656_hmm_Exp2_cat2_larvae_tE_20260729_mala_n3.pkl', 
         'Exp2_tbh1_larvae_tE_20260729_mala/36322657_hmm_Exp2_tbh1_larvae_tE_20260729_mala_n3.pkl', 
         'Exp2_tdc1_larvae_tE_20260729_mala/36322658_hmm_Exp2_tdc1_larvae_tE_20260729_mala_n3.pkl', 
         'Exp2_tph1_larvae_tE_20260729_mala/36322659_hmm_Exp2_tph1_larvae_tE_20260729_mala_n3.pkl', 
         'Exp4_klp6HisCl_his10_tE_20260729_mala/36322660_hmm_Exp4_klp6HisCl_his10_tE_20260729_mala_n3.pkl']

mfile = ['Exp3_lgc55_larvae_tE_20260729_mala/48400215_hmm_Exp3_lgc55_larvae_tE_20260729_mala_n3.pkl',
        'Exp3_ser3_larvae_tE_20260729_mala/48400213_hmm_Exp3_ser3_larvae_tE_20260729_mala_n3.pkl',
        'Exp3_ser6_larvae_tE_20260729_mala/48400214_hmm_Exp3_ser6_larvae_tE_20260729_mala_n3.pkl'
        ]

for relpath in mfile:
    mfile_path = os.path.join(mpath,relpath)
    outpath = os.path.dirname(mfile_path)
    fn = os.path.basename(mfile_path)
    with open(mfile_path, 'rb') as f:
        mcmc = pickle.load(f)

    posterior = mcmc.get_samples()
    transition = posterior['transition']
    transition_diff = transition - base_transition_mean[None]
    ROPE = {}
    for i in range(transition_diff.shape[1]):
        for j in range(transition_diff.shape[2]):
            ROPE[f'{i}->{j}'] = rope_analysis(transition_diff[:,i,j])
            fig = plot_hist_with_rope(transition_diff[:,i,j])
            plt.hist(base_transition_cent[:,i,j], bins=30, ec='k', histtype='step')
            plt.title(fig.axes[0].get_title() + f' {i}->{j}')
            plt.savefig(os.path.join(outpath,fn.replace('.pkl',f'_ROPE_hist_{i}-{j}.pdf')))
            plt.show()

    with open(os.path.join(outpath, fn.replace('.pkl','_ROPE.json')), 'w') as file:
        json.dump(ROPE, file, indent=4)


