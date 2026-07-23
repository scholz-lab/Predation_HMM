# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy import stats
import argparse
import itertools
import time
from tqdm import tqdm
import json

import numpyro
import numpyro.distributions as dist

import jax
import jax.numpy as jnp
from jax import random

from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import trace_posterior_distplot, load_modelparams
from model_functions import equilibrium_distribution, hmm_viterbi

import arviz as az
from numpyro_stats import waic

# %%
def bout_duration(arr):
    """ 
    get the bout duration and corresponding state from arr
    """
    print(arr.shape)
    if len(arr.shape) > 1 and arr.shape[1] > 2:
        arr = np.append(arr, np.full((arr.shape[0],1), np.nan), axis=1).flatten()
    print(arr.shape)
    dim = 1 if len(arr.shape) <= 1 else arr.shape[1]
    bool_shift = np.any((arr[1:] != arr[:-1]).reshape(-1,dim), axis=1)
    idx_shift = np.arange(1, arr.shape[0])[bool_shift]
    arr_dur = np.diff(idx_shift, prepend=np.array([0]), append=np.array(len(arr)))
    arr_state = np.concatenate([arr[:-1][bool_shift],[arr[-1]]]).reshape(-1,dim)
    return arr_dur, arr_state

def bout_duration_dict(arr):
    """ 
    create a dict from bout durations in arr, containg found bout durations for each state in arr
    """
    arr_dur, arr_state = bout_duration(arr)
    dur = {}
    for s in np.unique(arr_state, axis=0).astype(int):
        dur[tuple(s)] = arr_dur[np.all(arr_state==s, axis=1)]
    return dur

# %%
# additional linestyles 
dashdotdotted = (0, (3, 5, 1, 5, 1, 5))
looselydashed = (0, (5, 10))
looselydotted =  (0, (1, 10))
def trace_posterior_distplot(mcmc=None, dist_params=None, dist_=dist.Poisson, dist_samples={},sample_kwargs={}, xlim=(0,10), ax=None, 
                             state_color=['#BB0A21','#FF680A','#ffa047','#0B305E','#6B0F67','#a24d91'], latent_linestyle=['--',':','-.',dashdotdotted,looselydashed,looselydotted]):
    if dist_params is None and mcmc is not None:
        dist_params = {}
        for param,ptype in dist_samples.items():
            trace_prob = mcmc.get_samples()[ptype]
            trace_prob_mean = np.median(trace_prob, axis=0)
            dist_params[param] = trace_prob_mean
    
    xx = np.linspace(*xlim,1000)
    if ax is None:
        fig, ax = plt.subplots(1, figsize=(6,3))
    poi = dist_(**dist_params).sample(sample_shape=(1000,), **sample_kwargs, )
    
    for l in range(poi.shape[1]):
        for s in range(poi.shape[2]):
            kde = stats.gaussian_kde(poi[:,l,s], )
            ax.plot(xx, kde(xx), color=state_color[s], ls=latent_linestyle[l])
    return ax

from numpyro.diagnostics import gelman_rubin
def get_rhat(mcmc=None, samples=None, mean=True):
    assert ((mcmc is not None) ^ (samples is not None)), 'either mcmc or samples must be set'
    if samples is None:
        samples = mcmc.get_samples(group_by_chain=True if mcmc.num_chains>1 else False)
    # Calculate R-hat for a specific parameter
    r_hat_param = {p:gelman_rubin(samples[p]) for p in samples.keys()}
    if mean:
        r_hat_param = {p:np.mean(r_hat_param[p]) for p in r_hat_param.keys()}
    return r_hat_param

def align_mcmc_chains(chains):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    """
    Align rows across MCMC chains to resolve label switching.
    Uses the first chain as reference and reorders rows in subsequent chains via cost_matrix linear_sum_assignment
    """
    ch, rows, n_val = chains.shape
    aligned = chains.copy()
    reference = aligned[0]
    sort_row_idx = jnp.ones((ch,rows),dtype=int)*jnp.arange(rows)
    # Align each chain to the reference (first chain)
    for chain_idx in range(1, ch):
        current = aligned[chain_idx]
        
        # Build cost matrix from pairwise distance between rows of reference and rows of current
        cost_matrix = jnp.zeros((rows, rows))
        for i in range(rows):
            for j in range(rows):
                cost_matrix = cost_matrix.at[i, j].set(jnp.sum(abs((reference[i] - current[j])**2)))
        # Solve the assignment problem: find permutation that minimizes total cost
        _, cur_row_idx = linear_sum_assignment(cost_matrix)
        
        # Apply the permutation to reorder rows
        aligned = aligned.at[chain_idx].set(current[cur_row_idx])
        sort_row_idx = sort_row_idx.at[chain_idx].set(cur_row_idx)
    
    return aligned, sort_row_idx

def get_aligned_params(mcmc=None, posterior_samples=None):
    assert mcmc is None or posterior_samples is None
    if posterior_samples is None:
        posterior_samples = mcmc.get_samples(group_by_chain=True)
    parameter_names = list(posterior_samples.keys())
    parameter_names.remove('logp')
    
    ch_emission = posterior_samples['em']#.reshape(n_ch,n_spl,3,6)
    ch_emission_mean = jnp.mean(ch_emission, axis=1)
    aligned_emissions,sort_row_idx = align_mcmc_chains(ch_emission_mean)
    aligned_posterior_samples = {}
    
    for p_name in parameter_names:
        ch_samples = posterior_samples[p_name]

        for ch in range(sort_row_idx.shape[0]):
            if p_name.startswith('tr'):
                ch_samples = ch_samples.at[ch].set(ch_samples[ch][:,sort_row_idx[ch]][:,:,sort_row_idx[ch]])
            else:
                ch_samples = ch_samples.at[ch].set(ch_samples[ch][:,sort_row_idx[ch]])
        aligned_posterior_samples[p_name] = ch_samples          
    return aligned_posterior_samples, posterior_samples, sort_row_idx

class HMM():
    """
    HMM class
    """
    def __init__(self, rng_key, A_ij, B_is, p_init=None, dur_param=None, dur_dist=dist.LogNormal):
        self.A_ij= A_ij
        self.B_is = B_is
        self.p_init = p_init if p_init is not None else jnp.ones(A_ij.shape[0])/A_ij.shape[0]
        self.dur_dist = dur_dist(**dur_param) if dur_param is not None else None

        self.rng_key = rng_key
    
    def random_hidden(self, size, rng=None):
        if rng is None:
            rng = np.random.default_rng()

        seq = jnp.zeros((size,), dtype=jnp.int32)
        self.rng_key, sub_key = random.split(self.rng_key)
        s_0 = dist.Categorical(self.p_init).sample(sub_key)
        seq = seq.at[0].set(s_0) 

        for t in jnp.arange(1, size, dtype=jnp.int32):
            self.rng_key, sub_key = random.split(self.rng_key)
            s_t = dist.Categorical(self.A_ij[seq[t-1]]).sample(sub_key)
            seq = seq.at[t].set(s_t)
        
        return seq

    def duration_prob(self, d):
        return jnp.exp(self.dur_dist.log_prob(jnp.array(d, dtype=float)))
        
    def survival_curve(self, d):
        return 1-self.dur_dist.cdf(jnp.array(d, dtype=float))
    
    def hazard_curve(self, d):
        return jnp.clip(self.duration_prob(d)/self.survival_curve(d),0,1)
    
    def plot_survival(self):
        gammas = self.dur_dist.sample(self.rng_key,(1000,))
        for i in range(len(self.dur_mu)):
            trace = gammas[:,i]
            xx = np.linspace(0,100,1000)
            kde = stats.gaussian_kde(trace)
            plt.plot(xx, (np.cumsum(kde(xx))/np.sum(kde(xx))))
    
    def sample(self,size,):
        rng = np.random.default_rng()
        
        hidden = self.random_hidden(size, rng=rng)

        obs_seq = jnp.zeros((size,), dtype=jnp.int32)
        t = 0
        obs_dur = 1
        while t < size:
            #print(t)
            modB_is = self.B_is[hidden[t]]
            if self.dur_dist is not None and t>=1 and hidden[t] == hidden[t-1]:
                hazard = self.hazard_curve(obs_dur+1)[obs_seq[t-1]]
                print(hazard, obs_dur)
                bool_idx = jnp.arange(self.B_is.shape[1])==obs_seq[t-1]
                #print(bool_idx)
                modB_is = modB_is.at[~bool_idx].multiply((hazard[bool_idx])/jnp.sum(modB_is[~bool_idx]))
                modB_is = modB_is.at[bool_idx].set(1-hazard[bool_idx])
            #print(jnp.round(modB_is,3))
            #print(jnp.round(self.B_is[hidden[t]],3),jnp.round(modB_is,3))

            modB_is = modB_is/jnp.sum(modB_is)
            #print(jnp.round(modB_is,3))
            self.rng_key, sub_key = random.split(self.rng_key)
            o_t = dist.Categorical(modB_is).sample(sub_key)
            obs_seq = obs_seq.at[t].set(o_t)
            #print(o_t)
            if t>=1:
                obs_dur = obs_dur+1 if obs_seq[t]==obs_seq[t-1] else 0
                #if obs_seq[t]!=obs_seq[t-1]:
                    #print('change obs')
            t+=1
        self.sequences = jnp.stack((hidden[:size], obs_seq))
        return obs_seq

def swap_symmetric_labelswitches(arr):
    pairs = list(itertools.combinations(range(arr.shape[1]),2))
    
    if len(arr.shape) == 3:
        x_ij = []
        mean_arr = jnp.mean(arr, axis=0)
        for idx, (i,j) in enumerate(pairs):
            max_diff_idx = jnp.argmax(abs(mean_arr[i]-mean_arr[j]))
            x_ij.append(arr[:,:,max_diff_idx])
        x_ij = jnp.stack(x_ij)
        
    y_ij = x_ij.copy()
    s = jnp.ones(arr.shape[:2])*jnp.arange(arr.shape[1])
    
    margin = 0.0
    for k in tqdm(range(1, len(arr))):
        swapped = {}
        for idx, (i,j) in enumerate(pairs):
            k_i = x_ij[idx,k,i]
            k_j = x_ij[idx,k,j]
            p_i = y_ij[idx,k-1,i]
            p_j = y_ij[idx,k-1,j]
            c1 = (k_i - p_i)**2 + (k_j - p_j)**2
            c2 = (k_j - p_i)**2 + (k_i - p_j)**2
            
            if c2 < c1 - margin:
                if i in swapped.keys() or j in swapped.keys():
                    print(f'USERWARNING {i} or {j} already in swapped.keys(): {swapped.keys()}', end=' ')
                swapped[i] = j
        for idx, (i,j) in enumerate(pairs):
            if (i,j) in swapped.items():
                y_ij = y_ij.at[idx,k,i].set(x_ij[idx,k,j])
                y_ij = y_ij.at[idx,k,j].set(x_ij[idx,k,i])
                s = s.at[k,i].set(j)  
                s = s.at[k,j].set(i)  
    return s

# %%
# main function
def main(mpath, basemodel, include):
    basemodel_params = load_modelparams(basemodel)
    
    infostr = '\n### Individual analysis ###'
    infostr += f'\nMCMC file: {mpath}'
    print(mpath)

    print(f'basemodel for comparision: {basemodel}')

    mfile = os.path.basename(mpath)
    mfile_split = mfile.replace('.pkl','').split('_')
    print(mfile_split)
    n_latent = [eval(w[1:]) for w in mfile_split if w.startswith('n') and len(w)==2][0]
    without_duration = 'te' in [s.casefold() for s in mfile_split]
    rng_key = random.PRNGKey(0)   

    # %% Load and prepare data ##################################################################################
    # load WT dataset
    exp_loc_batch = {}
    on = 'slurm' # or 'local'
    if on=='local':
        inpath = 'Z:/Data/erenboeger_2024'
    elif on=='slurm':
        inpath = '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'

    color_list = ['white','#BB0A21','#FF680A','#ffa047','#0B305E','#6B0F67','#a24d91']
    cmap = LinearSegmentedColormap.from_list('ppa',color_list, N=7)

    # create a multiindex DataFrame from Batch Files, If Batch files do not exist yet, creates them
    metric_multi = None
    dur_multi =  None
    for data_str in include:
        batch = BatchCondition(inpath, data_str)
        batch.load_json()
        exp_loc_batch[data_str] = batch.jsonpath
        metric_multi = append_df_to_multi(batch.load_data_from_keys('ethogram'), data_str, metric_multi)
        dur_multi = append_df_to_multi(batch.load_data_from_keys('mean duration'), data_str, dur_multi)
        
    dur_mean = dur_multi.mean(axis=1)/30 #now in sec
    dur_std = dur_multi.std(axis=1)/30 #now in sec
    init_dur = jnp.tile(jnp.array(dur_mean), n_latent).reshape(n_latent,-1) #repeat mean duration as prior for all latent states
    init_std = jnp.tile(jnp.array(dur_std), n_latent).reshape(n_latent,-1)

    data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]
    id_list = list(dur_multi.columns.get_level_values(1))

    # get durations of bouts and transfrom to without duration
    uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_list] #find indexes were change happened
    dur_obs_org = [jnp.diff(data_, prepend=-2) for data_ in uniq_idx]  #get difference between indexes as duration
    if without_duration:
        print('without duration')
        data_list = [data_list[i][uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation

    # prepare data as jax array
    lengths = np.array([len(o) for o in data_list])
    sorted_idx = np.argsort(lengths)[::-1]
    data_list = [data_list[s] for s in sorted_idx]
    dur_obs_org = [dur_obs_org[s] for s in sorted_idx]
    id_list = [id_list[s] for s in sorted_idx]
    data_obs = jnp.full((len(data_list), max(lengths)), -1)
    for i,d in enumerate(data_list):
        data_obs = data_obs.at[i,:len(d)].set(d)

    #######################################################################################################
    # %% Open MCMC file ###################################################################################
    with open(mpath, 'rb') as file:
        mcmc = pickle.load(file)

    # %% plot traces using arviz
    mcmc_arviz = az.from_numpyro(mcmc, log_likelihood=False)
    fig, axs = plt.subplots(len(mcmc.get_samples()),2, figsize=(10,2*len(mcmc.get_samples())))
    try:
        az.plot_trace(mcmc_arviz, axes=axs);
    except Exception as e:
        print(f'UserWarning: arviz could not be plotted because of {e}')
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','arvizorg.pdf')), bbox_inches='tight')
    plt.show()

    # %% check for chains with low std across samples in any parameter, which could indicate a chain that got stuck in a local mode
    posterior_samples = mcmc.get_samples(group_by_chain=True)
    affect_chain_across_keys = jnp.array([], dtype=int)
    for key in posterior_samples:
        low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-5
        affect_chain = jnp.where(jnp.any(low_std.reshape(mcmc.num_chains,-1), axis=1))[0]
        affect_chain_across_keys = jnp.hstack([affect_chain_across_keys,affect_chain])
        if jnp.any(low_std):
            print(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')
    affect_chain_across_keys = jnp.unique(affect_chain_across_keys)
    good = ~jnp.isin(jnp.arange(mcmc.num_chains), affect_chain_across_keys)

    n_ch = mcmc.num_chains
    n_spl = mcmc.num_samples // mcmc.thinning
    # %% sorting samples when symetric label switching occurred
    if True:
        swap_index = jnp.ones((n_ch, n_spl, mcmc._kwargs['n_states']))*jnp.arange(mcmc._kwargs['n_states'])
        for i,arr in enumerate(posterior_samples['em']):
            s_ = swap_symmetric_labelswitches(arr)
            swap_index = swap_index.at[i].set(s_)
        sorted_posterior_samples = {}
        for k in posterior_samples.keys():
            print(k)
            sorted_posterior_samples[k] = jnp.take_along_axis(posterior_samples[k], swap_index[...,None].astype(int), axis=2)
            if 'tr' in k:
                sorted_posterior_samples[k] = jnp.take_along_axis(sorted_posterior_samples[k], swap_index[:,:,None].astype(int), axis=3)
        print('Sorted switched labels within sampling.')
    else:
        sorted_posterior_samples = posterior_samples

    # %% aligning MCMC chains to resolve label switching
    if 'em' in sorted_posterior_samples.keys():
        aligned_posterior_samples, _, sort_index = get_aligned_params(posterior_samples=sorted_posterior_samples)
        print(sort_index)
    else:
        aligned_posterior_samples = mcmc.get_samples(group_by_chain=True)
    
    # %% plot traces using arviz
    mcmc_arviz = az.from_dict(aligned_posterior_samples)
    try:
        fig, axs = plt.subplots(len(aligned_posterior_samples),2, figsize=(10,2*len(aligned_posterior_samples)))
        az.plot_trace(mcmc_arviz, axes=axs);
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','arviz.pdf')), bbox_inches='tight')
        plt.show()
    except Exception as e:
        print(f'UserWarning: arviz could not be plotted because of {e}')

    #########################################################################################################################
    # %% Calculate statistics like rhat / waic / converged chains
    statistics = {}
    
    if len(good)>=2:
        log_posterior = posterior_samples['logp']
        statistics['mean_log'] =  jnp.mean(log_posterior).tolist()
        statistics['mean_log_perchain'] =  jnp.mean(log_posterior.reshape(log_posterior.shape[0],-1), axis=1).tolist()
        
        waic_score, eff_par = waic(log_posterior.reshape(-1,log_posterior.shape[-1]))
        statistics['waic'] =  {'score': waic_score.tolist(), 'n_eff': eff_par.tolist()}

        waic_score_ch, eff_par_ch = [],[]
        for ch in range(n_ch):
            w,e = waic(log_posterior[ch])
            waic_score_ch.append(w.tolist())
            eff_par_ch.append(e.tolist())
        statistics['waic_perchain'] = {'score': waic_score_ch,'n_eff':eff_par_ch}

        sel_posterior_samples = {k:v for k,v in aligned_posterior_samples.items() if k in ['tr','em', 'concentration_weibull', 'scale_weibull']}
        mean_rhat = get_rhat(samples=sel_posterior_samples, mean=True)
        statistics['mean_rhat'] = {k:v.tolist() for k,v in mean_rhat.items()}
        rhat = get_rhat(samples=sel_posterior_samples, mean=False)
        statistics['rhat'] = {k:v.tolist() for k,v in rhat.items()}
    
    with open(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','stats.json')), 'w') as file:
        json.dump(statistics, file)


    # %% plotting posterior distributions across chains
    plot_params = [p for p in ['em', 'tr'] if p in aligned_posterior_samples.keys()]
    for param in plot_params:
        trace = aligned_posterior_samples[param]
        trace_mean = jnp.mean(trace, axis=1)

        fig, axs = plt.subplots(2,trace.shape[0], figsize=(n_ch*2,3))
        for ch in range(trace.shape[0]):
            axs[0,ch].imshow(np.atleast_2d(trace_mean[ch]), vmin=0, vmax=1)
            for tr in trace[ch].reshape(n_spl,-1).T: 
                axs[1,ch].hist(tr, histtype='step')
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl',f'{param}_chains.svg')), bbox_inches='tight')
    
    # %% plotting posterior duration across chains
    aligned_posterior_samples_chmean = {k:jnp.mean(aligned_posterior_samples[k], axis=1) for k in aligned_posterior_samples.keys()}
    dur_param_names = {'weibull':{'concentration':'concentration_weibull', 'scale':'scale_weibull'},
                    'exponential':{'rate':'rate_exponential'}}
    dur_dist = {'weibull':dist.Weibull,
                'exponential': dist.Exponential}

    if not without_duration:
        fig, axs = plt.subplots(3, trace.shape[0], figsize=(n_ch*2,1.5*3))
        for ch in range(trace.shape[0]):
            try:
                trace_posterior_distplot(dist_params={k: aligned_posterior_samples_chmean[v][ch] for k,v in dur_param_names[mcmc._kwargs['dur_dist']].items()}, 
                                        dist_=dur_dist[mcmc._kwargs['dur_dist']], 
                                        sample_kwargs={'key':rng_key}, xlim=(0,40), ax=axs[0,ch])
            except Exception as e:
                print(f'Error encountered for chain {ch}: {e}')
        p_ax = 1
        for dp_name in dur_param_names[mcmc._kwargs['dur_dist']].values():
            trace_loc = aligned_posterior_samples[dp_name]
            for ch in range(trace.shape[0]):
                for tr in trace_loc[ch].reshape(n_spl,-1).T: 
                    axs[p_ax,ch].hist(tr, histtype='step')
            p_ax+=1
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','duration_chains.pdf')), bbox_inches='tight')

    # %% get Rhat values for all parameters, excluding chains with low std across samples in any parameter
    infostr += f'\nChains with low std across samples in any parameter: {affect_chain_across_keys}'
    infostr += f'\nChains used for good_Rhat calculation: {jnp.arange(n_ch)[good]}'
    if sum(good)>=2:
        aligned_posterior_samples_good = {k:v[good] for k,v in aligned_posterior_samples.items()}
        good_rhat = get_rhat(samples=aligned_posterior_samples_good, mean=False)
        good_rhat_mean = get_rhat(samples=aligned_posterior_samples_good, mean=True)
        infostr += f'\nMean Rhat across parameters for good chains: {good_rhat_mean}'
        infostr += f'\nRhat across parameters for good chains: {good_rhat}'
        aligned_posterior_samples = aligned_posterior_samples_good
    else:
        infostr += f'\nUSERWARNING: Too few chains passed check for low std! good_rhat cannot be calculated!'

    # %% posterior traces of emission and transition probabilities across chains and samples
    if 'em' in aligned_posterior_samples.keys():
        fig, axs = plt.subplots(n_latent, 6, figsize=(20,5))
        for i,j in itertools.product(range(n_latent),range(6)):
            axs[i,j].plot(aligned_posterior_samples['em'][:,:,i,j].T)
            axs[i,j].set_ylim(0,1)
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','emission_traces.pdf')), bbox_inches='tight')
        plt.show()

    if 'tr' in aligned_posterior_samples.keys():
        fig, axs = plt.subplots(n_latent,n_latent, figsize=(5,5))
        for i,j in itertools.product(range(n_latent),range(n_latent)):
            axs[i,j].plot(aligned_posterior_samples['tr'][:,:,i,j].T)
            axs[i,j].set_ylim(0,1)
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','transition_traces.pdf')), bbox_inches='tight')
        plt.show()

    # %% posterior traces of log_rec across chains and samples
    [print(str(k),': ',str(v.shape)) for k,v in posterior_samples.items()]
    log_rec = posterior_samples['logp']
    log_rec_mean = jnp.mean(log_rec.reshape(log_rec.shape[0],-1), axis=-1)
    infostr += f'\nlog_rec mean across chains: {log_rec_mean}'

    fig, ax = plt.subplots(1, figsize=(10,2))
    ax.plot(jnp.mean(log_rec.squeeze(), axis=-1).T, label=jnp.arange(log_rec.shape[0]))
    plt.legend(bbox_to_anchor=(1,1))
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','logp.pdf')), bbox_inches='tight')
    plt.show()

    # %% compute log joint density for mean posterior parameters
    # functions to init or inject duration for lognormal
    mu_lognormal = lambda m,s: jnp.log(m**2/jnp.sqrt(m**2 + s**2))
    std_lognormal = lambda m,s: jnp.sqrt(jnp.log(1 + m**2/s**2))
    mean_posterior = {k: jnp.mean(v.reshape(-1, *v.shape[2:]),axis=0) for k, v in aligned_posterior_samples.items()}
    if 'em' not in mean_posterior:
        mean_posterior['em'] = mcmc._kwargs['emission']
    if 'tr' not in mean_posterior:
        mean_posterior['tr'] = mcmc._kwargs['transition']
    mean_posterior['eq'] = equilibrium_distribution(mean_posterior['tr'])
    if not(basemodel is None or basemodel=='None'):
        basemodel_params['eq'] = equilibrium_distribution(basemodel_params['tr'])
    
    """
    from numpyro.infer.util import log_density
    model_kwargs = mcmc._kwargs
    for k in 
    model_kwargs

    with numpyro.handlers.seed(rng_seed=0):
        log_joint, _ = log_density(hmm_model_hazard, (data_obs,), model_kwargs, mean_posterior)

    infostr += f'\nlog joint density for mean posterior parameters: {log_joint}'
    """
    
    # %% write infostr to file
    print(infostr)
    with open(os.path.join(os.path.dirname(mpath), f"{os.path.basename(mpath).replace('.pkl','.txt')}"), 'w') as f:
        f.write(infostr)

    fig, axs = plt.subplots(1,4, figsize=(15,2), width_ratios=(1, n_latent,6,6))
    for i,post in enumerate(['tr', 'em']):
        trace_prob = mean_posterior[post]
        print(f'{post}: {trace_prob}')
        ax = axs[i+1].imshow(np.atleast_2d(trace_prob), vmin=0, vmax=1)
        plt.colorbar(ax, ax=axs[i+1])
    axs[0].imshow(np.atleast_2d(mean_posterior['eq']).T, vmin=0, vmax=1)
    try:
        trace_posterior_distplot(dist_params={k: mean_posterior[v][ch] for k,v in dur_param_names[mcmc._kwargs['dur_dist']].items()}, 
                                 dist_=dur_dist[mcmc._kwargs['dur_dist']], 
                                 sample_kwargs={'key':rng_key}, xlim=(0,40), ax=axs[2])
    except Exception as e:
        pass
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','posterior_mean.svg')), bbox_inches='tight')
    plt.show()

    if not(basemodel is None or basemodel=='None'):
        fig, axs = plt.subplots(1,3, figsize=(10,2), width_ratios=(1,n_latent,6))
        for i,post in enumerate(['tr', 'em']):
            post_refit = mean_posterior[post]
            post_base = basemodel_params[post]
            post_diff = post_refit-post_base
            print(f'{post} refit-base: {post_diff}')
            ax = axs[i+1].imshow(np.atleast_2d(post_diff), vmin=-.3, vmax=.3, cmap='bwr')
            plt.colorbar(ax, ax=axs[i+1])
        ax = axs[0].imshow(np.atleast_2d(mean_posterior['eq']-basemodel_params['eq']).T, vmin=-.5, vmax=.5, cmap='bwr')
        plt.colorbar(ax, ax=axs[0])
        plt.title(f'Diff from {os.path.basename(basemodel)}')
        plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','posterior_diffbase.svg')), bbox_inches='tight')
        plt.show()

    # %% save mean posterior as json for later use
    mean_posterior_list = {k: v.tolist() for k, v in mean_posterior.items()}
    with open(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','params.json')), 'w') as file:
        json.dump(mean_posterior_list, file, ensure_ascii=False)

    # %% calculate duration parameter for fixed duration
    uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_obs] #find indexes were change happened
    dur_obs = [jnp.diff(data_, prepend=-2) for data_ in uniq_idx] #get difference between indexes as duration
    uniq_obs = [data_obs[i,uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation

    uniq_obs_flat = jnp.hstack(uniq_obs)
    dur_obs_flat = jnp.hstack(dur_obs)
    dur_obstype = {s:dur_obs_flat[uniq_obs_flat==s] for s in range(0,6)}
    dur_obstype_mean = jnp.array([jnp.mean(dur_obstype[s]) for s in dur_obstype])
    dur_obstype_std= jnp.array([jnp.std(dur_obstype[s]) for s in dur_obstype])

    dur_obstype_mean = jnp.tile(dur_obstype_mean, n_latent).reshape(n_latent,6)
    dur_obstype_std = jnp.tile(dur_obstype_std, n_latent).reshape(n_latent,6)

    duration_params = {'lognormal': {'loc': mu_lognormal(dur_obstype_mean, dur_obstype_std), 'scale': std_lognormal(dur_obstype_mean, dur_obstype_std)},
                        'exponential': {'rate':(1/dur_obstype_mean)},
                        'weibull': {'concentration':(dur_obstype_mean/dur_obstype_std)-0.2, 'scale':dur_obstype_std},
                        'levy': {'loc':dur_obstype_mean, 'scale':dur_obstype_std}
                        }

    # %% injecting mean posterior into viterbi and plotting the resulting best path for each observation sequences
    if 'teD' in mfile_split:
        dur_param = duration_params[mcmc._kwargs['dur_dist']]
        dist_ = dur_dist[mcmc._kwargs['dur_dist']]
    if 'ted' in mfile_split or 'tEd' in mfile_split:
        dur_param = {k: mean_posterior[v] for k,v in dur_param_names[mcmc._kwargs['dur_dist']].items()}
        dist_ = dur_dist[mcmc._kwargs['dur_dist']]
    if without_duration:
        dist_ = None
        dur_param = None

    data_best_latent, data_delta, data_psi = hmm_viterbi(mean_posterior['tr'],
                                                mean_posterior['em'],
                                                data_obs, 
                                                dur_param = dur_param,
                                                duration = not without_duration
                                                )
    colors = plt.colormaps['viridis'](np.linspace(0, 1, n_latent+1))
    colors[0] = np.array([1,1,1,1])
    cmap_lat = ListedColormap(colors)
    fig, ax =  plt.subplots(1, figsize=(10,10), sharex=True)
    _ = ax.imshow(data_best_latent, aspect='auto', vmin=-1, vmax=n_latent-1,cmap=cmap_lat)
    plt.colorbar(_, ax=ax)
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','viterbi_latentonly.svg')), bbox_inches='tight')
    plt.show()

    latent_etho_dict = {id_list[i]: {'latent': data_best_latent[i].tolist(),
                                        'obs': data_obs[i].tolist(),
                                        'duration': dur_obs_org[i].tolist(),}
                                 for i in range(len(data_best_latent))}
    with open(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','_'+'-'.join(include)+'.json')), 'w') as f:
        json.dump(latent_etho_dict, f)

    fig, axs =  plt.subplots(10*2, figsize=(10,10), sharex=True)
    for s in range(0, 10*2, 2):
        obs = data_obs[s]
        best_pred= data_best_latent[s][None]

        axs[s].imshow(obs[None], aspect='auto', interpolation='None', vmin=-1, vmax=6, cmap=cmap)
        axs[s+1].imshow(best_pred, aspect='auto', vmin=0,vmax=6)
        pos = axs[s+1].get_position()
        axs[s+1].set_position([pos.x0, pos.y0 + 0.01, pos.width, pos.height])

    for ax, label in zip(axs.flatten(), ['observations','viterbi latent\nfrom infered param']):
        ax.set_yticks([0])
        ax.set_yticklabels([label])
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','viterbi.svg')), bbox_inches='tight')
    plt.show()

    # %% injecting posterior into HMMD model and sampling from it
    hmm = HMM(rng_key,
              mean_posterior['tr'], 
              mean_posterior['em'],
              dur_param = dur_param,
              dur_dist = dist_
              )

    hmm.sample(600)
    x_sample, y_sample = hmm.sequences

    fig, axs =  plt.subplots(2, figsize=(20,2), sharex=True)
    axs[0].imshow(y_sample[None], aspect='auto', interpolation='None', vmin=-1, vmax=6, cmap=cmap)
    axs[1].imshow(x_sample[None], aspect='auto', vmin=0,vmax=6)
    for ax, label in zip(axs, ['sampled observations','sampled latent\nfrom infered param']):
        ax.set_yticks([0])
        ax.set_yticklabels([label])
    plt.savefig(os.path.join(os.path.dirname(mpath),os.path.basename(mpath).replace('.pkl','sample.svg')), bbox_inches='tight')
    plt.show()

    ### warmup logp
    mpath_warmup = mpath.replace('.pkl','_warmup.pkl')
    with open(mpath_warmup, 'rb') as file:
        mcmc_w = pickle.load(file)

    posterior_warmup = mcmc_w.get_samples(group_by_chain=True)

    log_rec_w = posterior_warmup['logp']

    fig, ax = plt.subplots(1, figsize=(10,2))
    ax.plot(jnp.mean(log_rec_w.squeeze(), axis=-1).T, label=jnp.arange(log_rec_w.shape[0]))
    plt.legend(bbox_to_anchor=(1,1))
    plt.savefig(os.path.join(os.path.dirname(mpath_warmup),os.path.basename(mpath_warmup).replace('.pkl','logp.pdf')), bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    jax.config.update("jax_platforms", 'cpu')
    parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--mpath', default=None, type=str, help='path to mcmc file')
    parser.add_argument('--basemodel', default=None, type=str, help='path to basemodel file')
    parser.add_argument('--pattern', default=[], type=str, nargs='+', help='pattern')
    args = vars(parser.parse_args())
    print(args)

    mpath = args['mpath']
    basemodel = args['basemodel']
    include = args['pattern']

    main(mpath, basemodel, include)
