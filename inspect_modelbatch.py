# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle
from scipy import stats
import argparse

import numpyro
import numpyro.distributions as dist

import jax
import jax.numpy as jnp
from jax import random
import json

from matplotlib.colors import LinearSegmentedColormap

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model_fb, viterbi, trace_posterior_distplot, ModelUtils, init_to_custom
from numpyro_stats import waic

import arviz as az

# additional linestyles 
dashdotdotted = (0, (3, 5, 1, 5, 1, 5))
looselydashed = (0, (5, 10))
looselydotted =  (0, (1, 10))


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
    
import itertools
def pairwise_rhat(post_samples=None):
    """
    post_samples must have shape (num_chains,...). given as array for one parameter not as mcmc.get_samples() dict."""
    n_ch = post_samples.shape[0]
    r_matrix = jnp.full((n_ch, n_ch), 1)
    
    for i,j in list(itertools.combinations(range(n_ch), r=2)):
        r_hat = gelman_rubin(post_samples[jnp.array([i,j])])
        r_matrix = r_matrix.at[i,j].set(jnp.mean(r_hat))
        r_matrix = r_matrix.at[j,i].set(jnp.mean(r_hat))
    return r_matrix

import sklearn
def cluster_rhat(post_samples=None, distance_threshold=1.1): #1.1
    """
    post_samples must have shape (num_chains,...). given as array for one parameter not as mcmc.get_samples() dict."""
    n_ch = post_samples.shape[0]
    r_matrix = pairwise_rhat(post_samples)
    print(r_matrix)
    cl = sklearn.cluster.AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average', distance_threshold=distance_threshold).fit(r_matrix)
    group_idx = [jnp.arange(n_ch)[cl.labels_==i] for i in jnp.unique(cl.labels_)]
    return cl.labels_, group_idx


def align_mcmc_chains(chains,ref_id=0):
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

def get_aligned_params(mcmc, ref_id=0):
    posterior_samples = mcmc.get_samples(group_by_chain=True)
    parameter_names = list(posterior_samples.keys())
    parameter_names.remove('logp')
    if 'em'in posterior_samples.keys():
        ch_emission = posterior_samples['em']#.reshape(n_ch,n_spl,3,6)
        ch_emission_mean = jnp.mean(ch_emission, axis=1)
        aligned_emissions,sort_row_idx = align_mcmc_chains(ch_emission_mean, ref_id=ref_id)
        aligned_posterior_samples = {}
        
        for p_name in parameter_names:
            ch_samples = posterior_samples[p_name]
    
            for ch in range(sort_row_idx.shape[0]):
                if p_name.startswith('tr'):
                    ch_samples = ch_samples.at[ch].set(ch_samples[ch][:,sort_row_idx[ch]][:,:,sort_row_idx[ch]])
                else:
                    ch_samples = ch_samples.at[ch].set(ch_samples[ch][:,sort_row_idx[ch]])
            aligned_posterior_samples[p_name] = ch_samples   
    else:
        aligned_posterior_samples = posterior_samples
        sort_row_idx = jnp.ones((mcmc.num_chains,mcmc._kwargs['hidden_dim']),dtype=int)*jnp.arange(mcmc._kwargs['hidden_dim'])
    return aligned_posterior_samples, posterior_samples, sort_row_idx

def low_std_chains(mcmc):
    posterior_samples = mcmc.get_samples(group_by_chain=True)
    affect_chain_across_keys = jnp.array([], dtype=int)
    for key in posterior_samples:
        low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-5
        affect_chain = jnp.where(jnp.any(low_std.reshape(mcmc.num_chains,-1), axis=1))[0]
        affect_chain_across_keys = jnp.hstack([affect_chain_across_keys,affect_chain])
        if jnp.any(low_std):
            print(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')
    affect_chain_across_keys = jnp.unique(affect_chain_across_keys)
    return affect_chain_across_keys
# %%
# main function
def main(must, oneof, avoid):
    print(f'Input: must: {must}, oneof: {oneof}, avoid: {avoid}')
    must.append('.pkl')
    with_duration = False if oneof=='base_te' else True

    # load WT dataset
    exp_loc_batch = {}
    include = ['Exp1_WT_larvae', 'Exp1_WT_OP50']
    on = 'slurm' # or 'local'
    if on=='local':
        inpath = 'Z:/Data/erenboeger_2024'
        outpath = "C:/Users/boeger/data/LB015"
    elif on=='slurm':
        inpath = '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'
        outpath = "/gpfs/soma_fs/scratch/src/boeger/LB015"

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
    init_dur = jnp.tile(jnp.array(dur_mean), 3).reshape(3,-1) #repeat mean duration as prior for all latent states
    init_std = jnp.tile(jnp.array(dur_std), 3).reshape(3,-1)


    # %%
    data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]

    # get durations of bouts and transfrom to without duration
    if not with_duration:
        uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_list] #find indexes were change happened
        data_list = [data_list[i][uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation

    # prepare data as jax array
    lengths = np.array([len(o) for o in data_list])
    print('mean length all: ', np.mean(lengths))
    sorted_idx = np.argsort(lengths)[::-1]
    data_list = [data_list[s] for s in sorted_idx]
    data_obs = jnp.full((len(data_list), max(lengths)), -1)
    for i,d in enumerate(data_list):
        data_obs = data_obs.at[i,:len(d)].set(d)

    # %%
    mu_lognormal = lambda m,s: jnp.log(m**2/jnp.sqrt(m**2 + s**2))
    std_lognormal = lambda m,s: jnp.sqrt(jnp.log(1 + m**2/s**2))

    mu_lognormal(init_dur, init_std)

    # %%
    rng_key = random.PRNGKey(0)   
    #data_obs = jax.random.permutation(rng_key, data_obs)
    data_obs_len = jnp.array([jnp.sum(d>=0, axis=0) for d in data_obs])
    data_obs_long = data_obs[(data_obs_len//60)>=5]
    print('mean length long: ', jnp.mean(data_obs_len))
    
    # %%
    # ### Load model
    tc_path = []
    for root, dirs, files in os.walk(outpath):
        for fn in files:
            if any([f in fn for f in oneof]) and all([f in fn for f in must]) and not any([(f in fn or f in root) for f in avoid]):
                tc_path.append(os.path.join(root, fn))
    
    print(''.join([t+'\n' for t in tc_path]))

    # %%
    modelpath = []

    tc_path = sorted(tc_path)
    for mpath in tc_path:
        if mpath.endswith('.pkl'):
            try:
                with open(os.path.join(outpath,mpath), 'rb') as f:
                    mcmc = pickle.load(f)
                print(mpath)
                mcmc.print_summary()
                modelpath.append(os.path.join(outpath,mpath))
            except Exception as e:
                print('Error encountered for ', mpath)
                print(e)
                pass

    # %%
    model_rhat = {}
    model_waic = {}
    model_waic_all = {}
    model_convchains = {}
    model_latent = {}
    model_path = {}
    model_name = []
    for mpath in modelpath:
        rng_key = random.PRNGKey(1)

        infostr = ""  
        infostr += f"Model: {mpath}\n"

        mfile = os.path.basename(mpath)
        model_name.append(mfile)
        model_path[mfile] = mpath
        mfile_split = mfile.replace('.pkl','').split('_')
        n_latent = [eval(w[1:]) for w in mfile_split if w.startswith('n') and len(w)==2][0]
        model_latent[mfile] = n_latent
        
        with open(mpath, 'rb') as f:
            mcmc = pickle.load(f)

        infostr += f"Sampler: {mcmc.sampler}\n"

        posterior_samples = mcmc.get_samples(group_by_chain=True)
        affect_chain_across_keys = low_std_chains(mcmc)
        good = ~jnp.isin(jnp.arange(mcmc.num_chains), affect_chain_across_keys)
        model_convchains[mfile] = good
        
        if any([f in mpath for f in ['_te', 'teD','ted']]):
            aligned_posterior_samples, posterior_samples, sort_index = get_aligned_params(mcmc)
            converged_groups, converged_groups_idx = cluster_rhat(aligned_posterior_samples['em'])
        else:
            posterior_samples = mcmc.get_samples(group_by_chain=True)
            aligned_posterior_samples = posterior_samples
            converged_groups, converged_groups_idx = [jnp.zeros(mcmc.num_chains)], [jnp.arange(mcmc.num_chains)]
        
        infostr += f"Posterior keys: {list(aligned_posterior_samples.keys())}\n"
        infostr += f"Chains x Samples (warmup): {mcmc.num_chains} x {mcmc.num_samples} ({mcmc.num_warmup})\n"
    
        if 'logp' in posterior_samples.keys():
            mean_log = jnp.mean(posterior_samples['logp'])
            infostr += f"Mean log (sampling): {mean_log}\n"
            if sum(good) >=2:
                good_mean_log = jnp.mean(posterior_samples['logp'][good])
                infostr += f"Mean log (sampling) of converged chains: {good_mean_log}\n"
                best_group, best_log = 0, -jnp.inf
                for i,conv_group in enumerate(converged_groups_idx):
                    conv_mean_log = jnp.mean(posterior_samples['logp'][conv_group])
                    infostr += f"Mean log (sampling) of converged group {conv_group}: {conv_mean_log}\n"
                    if conv_mean_log > best_log:
                        best_group = i
                        best_log = conv_mean_log
            
            log_posterior = posterior_samples['logp']
            waic_score, eff_par = waic(log_posterior.reshape(-1,log_posterior.shape[-1]))
            infostr += f"WAIC: {waic_score}, with {eff_par} effective parameters\n"
            if sum(good) >=2:
                waic_score_good, eff_par_good = waic(log_posterior[good].reshape(-1,log_posterior.shape[-1]))
                infostr += f"WAIC of converged chains: {waic_score_good}, with {eff_par_good} effective parameters\n"
                for i,conv_group in enumerate(converged_groups_idx):
                    conv_waic_all, conv_eff_all = waic(log_posterior[conv_group].reshape(-1,log_posterior.shape[-1]))
                    conv_waic, conv_eff = jnp.zeros(len(conv_group)), jnp.zeros(len(conv_group))
                    for j,ch in enumerate(conv_group):
                        ws, ep = waic(log_posterior[ch])
                        conv_waic = conv_waic.at[j].set(ws)
                        conv_eff = conv_eff.at[j].set(ep)
                    infostr += f'WAIC of converged group {conv_group}: {conv_waic} (all: {conv_waic_all}), with {conv_eff} effective parameters (all: {conv_eff_all})\n'
                    if i==best_group:
                        model_waic[mfile] = conv_waic
                        model_waic_all[mfile] = conv_waic_all
                    infostr += f'WAIC of converged group {conv_group}: {conv_waic}, with {conv_eff} effective parameters\n'
                """
                good_waic, good_eff = jnp.zeros(sum(good)), jnp.zeros(sum(good))
                for j,ch in enumerate(jnp.arange(len(good))[good]):
                    ws, ep = waic(log_posterior[ch])
                    good_waic = good_waic.at[j].set(ws)
                    good_eff = good_eff.at[j].set(ep)
                infostr += f'WAIC of converged chains: {good_waic}, with {good_eff} effective parameters\n'
                model_waic[mfile] = good_waic
                """
            else:
                model_waic[mfile] = jnp.array([jnp.nan])
                model_waic_all[mfile] = jnp.array([jnp.nan])

        rhat_p = [k for k in ['tr','em', 'concentration_weibull', 'scale_weibull'] if k in aligned_posterior_samples.keys()]
        mean_rhat = get_rhat(samples=aligned_posterior_samples, mean=True)
        infostr += f"mean R_HAT per parameter: {mean_rhat}\n"
        rhat = get_rhat(samples={k:v for k,v in aligned_posterior_samples.items() if k in rhat_p}, mean=False)
        infostr += f"R_HAT per parameter: \n"+"".join([f'   {k}: {v}\n' for k,v in rhat.items()])
        if sum(good) >=2:
            good_rhat = get_rhat(samples={k:aligned_posterior_samples[k][good] for k in rhat_p})
            infostr += f'MEAN R_HAT converged chains: {good_rhat}\n'
            for i,conv_group in enumerate(converged_groups_idx):
                if len(conv_group) < 2:
                    conv_rhat = {k:jnp.array([jnp.nan]) for k in rhat_p}
                else:
                    conv_rhat = get_rhat(samples={k:aligned_posterior_samples[k][conv_group] for k in rhat_p}, mean=False)
                infostr += f'R_HAT converged groups {conv_group}: {conv_rhat}\n'
                if i==best_group:
                    model_rhat[mfile] = conv_rhat
        else:
            model_rhat[mfile] = {k:jnp.array([jnp.nan])  for k in aligned_posterior_samples.keys()}

        
        extra_fields = mcmc.get_extra_fields(group_by_chain=True)
        if 'accept_prob' in extra_fields.keys():
            accept_probs = extra_fields['accept_prob']  # Shape: (num_chains, num_samples)
            # Calculate mean acceptance rate for each chain
            print(type(accept_probs), accept_probs.shape)
            mean_accept_rates = jnp.mean(accept_probs, axis=1)
            # Print per-chain results
            for chain_idx, rate in enumerate(mean_accept_rates):
                infostr += f"Chain {chain_idx}: Mean Acceptance Rate = {rate:.4f}\n"

        print(infostr, '\n')
        with open(os.path.join(os.path.dirname(mpath), f"{os.path.basename(mpath).replace('.pkl','.txt')}"), 'w') as f:
            f.write(infostr)
        
        
        mean_posterior  = {k: jnp.mean(v[converged_groups_idx[best_group]].reshape(-1, *v.shape[2:]),axis=0) for k, v in aligned_posterior_samples.items()}
        

        fig, axs = plt.subplots(1,3, figsize=(15,2), width_ratios=(2,4,3))
        for i,post in enumerate(['tr', 'em']):
            if not post in mean_posterior.keys():
                plong = 'emission' if post=='em' else 'transition'
                mean_posterior[post] = mcmc._kwargs[plong]
                continue
            trace_prob = mean_posterior[post]
            axs[i].imshow(np.atleast_2d(trace_prob), vmin=0, vmax=1)
        if 'dur_lognormal' in posterior_samples.keys():
            try:
                trace_posterior_distplot(dist_params={'loc': mean_posterior['dur_lognormal'],'scale': mean_posterior['dur_stdlognormal']}, dist_=dist.LogNormal, 
                                        sample_kwargs={'key':rng_key}, xlim=(0,40), ax=axs[2])
            except KeyError:
                trace_posterior_distplot(dist_params={'loc': mean_posterior['dur_lognormal'],}, dist_=dist.LogNormal, 
                                        sample_kwargs={'key':rng_key}, xlim=(0,40), ax=axs[2])
            except Exception as e:
                print(e)
        plt.suptitle(f'mean posterior for best grouped chains {converged_groups_idx[best_group]}')
        plt.savefig(os.path.join(os.path.dirname(mpath), f"{os.path.basename(mpath).replace('.pkl','.svg')}"), bbox_inches='tight')
        plt.show()

        mean_posterior_list = {k: v.tolist() for k, v in mean_posterior.items()}
        with open(os.path.join(os.path.dirname(mpath), os.path.basename(mpath).replace('.pkl','_params_bestgroup.json')), 'w') as file:
            json.dump(mean_posterior_list, file, ensure_ascii=False)
    
    print('model_rhat', model_rhat)
    print('model_waic', model_waic)
    print('model_waic_all', model_waic_all)
    print('model_convchains', model_convchains)
    print('model_latent', model_latent)
    print('model_name', model_name)

    from matplotlib import gridspec
    import pandas as pd
    fig = plt.figure(figsize=(15,4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1])

    ax_rhat_top = fig.add_subplot(gs[0, 0])     # shows high range
    ax_rhat_bot = fig.add_subplot(gs[1, 0], sharex=ax_rhat_top)  # shows low range
    ax_waic = fig.add_subplot(gs[:, 1])
    ax_waic_twin = ax_waic.twinx()
    ax_chain = fig.add_subplot(gs[:, 2])

    #rhat_df = pd.DataFrame(model_rhat).T
    #rhat_arr = jnp.array(rhat_df.values)
    rhat_all = pd.DataFrame([])
    rhat_color = []
    for i,rp in enumerate(rhat_p):
        r_flat = {fn:mr[rp].flatten() for fn,mr in model_rhat.items()}
        r_flat = pd.DataFrame(dict([(k,pd.Series(v)) for k,v in r_flat.items()]))
        rhat_all = pd.concat([rhat_all,r_flat])
        rhat_color.append([i/len(rhat_p)]*len(r_flat))
        print(r_flat.shape, rhat_all.shape)
    rhat_color = list(itertools.chain.from_iterable(rhat_color))
    rhat_color = np.repeat(rhat_color,3).reshape(-1,3)
    rhat_arr = jnp.array(rhat_all.T.values)
    print(rhat_arr.shape, rhat_color.shape)
    above2 = np.unravel_index(np.argmin(rhat_arr.at[rhat_arr<2].set(jnp.inf)-2, axis=None), rhat_arr.shape)
    ax_rhat_top.set_ylim(jnp.round(rhat_arr[above2]-0.05,1),jnp.max(rhat_arr))
    ax_rhat_bot.set_ylim(.95,2)
    ax_rhat_top.set_ylim(2,10)
    ax_chain.set_ylim(-0.5,10.5)
    ax_rhat_top.set_title('rhat')
    ax_waic.set_title('waic')
    ax_chain.set_title('converged chains')

    for i,(m,l) in enumerate(model_latent.items()):
        ax_rhat_top.scatter(np.ones_like(rhat_arr[i])[rhat_arr[i]>2]*l,rhat_arr[i][rhat_arr[i]>2], ec=rhat_color[rhat_arr[i]>2]) 
        ax_rhat_bot.scatter(np.ones_like(rhat_arr[i])[rhat_arr[i]<2]*l,rhat_arr[i][rhat_arr[i]<2], ec=rhat_color[rhat_arr[i]>2]) 
       
        ax_waic.scatter(jnp.full_like(model_waic[m],l),model_waic[m]) 
        ax_waic_twin.scatter(l,model_waic_all[m], c='k') 
        ax_chain.scatter(l,jnp.sum(model_convchains[m]), label=m)
    # legend
    
    handles = []
    for i in range(len(rhat_p)):
        patch = mpatches.Patch(ec=np.array([[1,1,1]])*i/len(rhat_p), label=rhat_p[i])
        handles.append(patch)
    ax_rhat_top.legend(handles=handles)
    ax_chain.legend()
    # save
    plt.savefig(os.path.join(os.path.dirname(mpath), f"{'*'.join(must)}.pdf"), bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    jax.config.update("jax_platforms", 'cpu')
    parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--must', default=[], type=str, nargs='+', help='must-filter: e.g. base_te, base_ted, base_teD')
    parser.add_argument('--oneof', default=[''], type=str, nargs='+', help='one-of-filter, applies any(oneof): e.g. WTlarvae')
    parser.add_argument('--avoid', default=[], type=str, nargs='+', help='avoid-filter: e.g. ted, teD, uniform, debug')
    args = vars(parser.parse_args())

    oneof = args['oneof']
    must = args['must']
    avoid = args['avoid']

    main(must, oneof, avoid)