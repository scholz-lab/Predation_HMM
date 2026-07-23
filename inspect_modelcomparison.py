import os
import json
import re
import pandas as pd
import numpy as np
import itertools
import matplotlib.pyplot as plt
from matplotlib import gridspec
import matplotlib.patches as mpatches

"""stat_files = ['/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample/35623421_hmm_base_te_20260721_yesexsample_n2stats.json',
              '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample/35623291_hmm_base_te_20260721_yesexsample_n3stats.json',
              '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample/35623292_hmm_base_te_20260721_yesexsample_n4stats.json',
              '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample/35623293_hmm_base_te_20260721_yesexsample_n5stats.json',
              '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_yesexsample/35623294_hmm_base_te_20260721_yesexsample_n6stats.json',
             ]"""

inpath = '/gpfs/soma_fs/scratch/src/boeger/LB015/base_te_20260721_noexsample'
outpath = inpath
stat_files = []
for f in os.listdir(inpath):
    if 'stats.json' in f:
        stat_files.append(os.path.join(inpath, f))
print(stat_files)

fns, mean_log, mean_log_perchain, n_states = [],[],[],[]
waic, waic_perchain, mean_rhat, rhat = {},{},{},{}

def merge_dicts(d1,d2):
    for k in d2.keys():
        if k in d1.keys():
            d1[k] = [*d1[k], d2[k]]
        else:
            d1[k] = [d2[k]]
    return d1
    
for fpath in stat_files:
    fn = os.path.basename(fpath).split('.')[0]
    n_ = eval(re.findall(r'_n[1-9]', fn)[0][-1])
    with open(fpath, 'r') as file:
        stats = json.load(file)
    mean_log.append(stats['mean_log'])
    mean_log_perchain.append(stats['mean_log_perchain'])
    waic = merge_dicts(waic, stats['waic'])
    waic_perchain = merge_dicts(waic_perchain, stats['waic_perchain'])
    mean_rhat = merge_dicts(mean_rhat, stats['mean_rhat'])
    rhat = merge_dicts(rhat, stats['rhat'])
    fns.append(fn)
    n_states.append(n_)


rhat_all = pd.DataFrame([])
rhat_color = []
rhat_p = ['em','tr']
for i,p in enumerate(rhat_p):
    r_flat = pd.DataFrame([np.array(r).flatten() for r in rhat[p]])
    r_flat.columns = pd.MultiIndex.from_product([[p],r_flat.columns])
    rhat_all = pd.concat([rhat_all,r_flat], axis=1)
    rhat_color.append([i/len(rhat_p)]*r_flat.shape[1])
    print(r_flat.shape, rhat_all.shape)

rhat_color = list(itertools.chain.from_iterable(rhat_color))
rhat_color = np.repeat(rhat_color,3).reshape(-1,3)
rhat_arr = np.array(rhat_all.values)
print(rhat_arr.shape, rhat_color.shape)

fig = plt.figure(figsize=(12,4), layout='tight')
gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1])

ax_rhat_top = fig.add_subplot(gs[0, 0])     # shows high range
ax_rhat_bot = fig.add_subplot(gs[1, 0], sharex=ax_rhat_top)  # shows low range
ax_waic = fig.add_subplot(gs[:, 1])
ax_waic_twin = ax_waic.twinx()
ax_log = fig.add_subplot(gs[:, 2])

_arr = np.nan_to_num(rhat_arr, np.inf)
_arr[_arr<2] = np.inf
above2 = np.unravel_index(np.argmin(_arr), _arr.shape)
ax_rhat_top.set_ylim(10**(len(str(int(rhat_arr[above2])))-1), 10**(len(str(int(np.nanmax(rhat_arr))))))
ax_rhat_bot.set_ylim(.95,2)
ax_rhat_top.set_yscale('log')
ax_rhat_top.set_title('rhat')
ax_waic.set_title('waic')
ax_rhat_bot.axhline(1.1, c='k', ls=':')

for i,(m,l) in enumerate(zip(fns, n_states)):
    ax_rhat_top.scatter(np.ones_like(rhat_arr[i])[rhat_arr[i]>2]*l,rhat_arr[i][rhat_arr[i]>2], ec='k') 
    ax_rhat_bot.scatter(np.ones_like(rhat_arr[i])[rhat_arr[i]<2]*l,rhat_arr[i][rhat_arr[i]<2], ec='k') 
   
    ax_waic.scatter(np.full(len(waic_perchain['score'][i]),l),waic_perchain['score'][i], ec='k') 
    ax_waic_twin.scatter(l,waic['score'][i], c='k', marker='x') 

    ax_log.scatter(np.full(len(mean_log_perchain[i]),l),mean_log_perchain[i], ec='k') 
    ax_log.scatter(l,mean_log[i], c='k', marker='x')
ax_rhat_bot.set_ylabel('rhat score')
ax_waic.set_ylabel('waic score, indiv. parameters (dots)')
ax_waic_twin.set_ylabel('waic score, all parameters (cross)')
ax_log.set_ylabel('mean log probability of chains (dots), overall (cross)')
for ax in [ax_rhat_bot, ax_waic, ax_log]:
    ax.set_xlabel('n_states')

plt.savefig(os.path.join(outpath,'model_comparision.pdf'),bbox_inches='tight')
plt.show()