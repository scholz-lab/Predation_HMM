import os
import sys

if 'SLURM_GPUS_ON_NODE' in os.environ:
    ntasks = eval(os.environ['SLURM_GPUS_ON_NODE'])
elif 'SLURM_CPUS_PER_TASK' in os.environ:
    ntasks = eval(os.environ['SLURM_CPUS_PER_TASK'])
else:
    ntasks = 1
os.environ['XLA_FLAGS'] = f'--xla_force_host_platform_device_count={ntasks}'

import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import argparse
import logging
import json

import numpyro
import numpyro.distributions as dist
from numpyro.infer.initialization import init_to_uniform, init_to_mean, init_to_feasible

import jax
import jax.numpy as jnp
from jax import random

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import init_to_custom, estimate_weibull_params, load_modelparams
from model_functions import run_mcmc, hmm_model_fw

jax.config.update("jax_enable_x64", True)  
numpyro.validation_enabled()

date = time.strftime("%d/%m/%y d/m/y")
timestr = time.strftime("%H:%M:%S: h:m:s")
comptime = int(time.time())

### Arguments 
parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-j", "--jobid", default='00000000', type=str, help="jobid")
parser.add_argument("-l", "--logfile", default=f'durHMM_WTboth_{comptime}.log', type=str, help="path to logfile")
parser.add_argument("-i", "--inpath", default='', type=str, help="inpath to data") #local: 'Z:/Data/erenboeger_2024'; slurm: '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'
parser.add_argument("-o", "--outpath", default='', type=str, help="outpath") #local: "C:/Users/boeger/data/LB015_HMM" ; slurm: '/gpfs/soma_fs/scratch/src/boeger/LB015'
parser.add_argument("-p", "--pattern", default=[], type=str, nargs='+', help="str for experiments to include") #['Exp1_WT_larvae', 'Exp1_WT_OP50']

parser.add_argument("--states", default=3, type=int, help="number of hidden states as list")
parser.add_argument("--num_warmup", default=20000, type=int, help="num_warmup")
parser.add_argument("--num_samples", default=20000, type=int, help="num_samples")
parser.add_argument("--randomkey", default=-1, type=int, help="random key")
parser.add_argument("--model_file", default='None', type=str, help='set model file from which to inject parameter')
parser.add_argument('--fix_transition', default='False', type=str, help='bool whether to inject transition from model_file')
parser.add_argument('--fix_emission', default='False', type=str, help='bool whether to inject emission from model_file')
parser.add_argument('--fix_duration', default='False', type=str, help='bool whether to inject emission from data')
parser.add_argument('--dur_dist', default='weibull', type=str, help='distreibution for duration one of lognormal, exponential, weibull, levy')
parser.add_argument('--transition', default='no_init', type=str, help='init or fix strategy for transitions: eye_init, no_init, model_fix')
parser.add_argument('--duration', default='no_init', type=str, help='init or fix strategy for duration: data_init, no_init, model_fix, data_fix, exclude')

parser.add_argument('--init_strategy_rest', default='{"s": "init_to_uniform"}', type=str, help='init strategy for duration: data, None')
parser.add_argument('--kernel_type', default='barkermh', type=str, help='barkermh, nuts')

### Setup ################################################################################################################################
args = vars(parser.parse_args())
for k in args.keys():
    if args[k]=='True' or args[k]=='False':
        args[k] = eval(args[k])

inpath = args['inpath']
outpath = args['outpath']
include = args['pattern']
jobid = args['jobid']
logfile = args['logfile']

n_behav = 6 # will not change
dur_dim = 'lxo'
eye_constrain = False

n_latent = args['states']
num_warmup = args['num_warmup']
num_samples = args['num_samples']
randomkey = args['randomkey'] if args['randomkey']>=0 else eval(jobid)
model_file = args['model_file']
fix_transition = args['fix_transition']
fix_emission = args['fix_emission']
fix_duration = args['fix_duration']
dur_dist = args['dur_dist']
arg_transition = args['transition']
arg_duration = args['duration']

init_rest_kwargs = json.loads(args['init_strategy_rest'])
init_strategy_rest = init_rest_kwargs.pop('s')
kernel_type = args['kernel_type']
#kernel_type = 'monitoredbarkermh'
#kernel_type = 'replicaexchangemc'

assert fix_transition == (arg_transition=='model_fix'), f'if fix_transition is {fix_transition} arg_duration cannot be {arg_transition}'
assert fix_duration == (arg_duration=='model_fix' or arg_duration=='data_fix'), f'if fix_duration is {fix_duration} arg_duration cannot be {arg_duration}'
if any([fix_transition, fix_emission]):
    assert model_file!='None', "'model_file' must be set if any of 'fix_transition', 'fix_emission' is True."
if arg_duration=='model_fix':
    raise NotImplementedError
    #TODO implement to fix duration from model_file

### Configure logging to point to stdout
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(logfile)
logger.info(f"Args to script: {args}")
logger.info(f'Script run at {date} {timestr}, random key: {randomkey}')

if not os.path.exists(outpath):
    os.makedirs(outpath)
logger.info(f'Outpath under {outpath}')

# Check whether on cpu or gpu
if 'SLURM_JOB_PARTITION' in os.environ and 'CPU' in os.environ['SLURM_JOB_PARTITION']:
    jax.config.update("jax_platforms", 'cpu')

logger.info(f"Devices ({ntasks}): {jax.devices()}")
logger.info(f"Total processes: {jax.process_count()}")

### Load Data ##################################################################################################################
# create a multiindex DataFrame from Batch Files, If Batch files do not exist yet, creates them
exp_loc_batch = {}
logger.info(f"Loading Dataset {include}, from {inpath}")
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
if dur_dim == 'o':
    init_dur = jnp.array(dur_mean) #
    init_std = jnp.array(dur_std) #
elif dur_dim=='lxo':
    init_dur = jnp.tile(jnp.array(dur_mean), n_latent).reshape(n_latent,-1) #repeat mean duration as prior for all latent states
    init_std = jnp.tile(jnp.array(dur_std), n_latent).reshape(n_latent,-1)
logger.info(f"Loaded ethogram and mean duration.")

# clean data
data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]
"""
if arg_duration != 'exclude':
    data_len = [len(d) for d in data_list]
    data_list = [data_list[i] for i in range(len(data_len)) if (data_len[i]/60)>=5]
    logger.info(f"Only kept recordings >=5 min duration")# and shuffled.")"""

# get durations of bouts and transfrom to without duration
if arg_duration == 'exclude':
    uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_list] #find indexes were change happened
    data_list = [data_list[i][uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation
    logger.info(f"Transformed data to data without durations.")#"""

# prepare data as jax array
lengths = np.array([len(o) for o in data_list])
sorted_idx = np.argsort(lengths)[::-1]
data_list = [data_list[s] for s in sorted_idx]
data_obs = jnp.full((len(data_list), max(lengths)), -1) #<- Carefull! model has to understand that it cannot sum obs -1 as valid data /alternative could be set to jnp.nan but this interfeers with debug settings
for i,d in enumerate(data_list):
    data_obs = data_obs.at[i,:len(d)].set(d)
logger.info(f"Converted data to jax array.")
logger.info(f'Mean lengths of arrays: {np.mean(lengths)}')

"""
o_total = jnp.stack([jnp.sum(data_obs==o) for o in range(6)])
goal = o_total - jnp.min(o_total)
removed = jnp.zeros(6)
remove_idx = []

o_count = jnp.stack([jnp.sum(data_obs==o, axis=1) for o in range(6)]).T
o_percentage = o_count/jnp.sum(o_count,axis=1)[:,None]

for i in jnp.argsort(goal)[::-1]:
    while removed[i]/goal[i] <= .9:
        idx = jnp.argmax(o_percentage[:,i])
        #if not any(removed + o_count[idx] > (goal+5)*2):
        remove_idx.append(idx)
        removed += o_count[idx]
        o_percentage = o_percentage.at[idx].set(0)
        
keep_idx = jnp.array([i for i in range(len(data_obs)) if i not in remove_idx])
data_obs = data_obs[keep_idx]

logger.info(f"Reduced overrepresentation: From total_counts: {o_total} to {o_total-removed}")"""
"""
if arg_duration != 'exclude':
    data_obs_len = jnp.array([jnp.sum(d>=0, axis=0) for d in data_obs])
    data_obs = data_obs[(data_obs_len/60)>=5]
    logger.info(f"Only kept recordings >=5 min duration")# and shuffled.")"""

### Load model param ##############################################################################################################
params = load_modelparams(model_file, outpath)

### Arguments for NUTS, HMCECS, MCMC and model ############################################################################################
#initialisation  

conc = jnp.ones_like(init_dur)
scale = jnp.ones_like(init_dur)
for i in range(init_dur.shape[0]):
    if dur_dim == 'lxo':
        for j in range(init_dur.shape[1]):
            c,s = estimate_weibull_params(init_dur[i,j], init_std[i,j])
            conc = conc.at[i,j].set(c)
            scale = scale.at[i,j].set(s)
    elif dur_dim == 'o':
        c,s = estimate_weibull_params(init_dur[i], init_std[i])
        conc = conc.at[i].set(c)
        scale = scale.at[i].set(s)

if fix_duration and arg_duration=='model_fix':
    duration_params = {dur_dist:{k.replace(durdist,'').replace('_',''):v for k,v in params.items() if dur_dist in k}}
else:
    duration_params = {'exponential': {'rate':(1/init_dur)},
                        'weibull': {'concentration':conc, 
                                    'scale':scale},
                        }
init_values = {'transition_logits': jnp.eye(n_latent)*3-2 if arg_transition=='eye_init' else None,}

for k,v in duration_params[dur_dist].items():
    init_values[k+'_'+dur_dist] = v if arg_duration=='data_init' else None                    
pop_init = [k for k,v in init_values.items() if v=='None' or v is None]
[init_values.pop(k,None) for k in pop_init]

#Kernel
kernel_kwargs={'target_accept_prob': 0.6,
               'dense_mass':True,
               'step_size':.001, #.5
               'kernel_type': kernel_type,
               'init_strategy':init_to_custom(values=init_values, init_strategy_rest='init_to_median')
               }
pop_nuts = [k for k,v in kernel_kwargs.items() if v=='None' or v is None]
[kernel_kwargs.pop(k,None) for k in pop_nuts]                

#MCMC
mcmc_kwargs={'num_warmup':num_warmup, 
             'num_samples':num_samples,
             'progress_bar':True, 
             'thinning':1, 
             'num_chains':ntasks, 
             'chain_method':'parallel',}

#model
model = hmm_model_fw
model_kwargs={'n_states':n_latent,
              'n_obs': n_behav,
              'transition':params['tr'] if fix_transition else None,
              'emission':params['em'] if fix_emission else None,
              'duration': duration_params[dur_dist] if fix_duration else arg_duration,
              'dur_dist': dur_dist,
              'dur_dim': dur_dim,
              'eye_constraint': eye_constrain, 
              }
pop_model = [k for k,v in model_kwargs.items() if v=='None' or v is None]
[model_kwargs.pop(k,None) for k in pop_model]

#logging
logger.info(f"Arguments used for mcmc:"\
            f"  kernel kwargs: {kernel_kwargs}"\
            f"  mcmc kwargs: {mcmc_kwargs}"\
            f"  model kwargs: {model_kwargs}")
logger.info(f"Model used: {model}")

### Check structure
logger.info(f"Checking model structure")
with numpyro.handlers.seed(rng_seed=0):
    trace = numpyro.handlers.trace(model).get_trace(data_obs, **model_kwargs)
logger.info(numpyro.util.format_shapes(trace))

### Prepare running
rng_key = random.PRNGKey(randomkey)
logger.info(f"Running mcmc for {n_behav} observables and {n_latent} latent states with random key {rng_key}\n")

outfn = os.path.join(outpath, f'{jobid}_hmm_{os.path.basename(outpath)}_n{n_latent}.pkl')

### RUN #######################################################################################################################################
mcmc = run_mcmc(rng_key, data_obs,
                model_kwargs=model_kwargs,
                kernel_kwargs=kernel_kwargs, 
                mcmc_kwargs=mcmc_kwargs,
                outpath=outfn,
                model=model)
logger.info(mcmc.print_summary())

### Check posterior samples if low variance indicating singlular values
posterior_samples = mcmc.get_samples(group_by_chain=True)
for key in posterior_samples:
    low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-10
    affect_chain = jnp.where(jnp.any(low_std.reshape(ntasks,-1), axis=1))[0]
    if jnp.any(low_std):
        logger.info(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')
logger.info(f"MCMC object saved under {outfn}\n")

mean_posterior = {k: jnp.mean(v.reshape(-1, *v.shape[2:]), axis=0) for k,v in posterior_samples.items()}

for key, posterior in mean_posterior.items():
    logger.info(f'{key}:\n{posterior}')

mean_posterior_list = {k: v.tolist() for k, v in mean_posterior.items()}
with open(os.path.join(os.path.dirname(outfn),os.path.basename(outfn).replace('.pkl','params.json')), 'w') as file:
    json.dump(mean_posterior_list, file, ensure_ascii=False)

                    