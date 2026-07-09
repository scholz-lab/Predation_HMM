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
from jax.experimental import mesh_utils
#from jax.sharding import PositionalSharding
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from matplotlib.colors import LinearSegmentedColormap

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model, hmm_model_fb, viterbi, trace_posterior_distplot, ModelUtils, run_mcmc, init_to_custom, run_svi


date = time.strftime("%d/%m/%y d/m/y")
timestr = time.strftime("%H:%M:%S: h:m:s")
comptime = int(time.time())

### Arguments 
#standard
parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-s", "--states", default=3, type=int, help="number of hidden states as list")
parser.add_argument("-l", "--logfile", default=f'durHMM_WTboth_{comptime}.log', type=str, help="path to logfile")
parser.add_argument("-i", "--inpath", default='', type=str, help="inpath to data") #local: 'Z:/Data/erenboeger_2024'; slurm: '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'
parser.add_argument("-o", "--outpath", default='', type=str, help="outpath") #local: "C:/Users/boeger/data/LB015_HMM" ; slurm: '/gpfs/soma_fs/scratch/src/boeger/LB015'
parser.add_argument("-p", "--pattern", default=[], type=str, nargs='+', help="str for experiments to include") #['Exp1_WT_larvae', 'Exp1_WT_OP50']
parser.add_argument("-j", "--jobid", default='00000000', type=str, help="jobid")
parser.add_argument("-rk", "--randomkey", default=-1, type=int, help="random key")
# tryout
parser.add_argument("-e", "--emission_init", default='structured', type=str, help="emission init: structured or like_result") #local: "C:/Users/boeger/data/LB015_HMM" ; slurm: '/gpfs/soma_fs/scratch/src/boeger/LB015'
parser.add_argument("-a", "--acc_prob", default=.8, type=float, help="acceptance_probability")
parser.add_argument("-d", "--densemass", default=True, type=bool, help="dense mass")
parser.add_argument("-k", "--kernel", default='barkermh', type=str, help="which kernel: barkermh, nuts, hmcecs+nuts")
parser.add_argument("-nw", "--num_warmup", default=20000, type=int, help="num_warmup")
parser.add_argument("-ns", "--num_samples", default=20000, type=int, help="num_samples")
parser.add_argument("-is", "--init_strategy", default='init_to_uniform', type=str, help="init_strategy")
parser.add_argument("-ik", "--init_kwargs", default='{}', type=str, help="kwargs for init_strategy")


### Setup
args = vars(parser.parse_args())
n_latent = args['states']
logfile = args['logfile']
inpath = args['inpath']
outpath = args['outpath']
include = args['pattern']
jobid = args['jobid']
randomkey = args['randomkey'] if args['randomkey']>=0 else jobid

which_kernel = args['kernel']
how_emission_init = args['emission_init']
acp = args['acc_prob']
dm = args['densemass']
num_warmup = args['num_warmup']
num_samples = args['num_samples']
init_strategy_rest = args['init_strategy']
strategy_kwargs = json.loads(args['init_kwargs'])

n_behav = 6 # will not change

### Configure logging to point to stdout
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(logfile)
logger.info(f'Script run at {date} {timestr}, random key: {randomkey}')

if not os.path.exists(outpath):
    os.makedirs(outpath)
logger.info(f'Outpath under {outpath}')

# Automatically detects Slurm environment variables
#jax.distributed.initialize()
# Check whether on cpu or gpu
if 'SLURM_JOB_PARTITION' in os.environ and 'CPU' in os.environ['SLURM_JOB_PARTITION']:
    jax.config.update("jax_platforms", 'cpu')

logger.info(f"Global devices ({ntasks}): {jax.devices()}")
logger.info(f"Total processes: {jax.process_count()}")
logger.info(f"Process index: {jax.process_index()}")
logger.info(f"Local devices: {jax.local_devices()}")

### Load Data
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
init_dur = jnp.tile(jnp.array(dur_mean), n_latent).reshape(n_latent,-1) #repeat mean duration as prior for all latent states
init_std = jnp.tile(jnp.array(dur_std), n_latent).reshape(n_latent,-1)
logger.info(f"Loaded ethogram and mean duration.")

# clean data
data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]

# get durations of bouts and transfrom to without duration
uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_list] #find indexes were change happened
data_list = [data_list[i][uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation
logger.info(f"Transformed data to data without durations.")#"""

# prepare data as jax array
lengths = np.array([len(o) for o in data_list])
data_obs = jnp.full((len(data_list), max(lengths)), -1)
for i,d in enumerate(data_list):
    data_obs = data_obs.at[i,:len(d)].set(d)
# shuffle data
data_obs = jax.random.permutation(random.PRNGKey(0), data_obs)
logger.info(f"Converted data to jax array and shuffled.")

# functions to init or inject duration for lognormal
mu_lognormal = lambda m,s: jnp.log(m**2/jnp.sqrt(m**2 + s**2))
std_lognormal = lambda m,s: jnp.sqrt(jnp.log(1 + m**2/s**2))

### inits to try
emission_init = {'like_result':jnp.log(jnp.array([[.31,.3,.3,.03,.03,.03],[.03,.03,.03,.31,.3,.3],[.03,.03,.31,.03,.3,.3]])),
                 'structured': jnp.log(jnp.array([[.3,.3,.1,.1,.1,.1],[.1,.1,.3,.3,.1,.1],[.1,.1,.1,.1,.3,.3]])),
                 'not_init':None}
init_values={'transition_logits':jnp.log(jnp.eye(3)*.9+.1),
             'emission_logits':emission_init[how_emission_init],
             #'dur_lognormal':mu_lognormal(init_dur, init_std) #init duration
             }
pop_init = [k for k,v in init_values.items() if v=='None' or v is None]
[init_values.pop(k,None) for k in pop_init]
### Arguments for NUTS, HMCECS, MCMC and model
#init_strategy_rest='init_to_uniform'
#strategy_kwargs = {'radius':.5}
kernel_kwargs={'max_tree_depth': 10 if 'nuts' in which_kernel else None,
            'target_accept_prob': acp,
            'dense_mass':dm,
            'adapt_mass_matrix':True,
            'thisIsBarkerMH':True if which_kernel=='barkermh' else False,
            #'init_strategy':init_to_custom(values=init_values)
            'init_strategy':init_to_custom(values=init_values, init_strategy_rest=init_strategy_rest, **strategy_kwargs)
            }
pop_nuts = [k for k,v in kernel_kwargs.items() if v=='None' or v is None]
[kernel_kwargs.pop(k,None) for k in pop_nuts]                

hmcecs_kwargs={'num_blocks':1} if which_kernel=='hmcecs+nuts' else None
mcmc_kwargs={'num_warmup':num_warmup, 
             'num_samples':num_samples, 
             'progress_bar':True, 
             'thinning':1, 
             'num_chains':ntasks, 
             'chain_method':'parallel',}

model_kwargs={'hidden_dim':n_latent,
              'subsample_size':50 if which_kernel=='hmcecs+nuts' else None, 
              'duration':False#(mu_lognormal(init_dur, init_std),std_lognormal(init_dur, init_std))#False ### inject duration
              }
pop_model = [k for k,v in model_kwargs.items() if v=='None' or v is None]
[model_kwargs.pop(k,None) for k in pop_model]

logger.info(f"Arguments used for mcmc:")
logger.info(f"nuts kwargs: {kernel_kwargs}")
if hmcecs_kwargs is not None:
    logger.info(f"hmcecs kwargs: {hmcecs_kwargs}")
logger.info(f"mcmc kwargs: {mcmc_kwargs}")
logger.info(f"model kwargs: {model_kwargs}")

### Check structure
logger.info(f"Checking model structure")
with numpyro.handlers.seed(rng_seed=0):
    trace = numpyro.handlers.trace(hmm_model_fb).get_trace(data_obs, **model_kwargs)
logger.info(numpyro.util.format_shapes(trace))

### Prepare running
rng_key = random.PRNGKey(randomkey)
logger.info(f"Running mcmc for {n_behav} observables and {n_latent} with random key {rng_key}")

rng_key, sub_key = random.split(rng_key)
outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{jobid}_{comptime}_{which_kernel}.pkl')

### RUN
mcmc = run_mcmc(sub_key, data_obs,
                model_kwargs=model_kwargs,
                kernel_kwargs=kernel_kwargs, 
                hmcecs_kwargs=hmcecs_kwargs,
                mcmc_kwargs=mcmc_kwargs,
                num_chunks=1,
                outpath=outfn)
logger.info(mcmc.print_summary())

posterior_samples = mcmc.get_samples(group_by_chain=True)
for key in posterior_samples:
    low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-5
    affect_chain = jnp.where(jnp.any(low_std.reshape(ntasks,-1), axis=1))[0]
    if jnp.any(low_std):
        logger.info(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')

logger.info(f"MCMC object saved under {outfn}\n")

                    