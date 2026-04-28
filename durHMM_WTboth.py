import os
import sys

if 'SLURM_GPUS_ON_NODE' in os.environ:
    ntasks = eval(os.environ['SLURM_GPUS_ON_NODE'])
elif 'SLURM_STEP_TASKS_PER_NODE' in os.environ:
    ntasks = eval(os.environ['SLURM_CPUS_PER_TASK'])
else:
    ntasks = 8
os.environ['XLA_FLAGS'] = f'--xla_force_host_platform_device_count={ntasks}'

import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import argparse
import logging

import numpyro
import numpyro.distributions as dist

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
parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-s", "--states", default=3, type=int, help="number of hidden states as list")
parser.add_argument("-l", "--logfile", default=f'durHMM_WTboth_{comptime}.log', type=str, help="path to logfile")
parser.add_argument("-i", "--inpath", default='', type=str, help="inpath to data") #local: 'Z:/Data/erenboeger_2024'; slurm: '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'
parser.add_argument("-o", "--outpath", default='', type=str, help="outpath") #local: "C:/Users/boeger/data/LB015_HMM" ; slurm: '/gpfs/soma_fs/scratch/src/boeger/LB015'
parser.add_argument("-p", "--pattern", default=[], type=str, nargs='+', help="str for experiments to include") #['Exp1_WT_larvae', 'Exp1_WT_OP50']

### Setup
args = vars(parser.parse_args())
n_latent = args['states']
logfile = args['logfile']
inpath = args['inpath']
outpath = args['outpath']
include = args['pattern']
n_behav = 6 # will not change

### Configure logging to point to stdout
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger(logfile)
logger.info(f'Script run at {date} {timestr}, comptime used as random key: {comptime}')

# Automatically detects Slurm environment variables
#jax.distributed.initialize()
# Check whether on cpu or gpu
if 'SLURM_JOB_PARTITION' in os.environ and 'CPU' in os.environ['SLURM_JOB_PARTITION']:
    jax.config.update("jax_platforms", 'cpu')

assert ntasks == jax.device_count()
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

"""# get durations of bouts and transfrom to without duration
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

### Sharding data
"""logger.info(f"Sharding data")
sharding = PositionalSharding(mesh_utils.create_device_mesh((ntasks,)))
data_obs = jnp.pad(data_obs, pad_width=(0,data_obs.shape[0]%2), mode='constant', constant_values=-1)
data_obs = jax.device_put(data_obs, sharding.reshape(ntasks, 1))"""
"""# put complete dataset on all devices
# redundant if on cpu and not used for sharding subsets of data
local_devices = jax.local_devices() # local GPUs
mesh = Mesh(local_devices, axis_names=('data',)) 
sharding = NamedSharding(mesh, P()) 
data_obs = jax.device_put(data_obs, sharding)"""

### Arguments for NUTS, HMCECS, MCMC and model
mu_lognormal = lambda m,s: jnp.log(m**2/jnp.sqrt(m**2 + s**2))
std_lognormal = lambda m,s: jnp.sqrt(jnp.log(1 + m**2/s**2))
nuts_kwargs={#'max_tree_depth': 10,  
            'target_accept_prob': .8,
            'thisIsBarkerMH':True,
            #'thisIsHMC':True,
            #'step_size':.5,
            'dense_mass':True,
            'init_strategy':init_to_custom(
                values={
                    'transition_logits':jnp.log(jnp.eye(3)*.9+.1),
                    'emission_logits':jnp.log(jnp.array([[.4,.4,.05,.05,.05,.05],[.05,.05,.4,.4,.05,.05],[.05,.05,.05,.05,.4,.4]])),
                    #'dur_lognormal':mu_lognormal(init_dur, init_std)
                    })}
hmcecs_kwargs=None#{'num_blocks':1}
mcmc_kwargs={'num_warmup':20000, 'num_samples':10000, 'progress_bar':True, 'thinning':1, 'num_chains':ntasks, 'chain_method':'parallel',}
model_kwargs={'hidden_dim':n_latent,
                #'subsample_size':50, 
                'duration':(mu_lognormal(init_dur, init_std),std_lognormal(init_dur, init_std))#False
                }
do_svi = False
svi_kwargs = {'num_steps':10000, 'init_params':{
                    'transition_logits':jnp.log(jnp.eye(3)*.9+.1),
                    'emission_logits':jnp.log(jnp.array([[.75,.05,.05,.05,.05,.05],[.05,.05,.75,.05,.05,.05],[.05,.05,.05,.05,.75,.05]])),
                    #'dur_lognormal':mu_lognormal(init_dur, init_std)
                    }}
if not do_svi:
    logger.info(f"Arguments used for mcmc:")
    logger.info(f"nuts kwargs: {nuts_kwargs}")
    if hmcecs_kwargs is not None:
        logger.info(f"hmcecs kwargs: {hmcecs_kwargs}")
    logger.info(f"mcmc kwargs: {mcmc_kwargs}")
else:
    logger.info(f"Arguments used for SVI:")
    logger.info(f"svi kwargs: {svi_kwargs}")
logger.info(f"model kwargs: {model_kwargs}")

### Check structure
logger.info(f"Checking model structure")
with numpyro.handlers.seed(rng_seed=0):
    trace = numpyro.handlers.trace(hmm_model_fb).get_trace(data_obs, **model_kwargs)
logger.info(numpyro.util.format_shapes(trace))

### Prepare running
rng_key = random.PRNGKey(comptime)
if not do_svi:
    logger.info(f"Running mcmc for {n_behav} observables and {n_latent} with random key {rng_key}")

    rng_key, sub_key = random.split(rng_key)
    if hmcecs_kwargs is None:
        outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{comptime}_NUTS.pkl')
    else:
        outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{comptime}_HMCECS.pkl')
else:
    logger.info(f"Running SVI for {n_behav} observables and {n_latent} with random key {rng_key}")
    rng_key, sub_key = random.split(rng_key)
    outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{comptime}_SVI.pkl')

### RUN
if not do_svi:
    mcmc = run_mcmc(sub_key, data_obs,
                    model_kwargs=model_kwargs,
                    nuts_kwargs=nuts_kwargs, 
                    hmcecs_kwargs=hmcecs_kwargs,
                    mcmc_kwargs=mcmc_kwargs,
                    num_chunks=1,
                    outpath=outfn)
    logger.info(mcmc.print_summary())
    logger.info(f"MCMC object saved under {outfn}\n")
else:
    from numpyro.infer.autoguide import AutoNormal
    guide = AutoNormal(hmm_model_fb)

    logger.info(f"Checking guide structure")
    with numpyro.handlers.seed(rng_seed=0):
        trace = numpyro.handlers.trace(guide).get_trace(data_obs, **model_kwargs)
    logger.info(numpyro.util.format_shapes(trace))

    params = run_svi(hmm_model_fb, guide,
                    sub_key, data_obs, 
                    svi_kwargs=svi_kwargs,
                    model_kwargs=model_kwargs,
                    outpath=outfn)
    logger.info(params)
    logger.info(f"svi params object saved under {outfn}\n")
                    