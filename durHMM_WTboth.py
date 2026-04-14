import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import argparse
import logging
import sys

import numpyro
import numpyro.distributions as dist

import jax
import jax.numpy as jnp
from jax import random
from jax.experimental import mesh_utils
from jax.sharding import PositionalSharding
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from matplotlib.colors import LinearSegmentedColormap

from functions.batch_stats import append_df_to_multi, BatchCondition
from durhmm import hmm_model, viterbi, trace_posterior_distplot, ModelUtils, run_mcmc

from numpyro.infer.initialization import init_to_sample, init_to_value, init_to_median
from functools import partial

date = time.strftime("%d/%m/%y d/m/y")
timestr = time.strftime("%H:%M:%S: h:m:s")
comptime = int(time.time())

### Arguments
parser = argparse.ArgumentParser(description="Argument Parser", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("-s", "--states", default=3, type=int, help="number of hidden states as list")
parser.add_argument("-l", "--logfile", default=f'durHMM_WTboth_{comptime}.log', type=str, help="path to logfile")

args = vars(parser.parse_args())
n_latent = args['states']
logfile = args['logfile']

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
# Verify GPU availability
n_gpus = jax.device_count()
logger.info(f"Global devices ({n_gpus}): {jax.devices()}")
logger.info(f"Total processes: {jax.process_count()}")
logger.info(f"Process index: {jax.process_index()}")
logger.info(f"Local devices: {jax.local_devices()}")

### Load Data
# load WT dataset
exp_loc_batch = {}
include = ['Exp1_WT_larvae', 'Exp1_WT_OP50']
on = 'slurm' # or 'local'
if on=='local':
    inpath = 'Z:/Data/erenboeger_2024'
elif on=='slurm':
    inpath = '/gpfs/soma_fs/nif/nif9201.bak/Leo/analysis/ErenBoeger2024_20250508'
logger.info(f"Loading Dataset {include}, from {inpath}")

# create a multiindex DataFrame from Batch Files, If Batch files do not exist yet, creates them
metric_multi = None
dur_multi =  None
for data_str in include:
    batch = BatchCondition(inpath, data_str)
    batch.load_json()
    exp_loc_batch[data_str] = batch.jsonpath
    metric_multi = append_df_to_multi(batch.load_data_from_keys('ethogram'), data_str, metric_multi)
    dur_multi = append_df_to_multi(batch.load_data_from_keys('mean duration'), data_str, dur_multi)
dur_multi = dur_multi.mean(axis=1)/30 #now in sec
init_dur = jnp.array(dur_multi)
logger.info(f"Loaded ethogram and mean duration.")

# prepare data as jax array
data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]
lengths = np.array([len(o) for o in data_list])
data_obs = jnp.full((len(data_list), max(lengths)), -1)
for i,d in enumerate(data_list):
    data_obs = data_obs.at[i,:len(d)].set(d)
# shuffle data
data_obs = jax.random.permutation(random.PRNGKey(0), data_obs)
logger.info(f"Converted data to jax array and shuffled.")

### Sharding data
"""logger.info(f"Sharding data")
sharding = PositionalSharding(mesh_utils.create_device_mesh((n_gpus,)))
data_obs = jnp.pad(data_obs, pad_width=(0,data_obs.shape[0]%2), mode='constant', constant_values=-1)
data_obs = jax.device_put(data_obs, sharding.reshape(n_gpus, 1))"""
# Identify all local GPUs
local_devices = jax.local_devices() # Returns list of 4 GPUs
mesh = Mesh(local_devices, axis_names=('data',))
sharding = NamedSharding(mesh, P()) 
data_obs = jax.device_put(data_obs, sharding)

### Make model
logger.info(f"Checking model structure")
with numpyro.handlers.seed(rng_seed=0):
    trace = numpyro.handlers.trace(hmm_model).get_trace(data_obs)
logger.info(numpyro.util.format_shapes(trace))

outpath = '/gpfs/soma_fs/scratch/src/boeger/LB015'
n_behav = 6

def init_to_custom(site=None, values={}, init_strategy_rest=init_to_median, **strategy_kwargs):
    if site is None:
        return partial(init_to_custom, values=values)
    if site["type"] == "sample" and not site["is_observed"]:
        if site["name"] in values:
            return values[site["name"]]
        else:
            return init_strategy_rest(site, **strategy_kwargs)

nuts_kwargs={'max_tree_depth': 15, 'init_strategy':init_to_custom(values={'dur_poisson':init_dur})}#, 'dense_mass':True}
hmcecs_kwargs=None#{'num_blocks':40}
mcmc_kwargs={'num_warmup':500, 'num_samples':500, 'progress_bar':False, 'thinning':1, 'num_chains':n_gpus, 'chain_method':'parallel'}

logger.info(f"Arguments used for mcmc:")
logger.info(f"nuts kwargs: {nuts_kwargs}")
if hmcecs_kwargs is not None:
    logger.info(f"hmcecs kwargs: {hmcecs_kwargs}")
logger.info(f"mcmc kwargs: {mcmc_kwargs}")

rng_key = random.PRNGKey(comptime)
#for n_latent in n_latent_list:
logger.info(f"Running mcmc for {n_behav} observables and {n_latent} with random key {rng_key}")
#for i in range(1):
rng_key, sub_key = random.split(rng_key)
if hmcecs_kwargs is None:
    outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{comptime}_NUTS.pkl')
else:
    outfn = os.path.join(outpath, f'WT_test_nlatent{n_latent}_{comptime}_HMCECS.pkl')
mcmc = run_mcmc(sub_key, data_obs, 
                model_kwargs={'hidden_dim':n_latent}, 
                nuts_kwargs=nuts_kwargs, 
                hmcecs_kwargs=hmcecs_kwargs,
                mcmc_kwargs=mcmc_kwargs,
                num_chunks=1,
                outpath=outfn)
logger.info(mcmc.print_summary())
logger.info(f"MCMC object saved under {outfn}\n")