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
from durhmm import hmm_model_fb, run_mcmc, init_to_custom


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

parser.add_argument("-s", "--states", default=3, type=int, help="number of hidden states as list")
parser.add_argument("-nw", "--num_warmup", default=20000, type=int, help="num_warmup")
parser.add_argument("-ns", "--num_samples", default=20000, type=int, help="num_samples")
parser.add_argument("-rk", "--randomkey", default=-1, type=int, help="random key")
parser.add_argument('-mf', "--model_file", default='None', type=str, help='set model file from which to inject parameter')
parser.add_argument('-ft', '--fix_transition', default='False', type=str, help='bool whether to inject transition from model_file')
parser.add_argument('-fe', '--fix_emission', default='False', type=str, help='bool whether to inject emission from model_file')
parser.add_argument('-id', '--include_duration', default='False', type=str, help='whether to include duration: False, (True, None), fix')
parser.add_argument('-ist', '--init_transition', default='eye', type=str, help='init strategy for transitions: eye, None')
parser.add_argument('-iet', '--init_emission', default='None', type=str, help='init strategy for emission: model, None')
parser.add_argument('-isd', '--init_duration', default='None', type=str, help='init strategy for duration: data, None')
parser.add_argument('-inst', '--init_strategy_rest', default='{"s": "init_uniform"}', type=str, help='init strategy for duration: data, None')
parser.add_argument('-k', '--kernel_type', default='barkermh', type=str, help='barkermh, nuts')
parser.add_argument('--stepsize', default=1.0, type=float, help='stepsize')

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
kernel_type = args['kernel_type']
stepsize = args['stepsize']

n_behav = 6 # will not change

n_latent = args['states']
num_warmup = args['num_warmup']
num_samples = args['num_samples']
randomkey = args['randomkey'] if args['randomkey']>=0 else eval(jobid)
model_file = args['model_file']
fix_transition = args['fix_transition']
fix_emission = args['fix_emission']
incl_duration = args['include_duration']
init_transition = args['init_transition']
init_emission = args['init_emission']
init_duration = args['init_duration']
init_rest_kwargs = json.loads(args['init_strategy_rest'])
init_strategy_rest = init_rest_kwargs.pop('s')

assert not(fix_transition and init_transition!='None'), 'fix_transition and init_transition cannot both be set.'
assert not(incl_duration=='fix' and init_duration!='None'), 'incl_duration cannot be set as "fix" if init_duration is set.'
assert not(incl_duration is False and init_duration!='None'), 'incl_duration must be True if init_duration is set.'
if any([fix_transition, fix_emission]):
    assert model_file!='None', "'model_file' must be set if any of 'fix_transition', 'fix_emission' is True."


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

logger.info(f"Global devices ({ntasks}): {jax.devices()}")
logger.info(f"Total processes: {jax.process_count()}")
logger.info(f"Process index: {jax.process_index()}")
logger.info(f"Local devices: {jax.local_devices()}")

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
init_dur = jnp.tile(jnp.array(dur_mean), n_latent).reshape(n_latent,-1) #repeat mean duration as prior for all latent states
init_std = jnp.tile(jnp.array(dur_std), n_latent).reshape(n_latent,-1)
logger.info(f"Loaded ethogram and mean duration.")

# clean data
data_list = [metric_multi.iloc[::30,c].dropna().replace(-1, np.nan).ffill().bfill().values for c in range(metric_multi.shape[1])]

# get durations of bouts and transfrom to without duration
if not incl_duration:
    uniq_idx = [jnp.where(jnp.diff(data_, append=-2)!=0)[0] for data_ in data_list] #find indexes were change happened
    data_list = [data_list[i][uniq_idx[i]] for i in range(len(uniq_idx))] #use indexes to get corresponding observation
    logger.info(f"Transformed data to data without durations.")#"""

# prepare data as jax array
lengths = np.array([len(o) for o in data_list])
sorted_idx = np.argsort(lengths)[::-1]
data_list = [data_list[s] for s in sorted_idx]
data_obs = jnp.full((len(data_list), max(lengths)), -1)
for i,d in enumerate(data_list):
    data_obs = data_obs.at[i,:len(d)].set(d)
# shuffle data
#data_obs = jax.random.permutation(random.PRNGKey(0), data_obs)
data_obs_len = jnp.array([jnp.sum(d>=0, axis=0) for d in data_obs])
data_obs = data_obs[(data_obs_len/60)>=5]
logger.info(f"Converted data to jax array.")# and shuffled.")

### Load model param ##############################################################################################################
if model_file!='None':
    try: # try to treat model_file as complete path
        with open(model_file, 'r') as file:
            params = json.load(file)
        logger.info(f"Loaded parameters from {model_file}")
    except Exception:
        try: # try to treat model_file as file in outpath
            with open(os.path.join(os.path.dirname(outpath), model_file), 'r') as file:
                params = json.load(file)
            logger.info(f"Loaded parameters from {os.path.join(os.path.dirname(outpath), model_file)}")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"No file under '{model_file}' or '{os.path.join(os.path.dirname(outpath), model_file)}'")
    params = {k: jnp.array(v) for k, v in params.items()} # transfer to jax

# functions to init or inject duration for lognormal
mu_lognormal = lambda m,s: jnp.log(m**2/jnp.sqrt(m**2 + s**2))
std_lognormal = lambda m,s: jnp.sqrt(jnp.log(1 + m**2/s**2))

### Arguments for NUTS, HMCECS, MCMC and model ############################################################################################
#initialisation
init_types_trans = {'eye': jnp.log(jnp.eye(n_latent)*(1-0.01*n_latent)+0.01)}
init_types_emiss = {'model': params['emission_logits'] if model_file!='None' else 'None',
                    'structured': jnp.log(jnp.array([[.3,.3,.1,.1,.1,.1],[.1,.1,.3,.3,.1,.1],[.1,.1,.1,.1,.3,.3]]))}
init_types_durloc = {'data': mu_lognormal(init_dur, init_std),
                     'data+rndm': mu_lognormal(init_dur, init_std) + random.uniform(random.PRNGKey(0), shape=init_dur.shape, minval=-5e-1, maxval=5e-1)}
init_types_durstd = {'data': std_lognormal(init_dur, init_std),
                     'data+rndm': std_lognormal(init_dur, init_std) + random.uniform(random.PRNGKey(0), shape=init_dur.shape, minval=-5e-1, maxval=5e-1)}

init_values = {'transition_logits': init_types_trans[init_transition] if init_transition in init_types_trans.keys() else None,
                'emission_logits': init_types_emiss[init_emission] if init_emission in init_types_emiss.keys() else None,
               'dur_lognormal': init_types_durloc[init_duration] if init_duration in init_types_durloc.keys() else None,
               #'dur_stdlognormal': init_types_durstd[init_duration] if init_duration in init_types_durstd.keys() else None,
               }            
pop_init = [k for k,v in init_values.items() if v=='None' or v is None]
[init_values.pop(k,None) for k in pop_init]

#NUTS
kernel_kwargs={'target_accept_prob': 0.9,
            'step_size':stepsize,
            'dense_mass':True,
            #'adapt_mass_matrix':True,
            'kernel_type':kernel_type,
            #'init_strategy':init_to_custom(values=init_values, init_strategy_rest= 'init_to_uniform', radius=0.5),
            'init_strategy':init_to_custom(values=init_values, init_strategy_rest=init_strategy_rest, **init_rest_kwargs)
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
model_kwargs={'hidden_dim':n_latent,
              'duration':(mu_lognormal(init_dur, init_std),std_lognormal(init_dur, init_std)) if incl_duration=='fix' else incl_duration,
              'transition_probs':params['transition'] if fix_transition else None,
              'emission_probs':params['emission'] if fix_emission else None,
              }
pop_model = [k for k,v in model_kwargs.items() if v=='None' or v is None]
[model_kwargs.pop(k,None) for k in pop_model]

#logging
logger.info(f"Arguments used for mcmc:")
logger.info(f"kernel kwargs: {kernel_kwargs}")
logger.info(f"mcmc kwargs: {mcmc_kwargs}")
logger.info(f"model kwargs: {model_kwargs}")

### Check structure
logger.info(f"Checking model structure")
with numpyro.handlers.seed(rng_seed=0):
    trace = numpyro.handlers.trace(hmm_model_fb).get_trace(data_obs, **model_kwargs)
logger.info(numpyro.util.format_shapes(trace))

### Prepare running
rng_key = random.PRNGKey(randomkey)
logger.info(f"Running mcmc for {n_behav} observables and {n_latent} latent states with random key {rng_key}")

rng_key, sub_key = random.split(rng_key)
outfn = os.path.join(outpath, f'{jobid}_hmm_{os.path.basename(outpath)}_n{n_latent}.pkl')

### RUN #######################################################################################################################################
mcmc = run_mcmc(sub_key, data_obs,
                model_kwargs=model_kwargs,
                kernel_kwargs=kernel_kwargs, 
                mcmc_kwargs=mcmc_kwargs,
                num_chunks=1,
                outpath=outfn)
logger.info(mcmc.print_summary())

### Check posterior samples if low variance indicating singlular values
posterior_samples = mcmc.get_samples(group_by_chain=True)
for key in posterior_samples:
    low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-10
    affect_chain = jnp.where(jnp.any(low_std.reshape(ntasks,-1), axis=1))[0]
    if jnp.any(low_std):
        logger.info(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')

logger.info(f"MCMC object saved under {outfn}\n")

                    