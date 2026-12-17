import jax
import jax.numpy as jnp
import numpyro
from numpyro import handlers
from numpyro.contrib.control_flow import scan

from numpyro.infer import MCMC, NUTS, BarkerMH
from jax import random
import pickle

def equilibrium_distribution(p_transition):
    n_states = p_transition.shape[0]
    A = jnp.append(
        arr=p_transition.T - jnp.eye(n_states),
        values=jnp.ones(n_states).reshape(1, -1),
        axis=0
    )
    # Moore-Penrose pseudoinverse = (A^TA)^{-1}A^T
    pinv = jnp.linalg.pinv(A)
    # Return last row
    return pinv.T[-1]

def hmm_fw(transition, emission, obs, seq_plate=None):
    len_sequences = jnp.sum(obs>=0, axis=1)
    equ_latent = equilibrium_distribution(transition)
    mask = jnp.where(obs >= 0, True, False)

    if seq_plate is None:
        seq_plate = numpyro.plate("sequence", obs.shape[0], dim=-1)

    with seq_plate as seq:
        b_0 = emission[:,obs[seq,0]].T #must be transversed so seq is front: seq, lat
        alpha_0 = jnp.log(equ_latent[None][seq]) + jnp.log(b_0) #seq, lat
        """print(equ_latent[None][seq].shape,' + ',b_0.shape,' -> ',logp_0.shape)"""
    
    def forward_fn(carry, o_t):
        t, alpha_prev =  carry
        with seq_plate as seq:
            alpha_t = jax.scipy.special.logsumexp(alpha_prev[...,None] + 
                                                    jnp.log(transition[None][seq]), axis=-2) + jnp.log(emission[None][seq][seq,:,o_t])
            
            alpha_t = jnp.where((o_t>=0)[...,None], alpha_t, alpha_prev)
            return (t+1, alpha_t), alpha_t
            
    def backward_fn(carry, o_next):
        t, beta_next =  carry
        with seq_plate as seq:
            beta_t = jax.scipy.special.logsumexp(beta_next[...,None] + 
                                                    jnp.log(transition[None][seq]) + 
                                                    jnp.log(emission[None][seq][seq,:,o_next])[...,None], axis=-1)
            beta_t = jnp.where((o_next>=0)[...,None], beta_t, beta_next)
            return (t-1, beta_t), beta_t
            
    
            
    (t,alpha_t), alpha_stack = scan(forward_fn, (1,alpha_0), jnp.swapaxes(obs, 0,1)[1:], history=1)
    alpha_stack = jnp.vstack([alpha_0[None], alpha_stack])
    (t,beta_t), beta_stack = scan(backward_fn, (jnp.max(len_sequences), jnp.zeros_like(alpha_t)), jnp.swapaxes(obs, 0,1)[::-1][:-1], history=1)
    beta_stack = jnp.vstack([jnp.zeros_like(alpha_t)[None], beta_stack])

    logp_last = jax.scipy.special.logsumexp(jnp.where(jnp.swapaxes(mask,0,1)[...,None], alpha_stack+beta_stack[::-1], jnp.full_like(alpha_stack,-jnp.inf)), axis=0)
    logp_last = jax.scipy.special.logsumexp(logp_last, axis=-1)[...,None]
    return logp_last

def hazard(seq, o_prev, dur_prev, dur_param, emission):
    conc, scale = dur_param['concentration'], dur_param['scale']
    hazard_func = lambda x: (scale**(-conc))*conc*x**(conc-1)
    hazard = jnp.clip(jnp.nan_to_num(hazard_func(dur_prev[seq][...,None]), nan=0.0), 1e-5, 1-1e-5)
            
    o_prev_bool = jnp.arange(emission.shape[1]) == o_prev[seq][...,None] #seq, beh
    non_o_sum = jnp.sum(jnp.where(~o_prev_bool[:,None], emission, jnp.zeros_like(emission)), axis=-1) # insert dimension in o_prev_bool
    non_o_sum = jnp.clip(non_o_sum, 1e-10, 1)
    normalization = hazard / non_o_sum[...,None]
    remainder = emission*normalization
    
    modified_emission = jnp.where(o_prev_bool[:,None],                                               
                                    1-hazard, #set survival emission
                                    remainder,      #set remainder emission
                                    )
    return modified_emission

def hmm_viterbi(transition, emission, obs, dur_param=None, duration=False, seq_plate=None, return_ll_best=False):
    assert not duration or dur_param is not None, f'duration is {duration} but dur_param is {type(dur_param)}'

    len_sequences = jnp.sum(obs>=0, axis=1)
    obs =  jnp.swapaxes(obs, 0,1) # assumes that obs as input has shape n_individuals, time. After swapaxes has shape time, n_individuals
    mask = jnp.where(obs >= 0, True, False)

    if seq_plate is None:
        seq_plate = numpyro.plate("sequence", obs.shape[1], dim=-1)

    equ_latent = equilibrium_distribution(transition)
    with seq_plate as seq:
        b_0 = emission[:,obs[0,seq]].T #must be transversed so seq is front: seq, lat
        delta_0 = jnp.log(equ_latent[None][seq]) + jnp.log(b_0) #seq, lat
        dur_0 = jnp.ones_like(delta_0)

    def forward_fn(carry, o_t):
        t, delta_prev, o_prev, dur_prev =  carry
        with seq_plate as seq:
            em_t = emission[None][seq]
            if duration:
                em_t = hazard(seq, o_prev, dur_prev, dur_param, emission)
            
            delta_t = jnp.max(delta_prev[...,None] + jnp.log(transition[None][seq]), axis=-2) + jnp.log(em_t[seq,:,o_t])
            delta_t = jnp.where((o_t>=0)[...,None], delta_t, delta_prev)
            
            psi_t = jnp.argmax(delta_t[...,None] + jnp.log(transition[None][seq]), axis=-2) #different sources suggest different calculations, e.g. based on delta_t instead or including emission[o_t]
            
            dur_t = dur_prev
            if duration:
                same_o = o_t[seq] == o_prev[seq]
                same_psi = psi_t == jnp.arange(transition.shape[0])[None][seq]
                add_dstep = jnp.bitwise_and(same_o[...,None], same_psi)
                dur_t = jnp.where(add_dstep, dur_prev+1, 1)
            return (t+1, delta_t, o_t, dur_t), (delta_t, psi_t)
            
    def backward_fn(carry, iter_in):
        t, best_next =  carry
        psi_next, o_next = iter_in
        with seq_plate as seq:
            best_t = psi_next[seq, best_next]
            best_t = jnp.where((o_next>=0), best_t, best_next)
            return (t-1, best_t), best_t
            
    
    (t,delta_t, o_t, dur_t), (delta_stack,psi_stack) = scan(forward_fn, (1, delta_0, obs[0], dur_0), obs[1:], history=1) 
    delta_stack = jnp.vstack([delta_0[None],delta_stack])
    psi_stack = jnp.vstack([jnp.argmax(delta_0[...,None] + jnp.log(transition[None][seq]), axis=-2)[None], psi_stack], dtype=jnp.int64)

    (t,best_t), best_stack_rev = scan(backward_fn, (jnp.max(len_sequences), jnp.argmax(delta_t, axis=-1)), (psi_stack[::-1], obs[::-1]), history=1)
    best_stack = best_stack_rev[::-1]
    
    if return_ll_best:
        with seq_plate as seq:
            delta_best = jnp.diff(jnp.take_along_axis(delta_stack, best_stack[...,None], axis=2), prepend=jnp.zeros((1,len(seq),1)), axis=0)
        delta_best = jnp.where(mask[...,None], delta_best, jnp.full_like(delta_best,0.)) #adding 0 because we sum up in log-space, we dont want to change the log-likelihood if False
        return jnp.sum(delta_best, axis=0)
    
    best_stack = jnp.where(mask, best_stack, jnp.full_like(best_stack,-1))
    return jnp.swapaxes(best_stack, 0,1), jnp.swapaxes(delta_stack, 0,1), jnp.swapaxes(psi_stack, 0,1)

"""def metropolis_hastings_acceptance(curr_likilihood, proposal_likelihood, rng_key):
    acceptance_ratio = proposal_likelihood / curr_likilihood
    threshold = jax.random.uniform(rng_key, minval=0, maxval=1)
    if acceptance_ratio > threshold:
        return True
    return False

def tempering_wrapper(n_temps=10, ):"""

def hmm_model_fw(data, n_states, n_obs=6, 
                 transition=None,
                 emission=None,
                 duration=False, dur_dist=None, dur_dim='lxo',
                 eye_constraint=True, scale=1.):

    seq_plate = numpyro.plate("sequence", data.shape[0], dim=-2)
    
    if transition is None:
        transition_logits = numpyro.sample("transition_logits", numpyro.distributions.Normal(jnp.eye(n_states)*4-3, .5).to_event(1))
        transition = numpyro.deterministic("transition", jax.nn.softmax(transition_logits)) #lat, lat
        if eye_constraint:
            numpyro.factor("trans_constraint", jnp.where((transition).diagonal() > 1/n_states*(n_states-1), 
                                                        0.0, -jnp.inf))
            
    if emission is None:
        emission_logits = numpyro.sample("emission_logits", numpyro.distributions.Normal(-jnp.ones((n_states, n_obs)), .5).to_event(1))
        emission = numpyro.deterministic("emission", jax.nn.softmax(emission_logits)) #lat, obs

    if not duration or duration=='exclude':
        # exclude duration
        logp = hmm_fw(transition, emission, data, seq_plate=seq_plate)
    else:
        #include duration
        if not isinstance(duration,dict):
            # infer duration if not passed as dict
            if dur_dim == 'lxo':
                duration_plate = numpyro.plate_stack("duration", (n_states, n_obs), rightmost_dim=-1)
            elif dur_dim == 'o':
                duration_plate = numpyro.plate("duration", n_obs, dim=-1)
            with duration_plate:
                if dur_dist=="weibull":
                    conc_weibull = numpyro.sample('concentration_weibull', numpyro.distributions.TruncatedNormal(low=0, loc=1, scale=.2))
                    scale_weibull = numpyro.sample('scale_weibull', numpyro.distributions.TruncatedNormal(low=0, loc=6, scale=5))
                    dur_param = {'concentration':conc_weibull, 'scale':scale_weibull}
                else:
                    raise ValueError("Only 'weibull; is implemented currently")
        else:
            # use dict for duration
            dur_param = duration
        logp = hmm_viterbi(transition, emission, data, dur_param, duration=True, return_ll_best=True, seq_plate=seq_plate)

    numpyro.deterministic('logp', logp)
    with numpyro.handlers.scale(scale=scale):
        numpyro.factor('logp_factor', logp)

class WarmupTracker:
    def __init__(self):
        self.current_iteration = 0

class MonitoredBarkerMH(BarkerMH):
    def sample_step(self, state, model_args, model_kwargs):
        # Update the index tracker before the step compiles/runs
        tracker.current_iteration = state.i
        return super().sample_step(state, model_args, model_kwargs)

#from numpyro.contrib.tfp.mcmc import TFPKernel, ReplicaExchangeMC, HamiltonianMonteCarlo
#import tensorflow_probability.substrates.jax as tfp
#import dill

def run_mcmc(rng_key, data_obs, model_kwargs={}, kernel_kwargs={}, mcmc_kwargs={}, outpath='mcmc.pkl', model=hmm_model_fw, exchange_during_sample=True):

    def make_kernel_fn_mala(target_log_prob_fn, seed=None):
        return tfp.mcmc.MetropolisAdjustedLangevinAlgorithm(target_log_prob_fn=target_log_prob_fn,
                                                step_size=jnp.ones([len(inverse_temperatures), 1]) * step_size
                                                )
    def make_plain_mala(target_log_prob_fn, init_strategy, step_size):
        return tfp.mcmc.MetropolisAdjustedLangevinAlgorithm(target_log_prob_fn=target_log_prob_fn,
                                                step_size=jnp.ones([len(inverse_temperatures), 1]) * step_size
                                                )
    # kernel
    kernel_type = kernel_kwargs.pop('kernel_type',None)
    if kernel_type == 'barkermh':
        print('Kernel used is barkermh')
        kernel = BarkerMH(model, **kernel_kwargs)
    elif kernel_type == 'nuts':
        print('Kernel used is nuts')
        kernel = NUTS(model, **kernel_kwargs)
    elif kernel_type == 'replicaexchangemc_mala' or kernel_type == 'mala':
        print('Kernel used is replicaexchangemc_mala')
        inverse_temperatures = kernel_kwargs['inverse_temperatures']
        init_strategy = kernel_kwargs.pop('init_strategy',None)
        prob_swap = kernel_kwargs['prob_swap']
        global step_size
        step_size = kernel_kwargs['step_size']
        kernel = TFPKernel[tfp.mcmc.ReplicaExchangeMC](model=model,
                                                        inverse_temperatures=inverse_temperatures,
                                                        init_strategy=init_strategy,
                                                        make_kernel_fn=make_kernel_fn_mala,
                                                        swap_proposal_fn=tfp.mcmc.default_swap_proposal_fn(prob_swap=prob_swap),                                                        
                                                        )


    # mcmc
    mcmc = MCMC(kernel, **mcmc_kwargs)

    
    # warmup
    warmup_key, rng_key = random.split(rng_key)
    warmup_key = random.split(warmup_key, num=mcmc_kwargs['num_chains'])
    mcmc.warmup(warmup_key, data_obs, **model_kwargs, collect_warmup=True, )#extra_fields=['accept_prob'])
    with open(outpath.replace('.pkl','_warmup.pkl'), 'wb') as f:
        dill.dump(mcmc, f)#, protocol=pickle.HIGHEST_PROTOCOL)

    if kernel_type == 'replicaexchangemc_mala' and not exchange_during_sample:
        print('prob_swap for replicaexchangemc is set to 0.0 during sampling.')
        last_state = mcmc.last_state
        kernel = TFPKernel[tfp.mcmc.ReplicaExchangeMC](model=model,
                                                        inverse_temperatures=inverse_temperatures,
                                                        init_strategy=init_strategy,
                                                        make_kernel_fn=make_kernel_fn_mala,
                                                        swap_proposal_fn=tfp.mcmc.default_swap_proposal_fn(prob_swap=0),                                                        
                                                        )
        mcmc = MCMC(kernel, **mcmc_kwargs)
        mcmc.post_warmup_state = last_state
        mcmc._warmup_state = last_state

    # sampling
    mcmc.run(rng_key, data_obs, **model_kwargs,)# extra_fields=['accept_prob'])
    with open(outpath, 'wb') as f:
        dill.dump(mcmc, f)#, protocol=pickle.HIGHEST_PROTOCOL)
    return mcmc