import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import json

import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.ops.indexing import Vindex
from numpyro.contrib.control_flow import scan
from numpyro.infer.initialization import init_to_value, init_to_feasible,  init_to_mean, init_to_median, init_to_sample, init_to_uniform
from functools import partial

import jax
from jax import random, vmap
import jax.numpy as jnp
from jax.scipy.special import logsumexp

# model 7: working numpyro hmm model with survival emissions depending on durations
def hmm_model(data=None, data_dim=6, hidden_dim=3, emission_known=None, duration=None, subsample_size=None, sample_shape=(1,100)): #transition_probs=None, emission_probs=None, dur_lognormal=None
    num_sequences = data.shape[0] if data is not None else sample_shape[0]
    len_sequences = jnp.sum(data>=0, axis=1) if data is not None else sample_shape[1]

    @jax.jit
    def survival(seq, x, y_prev, d_y_prev):
        duration_dist = dist.LogNormal(loc=mean_lognormal,scale=std_lognormal)
        
        emiss_survival = jnp.clip(1 - duration_dist.cdf(d_y_prev[seq][...,None]), 1e-10, 1) #extend d_y_prev[seq] with one dimension

        y_prev_bool = jnp.arange(data_dim) == y_prev[seq][...,None] #extend y_prev[seq] with one dimension
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool[:,None], emission_probs, jnp.zeros_like(emission_probs)), axis=-1) # insert dimension in y_prev_bool
        y_prev_survival = jnp.where(y_prev_bool, emiss_survival, jnp.zeros_like(emiss_survival)).max(axis=-1)[...,None]
        normalization = (1 - y_prev_survival) / non_y_sum
        remainder = emission_probs*normalization[...,None]
        modified_emission = jnp.where(y_prev_bool[:,None],                                               
                                        emiss_survival[:,None], #set survival emission
                                        remainder,              #set remainder emission
                                        )
        return modified_emission
                                    
    def transition_fn(carry, obs):
        x_prev, t, y_prev, d_y_prev = carry
        
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                x_probs = Vindex(transition_probs)[x_prev, :]
                x = numpyro.sample("x", dist.Categorical(x_probs),
                                    infer={'enumerate':'parallel'},
                                    )
                
                if duration != False:
                    mod_emission = survival(seq, x, y_prev, d_y_prev)
                else:
                    mod_emission = emission_probs[None][seq]
                
                with obs_plate as o:
                    y_probs = Vindex(mod_emission)[seq, x, :]
                    #y_probs = Vindex(emission_probs)[x, :]
                    y = numpyro.sample("y", dist.Categorical(y_probs), 
                                        #infer={'enumerate': 'parallel'},
                                        obs=obs[seq])

                d_y_prev = jnp.where((jnp.any(x == x_prev).squeeze() & (y == y_prev)), d_y_prev+1, 1)
                
        return (x, t + 1, jnp.reshape(y, y_prev.shape), jnp.reshape(d_y_prev, y_prev.shape)), None

    latent_plate = numpyro.plate("latent", hidden_dim, dim=-1)
    duration_plate = numpyro.plate("duration", data_dim, dim=-1)
    obs_plate = numpyro.plate("observation", 1, dim=-1)
    seq_plate = numpyro.plate("sequence", num_sequences, subsample_size=subsample_size, dim=-2)

    ### define variables
    with latent_plate:
        transition_logits = numpyro.sample("transition_logits", dist.Normal(jnp.zeros(hidden_dim), 1).to_event(1))
    transition_probs = numpyro.deterministic("transition", jax.nn.softmax(transition_logits, axis=-1)) #2,1,2

    if emission_known is None:
        with latent_plate:
            emission_logits = numpyro.sample("emission_logits", dist.Normal(jnp.zeros(data_dim), 1).to_event(1))
        emission_probs =  numpyro.deterministic("emission", jax.nn.softmax(emission_logits, axis=-1)) #2,1,4 
    else:
        emission_probs = numpyro.deterministic("emission", emission_known)
    #emission_probs = cond(emission_known is None, sample_emission, set_emission, None)

    if duration != False:
        if duration is None:
            with duration_plate:
                mean_lognormal = numpyro.sample('dur_lognormal', dist.Normal(7, 5))
                std_lognormal = 1.0
        else:
            mean_lognormal, std_lognormal = duration
    ###

    with seq_plate as seq:
        x_0 = numpyro.sample("x_0", dist.Categorical(jnp.mean(transition_probs, axis=-1)), 
                             infer={'enumerate': 'parallel'}
                             )
        with obs_plate as o: 
            y_0 = numpyro.sample(f"y_0", dist.Categorical(emission_probs[x_0]),
                                    #infer={'enumerate':'parallel'}, 
                                    obs=data[seq,0]) #seq, 1, 1
        
    y_dur = jnp.ones_like(y_0)

    scan(transition_fn, (x_0, 0, 
                         y_0, y_dur
                         ), 
                         jnp.swapaxes(data, 0,1)[1:], history=1)
    
# model 8 working hmm model with forward-backward algorithm, survival emissions depending on durations different across states
def hmm_model_fb(data=None, data_dim=6, hidden_dim=3, transition_probs=None, emission_probs=None, duration=None, dur_dist='lognormal', dur_scale=False, subsample_size=None): #dur_lognormal=None
    num_sequences = data.shape[0]
    len_sequences = jnp.sum(data>=0, axis=1)
    dur_dist_dict = {   'lognormal':dist.LogNormal,
                        'exponential': dist.Exponential,
                        'weibull': dist.Weibull,
                        'levy':dist.Levy,
                        }
    @jax.jit
    def survival(seq, y_prev, d_y_prev):
        duration_dist = dur_dist_dict[dur_dist](**dur_param)
        #duration_dist = dist.Exponential(rate=mean_lognormal)
        emiss_survival = jnp.clip(1 - duration_dist.cdf(d_y_prev[seq][...,None]), 1e-10, 1) #extend d_y_prev[seq] with one dimension
        
        y_prev_bool = jnp.arange(data_dim) == y_prev[seq][...,None] #seq, beh
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool[:,None], emission_probs, jnp.zeros_like(emission_probs)), axis=-1) # insert dimension in y_prev_bool
        y_prev_survival = jnp.where(y_prev_bool[:,None], emiss_survival, jnp.zeros_like(emiss_survival)).max(axis=-1)
        normalization = (1 - y_prev_survival) / non_y_sum
        remainder = emission_probs*normalization[...,None]
        
        modified_emission = jnp.where(y_prev_bool[:,None],                                               
                                        emiss_survival, #set survival emission
                                        remainder,      #set remainder emission
                                        )
        return modified_emission

    ### plates
    seq_plate = numpyro.plate("sequence", num_sequences, subsample_size=subsample_size, dim=-2) #seq
    latent_plate = numpyro.plate("latent", hidden_dim, dim=-1) #lat
    duration_plate = numpyro.plate_stack("duration", (hidden_dim, data_dim), rightmost_dim=-1)
        
    ### define variables
    if transition_probs is None:
        with latent_plate:
            transition_logits = numpyro.sample("transition_logits", dist.Normal(jnp.zeros(hidden_dim), 1).to_event(1))
        transition_probs = numpyro.deterministic("transition", jax.nn.softmax(transition_logits, axis=-1)) #lat, lat
        numpyro.factor("trans_constraint", jnp.where((transition_probs).diagonal() > .95,
                                                     0.0, -jnp.inf))
    if emission_probs is None:
        with latent_plate:
            emission_logits = numpyro.sample("emission_logits", dist.Normal(jnp.zeros(data_dim), .7).to_event(1))
        emission_probs =  numpyro.deterministic("emission", jax.nn.softmax(emission_logits, axis=-1)) #lat, obs
    
    if duration != 'exclude':
        if not isinstance(duration,dict):
            with duration_plate:
                #mean_lognormal = numpyro.sample('dur_lognormal', dist.Normal(10, 1)) #obs ##lat, obs
                if dur_dist=='lognormal':
                    mean_lognormal = numpyro.sample('loc_lognormal', dist.Normal(1.5, 1))
                    std_lognormal = numpyro.sample('scale_stdlognormal', dist.Normal(1.0, 1)) if dur_scale else 1.0
                    dur_param = {'loc': mean_lognormal, 'scale':std_lognormal}
                elif dur_dist=='exponential':
                    rate_exponential = numpyro.sample('rate_exponential', dist.Normal(1/7, 1))
                    dur_param = {'rate': rate_exponential}
                elif dur_dist=='weibull':
                    conc_weibull = numpyro.sample('conc_weibull', dist.Normal(7, 1))
                    scale_weibull = numpyro.sample('scale_weibull', dist.Normal(2, 1))
                    dur_param = {'concentration':conc_weibull/scale_weibull, 'scale':scale_weibull}
                elif dur_dist=='levy':
                    loc_levy = numpyro.sample('loc_levy', dist.Normal(7, 1))
                    scale_levy = numpyro.sample('scale_levy', dist.Normal(2, 1))
                    dur_param = {'loc': loc_levy, 'scale':scale_levy}
        else:
            dur_param = duration

    # timepoint 0: 
    # delta_0 - probability of latent given observations and initial probability
    # psi_0 - most likely latent given delta_1
    with seq_plate as seq:
        b_0 = emission_probs[:,data[seq,0]].T #seq, lat
        logp_0 = jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None] #seq, lat, lat
    delta_0 = jnp.max(logp_0, axis=1) #seq, lat
    psi_0 = jnp.argmax(logp_0, axis=1) #seq, lat
    y_dur_0 = jnp.ones_like(delta_0) #seq, lat # to respect different possible length depending on transitions, as many durations as states

    def forward_fn(carry, obs):
        t, y_prev, delta_prev, psi_prev, y_dur_prev = carry
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                if duration != 'exclude':
                    mod_emission = survival(seq, y_prev, y_dur_prev) #modify emissions based on d_obs for each state
                else:
                    mod_emission = emission_probs[None][seq]
                # prob of being in each state + transition prob to next + prob of observation when in next state
                # (seq, lat, 1) + (seq, lat, lat) -> (seq, lat, lat) + (seq, 1, lat) -> (seq, lat, lat)
                logp_t = delta_prev[...,None] + jnp.log(transition_probs[None][seq]) + jnp.log(mod_emission[seq,:,obs[seq]][:,None])
                delta_t = jnp.max(logp_t, axis=1) #max over previous states -> (seq, lat)
                psi_t = jnp.argmax(logp_t, axis=1) # maximal proable path for each state
                # remember obs duration
                same_ys = obs[seq]==y_prev[seq]
                same_xs = psi_t==psi_prev
                add_dstep = jnp.bitwise_and(same_ys[...,None], same_xs)
                y_dur_t = jnp.where(add_dstep, y_dur_prev+1, 1)
        return (t+1, obs, delta_t, psi_t, y_dur_t), (delta_t, psi_t)
    
    def backward_fn(carry, input):
        t, best_next  = carry
        psi_t, delta_t = input
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                best_t = psi_t[seq,best_next]
                best_delta_t = delta_t[seq,best_t]
        return (t-1, best_t), best_delta_t
    
    last, (delta_stack, psi_stack) = scan(forward_fn, (1, data[:,0], delta_0, psi_0, y_dur_0), jnp.swapaxes(data, 0,1)[1:], history=1) 
    last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[:-1], delta_stack[:-1]), history=1, reverse=True)
    with seq_plate as seq:
        #best_delta_norm = jax.nn.logsumexp(best_delta, axis=0)[seq]-np.log(len_sequences[seq])
        best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[seq])/len_sequences[seq], axis=0))
        
    numpyro.deterministic('log_rec', best_delta_norm)
    numpyro.factor('log', best_delta_norm)

# model 8 working hmm model with forward-backward algorithm, survival emissions depending on durations different across states
def hmm_model_hazard_old(data=None, data_dim=6, hidden_dim=3, transition_probs=None, emission_probs=None, duration=None, dur_dist='lognormal', dur_scale=True, subsample_size=None, eye_constraint=None): #dur_lognormal=None
    num_sequences = data.shape[0]
    len_sequences = jnp.sum(data>=0, axis=1)
    dur_dist_dict = {   'lognormal':dist.LogNormal,
                        'exponential': dist.Exponential,
                        'weibull': dist.Weibull,
                        'levy':dist.Levy,
                        }
    @jax.jit
    def survival(seq, y_prev, d_y_prev):
        if dur_dist=='weibull':
            conc, scale = dur_param['concentration'], dur_param['scale']
            hazard_func = lambda x: (scale**(-conc))*conc*x**(conc-1)
            hazard = jnp.clip(jnp.nan_to_num(hazard_func(d_y_prev[seq][...,None]), nan=0.0), 1e-5, 1-1e-5)
        else:
            duration_dist = dur_dist_dict[dur_dist](**dur_param)
            probdens = jnp.clip(jnp.exp(duration_dist.log_prob(d_y_prev[seq][...,None])), 1e-10, 1)
            survival = jnp.clip(1 - duration_dist.cdf(d_y_prev[seq][...,None]), 1e-10, 1)
            hazard =  jnp.clip(jnp.nan_to_num(probdens / survival, nan=0.0), 0.01, 0.99)
                
        y_prev_bool = jnp.arange(data_dim) == y_prev[seq][...,None] #seq, beh
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool[:,None], emission_probs, jnp.zeros_like(emission_probs)), axis=-1) # insert dimension in y_prev_bool
        non_y_sum = jnp.clip(non_y_sum, 1e-10, 1)
        normalization = hazard / non_y_sum[...,None]
        remainder = emission_probs*normalization
        
        modified_emission = jnp.where(y_prev_bool[:,None],                                               
                                        1-hazard, #set survival emission
                                        remainder,      #set remainder emission
                                        )
        return modified_emission

    ### plates
    seq_plate = numpyro.plate("sequence", num_sequences, subsample_size=subsample_size, dim=-2) #seq
    latent_plate = numpyro.plate("latent", hidden_dim, dim=-1) #lat
    duration_plate = numpyro.plate_stack("duration", (hidden_dim, data_dim), rightmost_dim=-1)

    ### define variables
    if transition_probs is None:
        with latent_plate:
            transition_logits = numpyro.sample("transition_logits", dist.Normal(jnp.zeros(hidden_dim), 1).to_event(1))
            #transition_logits = numpyro.sample("transition_logits", dist.Beta(jnp.ones(hidden_dim)*50, jnp.ones(hidden_dim)*50).to_event(1))
        transition_probs = numpyro.deterministic("transition", jax.nn.softmax(transition_logits, axis=-1)) #lat, lat
        if eye_constraint is not None:
            numpyro.factor("trans_constraint", jnp.where((transition_probs).diagonal() > eye_constraint, 
                                                     0.0, -jnp.inf))
    if emission_probs is None:
        with latent_plate:
            emission_logits = numpyro.sample("emission_logits", dist.Normal(jnp.zeros(data_dim), 1).to_event(1))
        emission_probs =  numpyro.deterministic("emission", jax.nn.softmax(emission_logits, axis=-1)) #lat, obs
        #numpyro.factor("emiss_constraint", jnp.where(emission_probs.std() > 0.05, 0.0, -jnp.inf))
    
    if duration != 'exclude':
        if not isinstance(duration,dict):
            with duration_plate:
                #mean_lognormal = numpyro.sample('dur_lognormal', dist.Normal(10, 1)) #obs ##lat, obs
                if dur_dist=='lognormal':
                    mean_lognormal = numpyro.sample('loc_lognormal', dist.Normal(1.5, 1))
                    std_lognormal = numpyro.sample('scale_lognormal', dist.Normal(1.0, 1))
                    dur_param = {'loc': mean_lognormal, 'scale':std_lognormal}
                elif dur_dist=='exponential':
                    rate_exponential = numpyro.sample('rate_exponential', dist.Uniform(0, 1))
                    dur_param = {'rate': rate_exponential}
                elif dur_dist=='weibull':
                    conc_weibull = numpyro.sample('concentration_weibull', dist.TruncatedNormal(low=0, loc=1, scale=.2))
                    scale_weibull = numpyro.sample('scale_weibull', dist.TruncatedNormal(low=0, loc=6, scale=5))
                    dur_param = {'concentration':conc_weibull, 'scale':scale_weibull}
                elif dur_dist=='levy':
                    loc_levy = numpyro.sample('loc_levy', dist.Normal(7, 1))
                    scale_levy = numpyro.sample('scale_levy', dist.Normal(2, 1))
                    dur_param = {'loc': loc_levy, 'scale':scale_levy}
        else:
            dur_param = duration

    # timepoint 0: 
    # delta_0 - probability of latent given observations and initial probability
    # psi_0 - most likely latent given delta_1
    with seq_plate as seq:
        b_0 = emission_probs[:,data[seq,0]].T #seq, lat
        logp_0 = jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None] #seq, lat, lat
    delta_0 = jnp.max(logp_0, axis=1) #seq, lat
    psi_0 = jnp.argmax(logp_0, axis=1) #seq, lat
    y_dur_0 = jnp.ones_like(delta_0) #seq, lat # to respect different possible length depending on transitions, as many durations as states

    def forward_fn(carry, obs):
        t, y_prev, delta_prev, psi_prev, y_dur_prev = carry
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                if duration != 'exclude': # and jnp.any(y_dur_prev)>=2:
                    mod_emission = survival(seq, y_prev, y_dur_prev) #modify emissions based on d_obs for each state
                else:
                    mod_emission = emission_probs[None][seq]
                #mod_emission = jnp.where((duration != 'exclude' and y_dur_prev>=2)[...,None], 
                #                            survival(seq, y_prev, y_dur_prev),
                #                            emission_probs[None][seq])
                #mod_emission = survival(seq, y_prev, y_dur_prev)
                # prob of being in each state + transition prob to next + prob of observation when in next state
                # (seq, lat, 1) + (seq, lat, lat) -> (seq, lat, lat) + (seq, 1, lat) -> (seq, lat, lat)
                logp_t = delta_prev[...,None] + jnp.log(transition_probs[None][seq]) + jnp.log(mod_emission[seq,:,obs[seq]][:,None])
                delta_t = jnp.max(logp_t, axis=1) #max over previous states -> (seq, lat)
                psi_t = jnp.argmax(logp_t, axis=1) # maximal proable path for each state
                # remember obs duration
                same_ys = obs[seq]==y_prev[seq]
                #same_xs = psi_t==psi_prev
                same_xs = psi_t==jnp.arange(hidden_dim)[None][seq] #whether most likely transition currently is to self
                add_dstep = jnp.bitwise_and(same_ys[...,None], same_xs)
                y_dur_t = jnp.where(add_dstep, y_dur_prev+1, 1)

        return (t+1, obs, delta_t, psi_t, y_dur_t), (delta_t, psi_t)
    
    def backward_fn(carry, input):
        t, best_next  = carry
        psi_t, delta_t = input
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                best_t = psi_t[seq,best_next]
                best_delta_t = delta_t[seq,best_t]
        return (t-1, best_t), best_delta_t
    
    last, (delta_stack, psi_stack) = scan(forward_fn, (1, data[:,0], delta_0, psi_0, y_dur_0), jnp.swapaxes(data, 0,1)[1:], history=1) 
    last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[:-1], delta_stack[:-1]), history=1, reverse=True)
    with seq_plate as seq:
        best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[seq])/len_sequences[seq], axis=0))

    #best_delta_norm = best_delta_norm - (len_sequences-jnp.max(len_sequences))/(jnp.min(len_sequences)-jnp.max(len_sequences))    

    numpyro.deterministic('log_rec', best_delta_norm)
    numpyro.factor('log', best_delta_norm)
    #numpyro.factor('log', jnp.min(best_delta_norm))

# model 8 working hmm model with forward-backward algorithm, survival emissions depending on durations different across states
def hmm_model_hazard(data=None, data_dim=6, hidden_dim=3, transition_probs=None, emission_probs=None, duration=None, dur_dist='lognormal', dur_scale=True, subsample_size=None, eye_constraint=None): #dur_lognormal=None
    num_sequences = data.shape[0]
    len_sequences = jnp.sum(data>=0, axis=1)

    @jax.jit
    def survival(seq, y_prev, d_y_prev):
        conc, scale = dur_param['concentration'], dur_param['scale']
        hazard_func = lambda x: (scale**(-conc))*conc*x**(conc-1)
        hazard = jnp.clip(jnp.nan_to_num(hazard_func(d_y_prev[seq][...,None]), nan=0.0), 1e-5, 1-1e-5)
                
        y_prev_bool = jnp.arange(data_dim) == y_prev[seq][...,None] #seq, beh
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool[:,None], emission_probs, jnp.zeros_like(emission_probs)), axis=-1) # insert dimension in y_prev_bool
        non_y_sum = jnp.clip(non_y_sum, 1e-10, 1)
        normalization = hazard / non_y_sum[...,None]
        remainder = emission_probs*normalization
        
        modified_emission = jnp.where(y_prev_bool[:,None],                                               
                                        1-hazard, #set survival emission
                                        remainder,      #set remainder emission
                                        )
        return modified_emission

    ### plates
    seq_plate = numpyro.plate("sequence", num_sequences, subsample_size=subsample_size, dim=-2) #seq
    latent_plate = numpyro.plate("latent", hidden_dim, dim=-1) #lat
    duration_plate = numpyro.plate_stack("duration", (hidden_dim, data_dim), rightmost_dim=-1)

    ### define variables
    if transition_probs is None:
        with latent_plate:
            transition_logits = numpyro.sample("transition_logits", dist.Normal(jnp.zeros(hidden_dim), 1).to_event(1))
            #transition_logits = numpyro.sample("transition_logits", dist.Beta(jnp.ones(hidden_dim)*50, jnp.ones(hidden_dim)*50).to_event(1))
        transition_probs = numpyro.deterministic("transition", jax.nn.softmax(transition_logits, axis=-1)) #lat, lat
        if eye_constraint is not None:
            numpyro.factor("trans_constraint", jnp.where((transition_probs).diagonal() > eye_constraint, 
                                                     0.0, -jnp.inf))
    if emission_probs is None:
        with latent_plate:
            emission_logits = numpyro.sample("emission_logits", dist.Normal(jnp.zeros(data_dim), 1).to_event(1))
        emission_probs =  numpyro.deterministic("emission", jax.nn.softmax(emission_logits, axis=-1)) #lat, obs
        #numpyro.factor("emiss_constraint", jnp.where(jnp.sort(emission_probs, axis=0)[:,-2] < jnp.sort(emission_probs, axis=0)[:,-1]-.3, 
        #                                             0.0, -jnp.inf))

    if duration != 'exclude':
        if not isinstance(duration,dict):
            with duration_plate:
                conc_weibull = numpyro.sample('concentration_weibull', dist.TruncatedNormal(low=0, loc=1, scale=.2))
                scale_weibull = numpyro.sample('scale_weibull', dist.TruncatedNormal(low=0, loc=6, scale=5))
                dur_param = {'concentration':conc_weibull, 'scale':scale_weibull}
        else:
            dur_param = duration

    equ_latent = equilibrium_distribution(transition_probs)

    # timepoint 0: 
    # delta_0 - probability of latent given observations and initial probability
    # psi_0 - most likely latent given delta_1
    with seq_plate as seq:
        b_0 = emission_probs[:,data[seq,0]].T #seq, lat
        logp_0 = jnp.log(equ_latent[None][seq][...,None]) + jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None] #seq, lat, lat
        #logp_0 = jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None]
    delta_0 = jnp.max(logp_0, axis=1) #seq, lat
    psi_0 = jnp.argmax(logp_0, axis=1) #seq, lat
    y_dur_0 = jnp.ones_like(delta_0) #seq, lat # to respect different possible length depending on transitions, as many durations as states

    def forward_fn(carry, obs):
        t, y_prev, delta_prev, psi_prev, y_dur_prev = carry
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                if duration != 'exclude': # and jnp.any(y_dur_prev)>=2:
                    mod_emission = survival(seq, y_prev, y_dur_prev) #modify emissions based on d_obs for each state
                else:
                    mod_emission = emission_probs[None][seq]
                
                # prob of being in each state + transition prob to next + prob of observation when in next state
                # (seq, lat, 1) + (seq, lat, lat) -> (seq, lat, lat) + (seq, 1, lat) -> (seq, lat, lat)
                logp_t = delta_prev[...,None] + jnp.log(transition_probs[None][seq]) + jnp.log(mod_emission[seq,:,obs[seq]][:,None])
                delta_t = jnp.max(logp_t, axis=1) #max over previous states -> (seq, lat)
                psi_t = jnp.argmax(logp_t, axis=1) # maximal proable path for each state
                # remember obs duration
                same_ys = obs[seq]==y_prev[seq]
                #same_xs = psi_t==psi_prev
                same_xs = psi_t==jnp.arange(hidden_dim)[None][seq] #whether most likely transition currently is to self
                add_dstep = jnp.bitwise_and(same_ys[...,None], same_xs)
                y_dur_t = jnp.where(add_dstep, y_dur_prev+1, 1)

        return (t+1, obs, delta_t, psi_t, y_dur_t), (delta_t, psi_t)

    def backward_fn(carry, input):
        t, best_next  = carry
        #psi_t, delta_t = input
        psi_t, delta_t, delta_prev = input
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                best_t = psi_t[seq,best_next]
                #best_delta_t = delta_t[seq,best_t]
                #best_delta_t = (delta_t[seq,best_t]/(t)) #geometric mean
                best_delta_t = (delta_t[seq]-delta_prev[seq])[seq,best_t] #devide by previous value instead by timestep
        return (t-1, best_t), best_delta_t
    
    last, (delta_stack, psi_stack) = scan(forward_fn, (1, data[:,0], delta_0, psi_0, y_dur_0), jnp.swapaxes(data, 0,1)[1:], history=1) 
    #last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[:-1], delta_stack[:-1]), history=1, reverse=True)
    last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[1:-1], delta_stack[1:-1], delta_stack[:-2]), history=1, reverse=True)
    with seq_plate as seq:
        #best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[seq])/len_sequences[seq], axis=0))      
        best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[:,seq]), axis=0)/len_sequences[seq])      
        #best_delta_norm = jax.scipy.special.logsumexp(best_delta[:,seq], axis=0) 
        #best_delta_norm = jnp.sum(best_delta[:,seq], axis=0)/len_sequences[seq]
        #best_delta_norm = best_delta[:,seq]
        #best_delta_norm = jax.scipy.special.logsumexp(delta_stack[-1,seq])

    numpyro.deterministic('log_rec', best_delta_norm)
    numpyro.factor('log', best_delta_norm)
    #numpyro.factor('log', jnp.min(best_delta_norm))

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

# model 8 working hmm model with forward-backward algorithm, survival emissions depending on durations different across states
def hmm_model_hazard_messedup(data=None, data_dim=6, hidden_dim=3, transition_probs=None, emission_probs=None, duration=None, dur_dist='lognormal', dur_scale=True, subsample_size=None, eye_constraint=None): #dur_lognormal=None
    num_sequences = data.shape[0]
    len_sequences = jnp.sum(data>=0, axis=1)

    # calculate lower and upper bounds of std to constratin model into that space
    o_count = jnp.stack([jnp.sum(data==o, axis=1) for o in range(6)])
    o_percentage = o_count/jnp.sum(o_count, axis=0)
    o_pmean = jnp.mean(o_percentage, axis=1)
    o_pstd = jnp.std(o_percentage, axis=1)
    o_lower = jnp.clip(o_pmean-o_pstd, 0, 1)
    o_upper = jnp.clip(o_pmean+o_pstd, 0, 1)

    @jax.jit
    def survival(seq, y_prev, d_y_prev):
        if dur_dist=='weibull':
            conc, scale = dur_param['concentration'], dur_param['scale']
            hazard_func = lambda x: (scale**(-conc))*conc*x**(conc-1)
            hazard = jnp.clip(jnp.nan_to_num(hazard_func(d_y_prev[seq][...,None]), nan=0.0), 1e-5, 1-1e-5)
        else:
            raise ValueError('dur_dist is other than "weibull"')
                
        y_prev_bool = jnp.arange(data_dim) == y_prev[seq][...,None] #seq, beh
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool[:,None], emission_probs, jnp.zeros_like(emission_probs)), axis=-1) # insert dimension in y_prev_bool
        non_y_sum = jnp.clip(non_y_sum, 1e-10, 1)
        normalization = hazard / non_y_sum[...,None]
        remainder = emission_probs*normalization
        
        modified_emission = jnp.where(y_prev_bool[:,None],                                               
                                        1-hazard, #set survival emission
                                        remainder,      #set remainder emission
                                        )
        return modified_emission

    ### plates
    seq_plate = numpyro.plate("sequence", num_sequences, subsample_size=subsample_size, dim=-2) #seq
    latent_plate = numpyro.plate("latent", hidden_dim, dim=-1) #lat
    duration_plate = numpyro.plate_stack("duration", (hidden_dim, data_dim), rightmost_dim=-1)

    ### define variables
    if transition_probs is None:
        with latent_plate:
            transition_logits = numpyro.sample("transition_logits", dist.Normal(jnp.zeros(hidden_dim), 1).to_event(1))
        transition_probs = numpyro.deterministic("transition", jax.nn.softmax(transition_logits, axis=-1)) #lat, lat
        if eye_constraint is not None:
            numpyro.factor("trans_constraint", jnp.where((transition_probs).diagonal() > eye_constraint, 
                                                     0.0, -jnp.inf))
    if emission_probs is None:
        with latent_plate:
            emission_logits = numpyro.sample("emission_logits", dist.Normal(jnp.zeros(data_dim), 1).to_event(1))
        emission_probs =  numpyro.deterministic("emission", jax.nn.softmax(emission_logits, axis=-1)) #lat, obs
        #numpyro.factor("emiss_constraint", jnp.where(emission_probs.std() > 0.1, 0.0, -jnp.inf))

    equ_latent = equilibrium_distribution(transition_probs)
    equ_obs = jnp.sum(equ_latent[:,None] * emission_probs, axis=0)
    numpyro.deterministic("o_lower", o_lower)
    numpyro.deterministic("o_upper", o_upper)
    numpyro.deterministic("equil_obs", equ_obs)
    equ_constraint = jnp.where(jnp.all(jnp.bitwise_and(equ_obs>=o_lower, equ_obs<=o_upper)), 0.0, -jnp.inf)
    numpyro.deterministic("equil_constraint", equ_constraint)
    #numpyro.factor("equillibrium_constraint", equ_constraint)
    
    if duration != 'exclude':
        if not isinstance(duration,dict):
            with duration_plate:
                if dur_dist=='weibull':
                    conc_weibull = numpyro.sample('concentration_weibull', dist.TruncatedNormal(low=0, loc=1, scale=.2))
                    scale_weibull = numpyro.sample('scale_weibull', dist.TruncatedNormal(low=0, loc=6, scale=5))
                    dur_param = {'concentration':conc_weibull, 'scale':scale_weibull}
                else:
                    raise ValueError('dur_dist is other than "weibull"')
        else:
            dur_param = duration

    # timepoint 0: 
    # delta_0 - probability of latent given observations and initial probability
    # psi_0 - most likely latent given delta_1
    with seq_plate as seq:
        b_0 = emission_probs[:,data[seq,0]].T #seq, lat
        #logp_0 = jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None] #seq, lat, lat
        logp_0 = jnp.log(equ_latent[None][seq][...,None]) + jnp.log(transition_probs[None][seq]) + jnp.log(b_0)[:,None] #seq, lat, lat
    delta_0 = jnp.max(logp_0, axis=1) #seq, lat
    psi_0 = jnp.argmax(logp_0, axis=1) #seq, lat
    y_dur_0 = jnp.ones_like(delta_0) #seq, lat # to respect different possible length depending on transitions, as many durations as states

    def forward_fn(carry, obs):
        t, y_prev, delta_prev, psi_prev, y_dur_prev = carry
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                if duration != 'exclude':
                    mod_emission = survival(seq, y_prev, y_dur_prev) #modify emissions based on d_obs for each state
                else:
                    mod_emission = emission_probs[None][seq]

                # prob of being in each state + transition prob to next + prob of observation when in next state
                # (seq, lat, 1) + (seq, lat, lat) -> (seq, lat, lat) + (seq, 1, lat) -> (seq, lat, lat)
                logp_t = delta_prev[...,None] + jnp.log(transition_probs[None][seq]) + jnp.log(mod_emission[seq,:,obs[seq]][:,None])
                delta_t = jnp.max(logp_t, axis=1) #max over previous states -> (seq, lat)
                psi_t = jnp.argmax(logp_t, axis=1) # maximal proable path for each state
                # remember obs duration
                same_ys = obs[seq]==y_prev[seq]
                #same_xs = psi_t==psi_prev
                same_xs = psi_t==jnp.arange(hidden_dim)[None][seq] #whether most likely transition currently is to self
                add_dstep = jnp.bitwise_and(same_ys[...,None], same_xs)
                y_dur_t = jnp.where(add_dstep, y_dur_prev+1, 1)

        return (t+1, obs, delta_t, psi_t, y_dur_t), (delta_t, psi_t)
    
    def backward_fn(carry, input):
        t, best_next  = carry
        psi_t, delta_t, delta_prev = input
        with seq_plate as seq:
            with handlers.mask(mask=(t<len_sequences[seq])[...,None]):
                best_t = psi_t[seq,best_next]
                best_delta_t = delta_t[seq,best_t]
                #best_delta_t = (delta_t[seq,best_t]/(t)) *10#jnp.mean(len_sequences) 
                #best_delta_t = (delta_t[seq]-delta_prev[seq])[seq,best_t] *10 #devide by previous value instead by timestep
        return (t-1, best_t), best_delta_t
    
    last, (delta_stack, psi_stack) = scan(forward_fn, (1, data[:,0], delta_0, psi_0, y_dur_0), jnp.swapaxes(data, 0,1)[1:], history=1) 
    #last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[:-1], delta_stack[:-1], delta_stack[:-1]), history=1, reverse=True)
    last_bw, best_delta = scan(backward_fn, (data.shape[1]-1, jnp.argmax(delta_stack[-1], axis=-1)), (psi_stack[1:-1], delta_stack[1:-1], delta_stack[:-2]), history=1, reverse=True)
    with seq_plate as seq:
        #best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[seq])/len_sequences[seq], axis=0))      
        best_delta_norm = jnp.log(jnp.sum(jnp.exp(best_delta[:,seq]), axis=0)/len_sequences[seq])   
        #best_delta_norm = jnp.log(jnp.sum(jnp.exp(delta_stack[-1][seq]), axis=0)/len_sequences[seq])    

    numpyro.deterministic('log_rec', best_delta_norm)
    numpyro.factor('log', best_delta_norm)

# custom initailisation strategy, that defaults to init_to_median if values are not provided
def init_to_custom(site=None, values={}, init_strategy_rest='init_to_uniform', **strategy_kwargs):
    dispatcher = {
        'init_to_feasible': init_to_feasible,
        'init_to_mean': init_to_mean,
        'init_to_median': init_to_median,
        'init_to_sample': init_to_sample,
        'init_to_uniform': init_to_uniform,
    }
    
    if site is None:
        return partial(init_to_custom, values=values, init_strategy_rest=init_strategy_rest, **strategy_kwargs)
    if site["type"] == "sample" and not site["is_observed"]:
        if site["name"] in values:
            return values[site["name"]]
        else:
            return dispatcher[init_strategy_rest](site, **strategy_kwargs)
        
# Viterbi
def viterbi(obs, transitons_prob, emissions_prob, dur_param=None, dur_dist=dist.LogNormal, initial_prob=None):

    """def survival(y_prev, d_y):
        o_states = jnp.arange(b.shape[1])
        duration_dist = dur_dist(**dur_param)
        b_survival = jnp.clip(1 - d_dist.cdf(d_y), 1e-10, 1) #get probability at duration from survival curve

        y_prev_bool = o_states == y_prev #boolean of previous observation
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool, jnp.exp(b), jnp.zeros_like(b)), axis=-1) # sum over prob of previously not encountered observation
        y_prev_survival = jnp.where(y_prev_bool, b_survival, jnp.zeros_like(b_survival)).max(axis=-1) #do I need this, or can I simply index b_survival?
        normalization = (1 - y_prev_survival) / non_y_sum #normalisation factor 
        b_remainder = jnp.exp(b)*normalization[...,None]
        b_new = jnp.where(y_prev_bool,
                          b_survival, #set survival emission
                          b_remainder,              #set remainder emission
                          )
        return jnp.log(b_new)"""

    def survival(y_prev, d_y):
        o_states = jnp.arange(b.shape[1])
        duration_dist = dur_dist(**dur_param)
        probdens = jnp.clip(jnp.exp(duration_dist.log_prob(d_y)), 1e-10, 1)
        survival = jnp.clip(1 - duration_dist.cdf(d_y), 1e-10, 1)
        hazard =  jnp.clip(jnp.nan_to_num(probdens / survival, nan=0.0), 1e-10, 1)
                
        y_prev_bool = o_states == y_prev #boolean of previous observation
        non_y_sum = jnp.sum(jnp.where(~y_prev_bool, jnp.exp(b), jnp.zeros_like(b)), axis=-1) # sum over prob of previously not encountered observation
        normalization = hazard / non_y_sum[...,None]
        remainder = jnp.exp(b)*normalization
        
        b_new = jnp.where(y_prev_bool,
                            1-hazard, #set survival emission
                            remainder,      #set remainder emission
                            )
        return jnp.log(b_new)

    # a - transitions
    # b - emissions
    # pi - inital
    # d - duration
    a = jnp.log(transitons_prob)
    b = jnp.log(emissions_prob)
    pi = jnp.log(initial_prob) if initial_prob is not None else jnp.log(jnp.ones(a.shape[0])/a.shape[0])

    # timepoint 0: 
    # delta_1 - probability of latent given observations and initial probability
    # psi_1 - most likely latent given delta_1
    b_o1 = b[:,obs[0]]
    delta_1 = pi + b_o1
    psi_1 = jnp.argmax(delta_1)

    # timepoit 1 to T:
    d_obs = jnp.zeros((a.shape[0],1)) # to respect different possible length depending on transitions, as many durations as states
    delta = jnp.zeros((obs.shape[0], a.shape[0])).at[0].set(delta_1)
    psi = jnp.zeros((obs.shape[0], a.shape[0])).at[0].set(psi_1)
    for t in range(1, len(obs)):
        a_t = (delta[t-1] + a.T).T # current transition prob, considering prob of being in each state
        if dur_param is not None:
            b_t = survival(obs[t-1], d_obs) #modify emissions based on d_obs for each state
        else:
            b_t = b
        comb_prob = a_t + b_t[:,obs[t]] # combined probability of transitions given history and emission into current obs
        delta_t = jnp.max(comb_prob, axis=0) # probability of maximal probable path for each state
        psi_t = jnp.argmax(comb_prob, axis=0) # maximal proable path for each state

        #set delta and psi
        delta = delta.at[t].set(delta_t)
        psi = psi.at[t].set(psi_t)

        # remember obs duration
        #d_obs += 1 if (obs[t] == obs[t-1] and psi[t] == psi[t-1]) else 0
        d_obs = jnp.where((obs[t] == obs[t-1] and psi[t] == psi[t-1])[...,None], d_obs+1, 1)
    
    best = jnp.zeros_like(obs).at[-1].set(jnp.argmax(delta[-1]))
    for t in range(len(obs)-2, -1, -1):
        best = best.at[t].set(psi[t,best[t+1]])
    
    return best, psi, delta

def trace_posterior_distplot(mcmc=None, dist_params=None, dist_=dist.Poisson, dist_samples={},sample_kwargs={}, xlim=(0,10), ax=None, 
                             state_color=['#BB0A21','#FF680A','#ffa047','#0B305E','#6B0F67','#a24d91'], latent_linestyle=['-','--',':']):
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

class ModelUtils():
    def __init__(self, model, obs_name='y'):
        self.model = model
        self.obs_name = obs_name
        self.log_lk = None

    # from https://num.pyro.ai/en/0.5.0/handlers.html
    def log_likelihood(self, rng_key, params, *args, **kwargs):
        model = handlers.substitute(handlers.seed(self.model, rng_key), params) # Injects the provided parameter values into the model
        model_trace = handlers.trace(model).get_trace(*args, **kwargs) # Records execution of model in trace
        obs_node = model_trace[self.obs_name] # retrieves observation node
        return obs_node['fn'].log_prob(obs_node['value']) # return log probability of observations under model with set params

    # from https://num.pyro.ai/en/0.5.0/handlers.html
    def log_predictive_density(self, rng_key, params, *args, **kwargs):
        n = list(params.values())[0].shape[0] # Extracts the batch size (num_samples)
        log_lk_fn = vmap(lambda rng_key, params: self.log_likelihood(rng_key, params, *args, **kwargs)) # setup log_likelihood function as vmap
        log_lk_vals = log_lk_fn(random.split(rng_key, n), params) # call log_likelihood function with n independent rng_keys 
        self.log_lk = jnp.sum(logsumexp(log_lk_vals, 0) - jnp.log(n)) # avegrage log likelihood
        return self.log_lk

    def bic(self, n_freeparams, n_obs, rng_key=None, params=None,  *args, **kwargs):
        if self.log_lk is None:
            _ = self.log_predictive_density(rng_key, params, *args, **kwargs)
        bic = -2 * self.log_lk + n_freeparams * jnp.log(n_obs)
        return bic

from numpyro.infer import MCMC, NUTS, HMCECS, BarkerMH, HMC
from numpyro.handlers import reparam
from numpyro.infer.reparam import LocScaleReparam
import pickle

def low_std_chains(mcmc,ignore_keys=['equil_constraint', 'o_lower','o_upper','equil_obs', 'logp_rec', 'logp']):
    posterior_samples = mcmc.get_samples(group_by_chain=True)
    affect_chain_across_keys = jnp.array([], dtype=int)
    for key in posterior_samples:
        if key in ignore_keys:
            continue
        low_std = jnp.std(posterior_samples[key],axis=1) <= 1e-5
        affect_chain = jnp.where(jnp.any(low_std.reshape(mcmc.num_chains,-1), axis=1))[0]
        affect_chain_across_keys = jnp.hstack([affect_chain_across_keys,affect_chain])
        if jnp.any(low_std):
            print(f'UserWarning: {key} posterior samples appears to have a single value or no finite values in chain {affect_chain}')
    affect_chain_across_keys = jnp.unique(affect_chain_across_keys)
    return affect_chain_across_keys

def replace_bad_chain(mcmc,r0):
    affect_chain_across_keys = low_std_chains(mcmc)
    if affect_chain_across_keys.size > 0:
        print(f'UserWarning: posterior samples appear to have a single value or no finite values in chain {affect_chain_across_keys}. Changing rng_keys for those.')
    r1 = r0.at[affect_chain_across_keys].set(jax.vmap(lambda x: random.split(x, num=1))(r0[affect_chain_across_keys]).squeeze())
    return r1, affect_chain_across_keys.size==0

def run_mcmc(rng_key, data_obs, model_kwargs={}, kernel_kwargs={}, hmcecs_kwargs=None, mcmc_kwargs={}, num_chunks=1, outpath='mcmc.pkl', model=hmm_model_fb):
    #reparam_model = reparam(model, config={"dur_stdlognormal": LocScaleReparam(0),
    #                                              "dur_lognormal": LocScaleReparam(0),})
    kernel_type = kernel_kwargs.pop('kernel_type',None)
    if kernel_type == 'barkermh':
        print('Kernel used is barkermh')
        kernel = BarkerMH(model, **kernel_kwargs)
    elif kernel_type == 'nuts':
        print('Kernel used is nuts')
        kernel = NUTS(model, **kernel_kwargs)
        
    extra_fields=['potential_energy']
    if hmcecs_kwargs is not None:
        kernel = HMCECS(kernel, **hmcecs_kwargs, ) 
        #model_kwargs['subsample_size'] = np.ceil(data_obs.shape[0]/hmcecs_kwargs['num_blocks']).astype(int) #10 #
        extra_fields = []
    else:
        model_kwargs.pop('subsample_size',None)
    mcmc = MCMC(kernel, **mcmc_kwargs)

    warmup_key, rng_key = random.split(rng_key)
    warmup_key = random.split(warmup_key, num=mcmc_kwargs['num_chains'])

    # testrun chain with 100 samples:
    print('Testrun mcmc to check bad initialisation.')
    import copy
    all_passed = False
    mcmc_testrun = copy.copy(mcmc)
    mcmc_testrun.num_warmup = 100
    mcmc_testrun.progress_bar = False
    test_i = 0
    while not all_passed:
        if test_i >= 10:
            break
        print(f'testrun iter: {test_i}')
        mcmc_testrun.warmup(warmup_key, data_obs, **model_kwargs, extra_fields=extra_fields, collect_warmup=True)
        warmup_key, all_passed = replace_bad_chain(mcmc_testrun, warmup_key)
        test_i += 1
    #print('NO TESTRUN MADE TO CHECK BAD INITIALISATION')

    # warmup
    mcmc.warmup(warmup_key, data_obs, **model_kwargs, extra_fields=extra_fields, collect_warmup=True)
    with open(outpath.replace('.pkl','_warmup.pkl'), 'wb') as f:
        pickle.dump(mcmc, f)

    # sampling
    mcmc.run(rng_key, data_obs, **model_kwargs, extra_fields=extra_fields,)
    with open(outpath, 'wb') as f:
        pickle.dump(mcmc, f)
    return mcmc


from numpyro.infer import Predictive, SVI, Trace_ELBO
def run_svi(model, guide, rng_key, data_obs, svi_kwargs={}, model_kwargs={}, outpath='svi.pkl'):
    num_steps = svi_kwargs.pop('num_steps',1000)

    optimizer = numpyro.optim.Adam(step_size=0.0005)
    svi = SVI(model, guide, optimizer, loss=Trace_ELBO())
    svi_result = svi.run(rng_key, num_steps, data_obs, **svi_kwargs, **model_kwargs)
    params = svi_result.params
    
    with open(outpath, 'wb') as f:
        pickle.dump(svi_result, f)
    return params


from scipy.optimize import fsolve
from scipy.special import gamma
from scipy.stats import weibull_min
def estimate_weibull_params(mean, std):
    """
    Estimates the shape (concentration) and scale parameters 
    of a 2-parameter Weibull distribution from its mean and std dev.
    """
    # Define the target equation based on CV^2 (coefficient of variation squared)
    target_cv_sq = (std / mean) ** 2
    
    def objective_function(c):
        # Prevent math domain errors for negative/zero shape parameters during optimization
        if c <= 0:
            return 1e6
        
        theoretical_cv_sq = (gamma(1 + 2/c) / (gamma(1 + 1/c) ** 2)) - 1
        return theoretical_cv_sq - target_cv_sq

    # Initial guess for the shape parameter 'c' based on a standard empirical approximation
    initial_guess = (std / mean) ** (-1.086)
    
    # Solve for shape parameter c
    shape_param = fsolve(objective_function, x0=initial_guess)[0]
    
    # Analytical solve for scale parameter lambda
    scale_param = mean / gamma(1 + 1/shape_param)
    
    return shape_param, scale_param

def load_modelparams(model_file='None',outpath=''):
    if model_file!='None':
        try: # try to treat model_file as complete path
            with open(model_file, 'r') as file:
                params = json.load(file)
            print(f"Loaded parameters from {model_file}")
        except Exception:
            try: # try to treat model_file as file in outpath
                with open(os.path.join(os.path.dirname(outpath), model_file), 'r') as file:
                    params = json.load(file)
                print(f"Loaded parameters from {os.path.join(os.path.dirname(outpath), model_file)}")
            except FileNotFoundError as e:
                raise FileNotFoundError(f"No file under '{model_file}' or '{os.path.join(os.path.dirname(outpath), model_file)}'")
        params = {k: jnp.array(v) for k, v in params.items()} # transfer to jax
        return params