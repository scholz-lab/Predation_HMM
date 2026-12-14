import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import stats
import json

import numpyro.distributions as dist
from numpyro.infer.initialization import init_to_feasible,  init_to_mean, init_to_median, init_to_sample, init_to_uniform
from functools import partial

import jax.numpy as jnp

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


from scipy.optimize import fsolve
from scipy.special import gamma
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