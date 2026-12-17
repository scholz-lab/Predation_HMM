# https://forum.pyro.ai/t/implementing-waic-for-numpyro-model/4672/5
# which was ported from https://docs.pyro.ai/en/stable/_modules/pyro/ops/stats.html#waic

import jax.numpy as jnp
import jax.scipy.special as jsp


def waic(
    log_likelihood: jnp.ndarray,
    pointwise: bool = False,
    scale = 'deviance',
):
    """
    Computes the WAIC (Widely Applicable Information Criterion) for Bayesian model comparison.
    Following arviz computation: https://python.arviz.org/en/v0.13.0/api/generated/arviz.waic.html

    Args:
        log_likelihood: Log-likelihood array of shape (n_chains, n-samples, ...).
        pointwise: Return pointwise values instead of summed.
        scale: Output scale for WAIC.

    Returns:
        tuple: (WAIC value, effective number of parameters p_waic, standard error of waic)
                If `pointwise=True`, returns pointwise components instead of summed totals.
    """
    if scale == "deviance":
        scale_value = -2
    elif scale == "log":
        scale_value = 1
    elif scale == "negative_log":
        scale_value = -1
    else:
        raise TypeError('Valid scale values are "deviance", "log", "negative_log"')
    
    #print(log_likelihood.shape)
    log_likelihood = log_likelihood.reshape(-1, *log_likelihood.shape[2:]) # chains*samples, rec
    shape = log_likelihood.shape # 
    n_samples = shape[0]
    n_data_points = jnp.prod(jnp.array(shape[1:]))
    #print(f'shape: {shape}, n samples {n_samples}, n_data_points {n_data_points}')

    lppd_i = jsp.logsumexp(log_likelihood, axis=0) - jnp.log(n_samples) #jnp.log((1/n_samples) * jnp.sum(jnp.exp(log_likelihood)))
    vars_lpd = log_likelihood.var(axis=0)

    waic_i = scale_value * (lppd_i - vars_lpd)
    waic_se = (n_data_points * jnp.var(waic_i)) ** 0.5
    #waic_se = jnp.std(waic_i) / jnp.sqrt(n_data_points)
    waic_sum = jnp.sum(waic_i)
    p_waic = jnp.sum(vars_lpd)

    return (
        (waic_i, p_waic, waic_se) if pointwise else (waic_sum, p_waic, waic_se)
    )