# https://forum.pyro.ai/t/implementing-waic-for-numpyro-model/4672/5
# which was ported from https://docs.pyro.ai/en/stable/_modules/pyro/ops/stats.html#waic

import jax.numpy as jnp
import jax.scipy.special as jsp


def _weighted_mean(
    input: jnp.ndarray,
    log_weights: jnp.ndarray,
    axis: int = 0,
    keepdims: bool = False,
) -> jnp.ndarray:
    """
    Computes the weighted mean of `input` using `log_weights` along the specified axis.

    Args:
        input: Array containing values whose mean is computed.
        log_weights: Log weights array. Must be 1D and match `input.shape[axis]`.
        axis: Axis along which to compute the mean.
        keepdims: Whether to keep the reduced axis dimension.

    Returns:
        Weighted mean of `input` along the specified axis.
    """
    axis = input.ndim + axis if axis < 0 else axis

    expand_dims = tuple(range(1, input.ndim - axis))
    log_weights = jnp.expand_dims(log_weights, axis=expand_dims)

    log_weights_norm = log_weights - jsp.logsumexp(
        log_weights, axis=axis, keepdims=True
    )
    weights = jnp.exp(log_weights_norm)

    return jnp.sum(input * weights, axis=axis, keepdims=keepdims)


def _weighted_variance(
    input: jnp.ndarray,
    log_weights: jnp.ndarray,
    axis: int = 0,
    keepdims: bool = False,
    unbiased: bool = False,
) -> jnp.ndarray:
    """
    Computes the weighted variance of `input` using `log_weights` along the specified axis.

    Args:
        input: Array containing values whose variance is computed.
        log_weights: Log weights array. Must be 1D and match `input.shape[axis]`.
        axis: Axis along which to compute the variance.
        keepdims: Whether to keep the reduced axis dimension.
        unbiased: Whether to apply Bessel's correction (use N/(N-1) scaling).

    Returns:
        Weighted variance of `input` along the specified axis.
    """
    mean = _weighted_mean(input, log_weights, axis=axis, keepdims=True)
    deviation_squared = (input - mean) ** 2

    if unbiased:
        weights = jnp.exp(log_weights - jsp.logsumexp(log_weights))
        ess = (jnp.sum(weights) ** 2) / jnp.sum(weights**2)
        correction = ess / (ess - 1.0)
    else:
        correction = 1.0

    return (
        _weighted_mean(deviation_squared, log_weights, axis=axis, keepdims=keepdims)
        * correction
    )


def waic(
    log_likelihood: jnp.ndarray,
    log_weights: jnp.ndarray = None,
    pointwise: bool = False,
    axis: int = 0,
):
    """
    Computes the WAIC (Widely Applicable Information Criterion) for Bayesian model comparison.

    Args:
        log_likelihood: Log-likelihood array of shape (n_samples, ...).
        log_weights: Optional log weights array of shape (n_samples,).
        pointwise: Return pointwise values instead of summed.
        axis: Sample axis in `log_likelihood` (default 0).

    Returns:
        tuple: (WAIC value, effective number of parameters p_waic)
                If `pointwise=True`, returns pointwise components instead of summed totals.
    """
    if log_weights is None:
        log_weights = jnp.zeros(log_likelihood.shape[axis])
    else:
        expected_shape = (log_likelihood.shape[axis],)
        if log_weights.shape != expected_shape:
            raise ValueError(
                f"log_weights must have shape {expected_shape}, got {log_weights.shape}"
            )

    axis = log_likelihood.ndim + axis if axis < 0 else axis

    expanded_weights = log_weights.reshape(
        [-1] + (log_likelihood.ndim - axis - 1) * [1]
    )
    weighted_log_likelihood = log_likelihood + expanded_weights
    lpd = jsp.logsumexp(weighted_log_likelihood, axis=axis) - jsp.logsumexp(
        log_weights, axis=0
    )

    p_waic = _weighted_variance(log_likelihood, log_weights, axis=axis, unbiased=False)

    elpd = lpd - p_waic
    waic_values = -2 * elpd

    return (
        (waic_values, p_waic) if pointwise else (jnp.sum(waic_values), jnp.sum(p_waic))
    )