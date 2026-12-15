"""Restore the released AQM checkpoint and score paired observations."""
import importlib.util
import warnings

import numpy as np

from impls.metrics import iqe, xy
from impls.runtime.artifacts import read, sha


def restore(checkpoint, official_source, expected, observations):
    import jax
    from flax import serialization

    if jax.default_backend() != 'cpu':
        raise RuntimeError('Metric test requires JAX on CPU')
    receipt = read(checkpoint.with_suffix('.json'))
    digest = sha(checkpoint)
    if receipt['step'] != expected['step'] or receipt['aqm_commit'] != expected['aqm_commit'] or digest != receipt['sha256']:
        raise ValueError(f'Checkpoint receipt mismatch: {checkpoint}')
    saved = serialization.msgpack_restore(checkpoint.read_bytes())['0']['iqe']
    if int(saved['step']) != expected['step']:
        raise ValueError(f'Wrong IQE optimizer step: {checkpoint}')
    official_params = saved['params']
    params = official_params['params']['distance']
    logits = params['alpha']['logit_value']
    width = expected['width']
    if logits.shape != (2,) or params['phi']['Dense_3']['bias'].shape != (2, width):
        raise ValueError('Expected two width-matched SimpleIQE heads')

    # Use the official encoder and check the cached-feature reductions against
    # the official end-to-end call, including reverse and identity pairs.
    source_spec = importlib.util.spec_from_file_location('metric_test_aqm_networks', official_source)
    upstream = importlib.util.module_from_spec(source_spec)
    with warnings.catch_warnings():
        source_spec.loader.exec_module(upstream)
    reference = upstream.Distance(n_distances=2, mode='simple', residual=False, dropout=0.,
                                  hidden_sizes=(width,) * 3, latent_size=width, dim_per_component=1,
                                  layer_norm=True, init_scaling=.1)
    alpha = jax.nn.sigmoid(logits)

    @jax.jit
    def encode(rows):
        _, features, _ = reference.apply(official_params, rows, rows, True, True, False)
        return features.swapaxes(0, 1), alpha

    end_to_end = jax.jit(lambda a, b: reference.apply(official_params, a, b, True, True, True)[0])
    left = observations[np.linspace(0, len(observations) - 1, 24, dtype=int)]
    right = left[::-1].copy()
    right[-4:] = left[-4:]
    ref = np.asarray(end_to_end(left, right)).T
    a, alpha = encode(left)
    b, _ = encode(right)
    a, b, alpha = map(np.asarray, (a, b, alpha))
    actual = directional_heads(a, b, alpha)
    np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-4)
    sym = iqe.symmetric_cost(np.asarray(a), np.asarray(b), np.asarray(alpha)).diagonal()
    reverse = directional_heads(b, a, alpha)
    np.testing.assert_allclose(sym, np.maximum(actual.mean(axis=-1), reverse.mean(axis=-1)), rtol=1e-5, atol=1e-4)
    return encode, dict(path=checkpoint, sha256=digest, step=int(saved['step']),
                        aqm_commit=receipt['aqm_commit'], official_network_sha256=sha(official_source),
                        parity_pairs=len(left), max_abs_upstream_head_error=float(np.max(np.abs(actual - ref))))


def directional_heads(left, right, alpha):
    positive = np.subtract(left, right, dtype=np.float64)
    np.maximum(positive, 0, out=positive)
    return alpha * positive.max(axis=-1) + (1.0 - alpha) * positive.mean(axis=-1)


def row_metrics(observations, rows, encode, batch_size):
    """Cache IQE features for the selected records rather than encoding the dataset."""
    chunks = []
    for first in range(0, len(rows), batch_size):
        chunk = observations[rows[first:first + batch_size]]
        padded = np.pad(chunk, ((0, batch_size - len(chunk)), (0, 0)))
        features, alpha = encode(padded)
        chunks.append(np.asarray(features)[:len(chunk)])
    features, alpha = np.concatenate(chunks), np.asarray(alpha, dtype=np.float64)
    if not np.isfinite(features).all() or not np.isfinite(alpha).all():
        raise ValueError('Nonfinite IQE features')

    def iqe_distance(source, target):
        a, b = np.broadcast_arrays(np.searchsorted(rows, source), np.searchsorted(rows, target))
        pieces = []
        for first in range(0, a.size, batch_size):
            left = features[a.reshape(-1)[first:first + batch_size]]
            right = features[b.reshape(-1)[first:first + batch_size]]
            pieces.append(directional_heads(left, right, alpha).mean(axis=-1))
        return np.concatenate(pieces).reshape(a.shape)

    return {'xy': lambda a, b: xy.distance(observations[a, :2].astype(np.float64),
                                           observations[b, :2].astype(np.float64)),
            'iqe': iqe_distance}
