"""Read-only CPU audit of Q-decoder decisions on saved executed trajectories.

The source trajectories and episode records are never modified. Exact ties
between duplicate clipped candidate actions are distinguished from ties between
different actions, because only the latter can create directional tie bias.
"""
import argparse
import itertools
import os
from pathlib import Path
import traceback

import numpy as np

from .common import read, sha256, status, write


def _stats(value):
    x = np.asarray(value, np.float64).reshape(-1)
    finite = np.isfinite(x)
    result = {'count': int(x.size), 'finite_count': int(finite.sum())}
    if finite.any():
        x = x[finite]
        result.update(mean=float(x.mean()), min=float(x.min()), max=float(x.max()))
        for name, q in (('p01', .01), ('p05', .05), ('p50', .5), ('p95', .95), ('p99', .99)):
            result[name] = float(np.quantile(x, q))
    return result


def _sample_executed(observation_offsets, action_offsets, records, total_observations,
                     total_actions, count, seed):
    """Map sampled global action indices to their pre-action observation."""
    oo = np.asarray(observation_offsets, np.int64)
    ao = np.asarray(action_offsets, np.int64)
    if oo.ndim != 1 or ao.ndim != 1 or len(oo) != len(records) + 1 or len(ao) != len(oo):
        raise ValueError('Episode records and trajectory offset arrays disagree.')
    if oo[0] != 0 or ao[0] != 0 or oo[-1] != total_observations or ao[-1] != total_actions:
        raise ValueError('Offsets do not cover the saved arrays exactly.')
    if np.any(np.diff(oo) < 1) or np.any(np.diff(ao) < 0):
        raise ValueError('Invalid or nonmonotone episode offsets.')
    if not np.array_equal(np.diff(oo), np.diff(ao) + 1):
        raise ValueError('Each episode must have exactly one more state than actions.')
    for i, record in enumerate(records):
        if int(record['steps']) != int(ao[i + 1] - ao[i]):
            raise ValueError(f'Episode {i} record length differs from saved actions.')
    if total_actions <= 0:
        raise ValueError('No executed actions to audit.')
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(total_actions, min(count, total_actions), replace=False))
    episode = np.searchsorted(ao, indices, side='right') - 1
    timestep = indices - ao[episode]
    observation = oo[episode] + timestep
    if np.any(timestep < 0) or np.any(indices >= ao[episode + 1]):
        raise AssertionError('Sample crossed an action episode boundary.')
    if np.any(observation >= oo[episode + 1] - 1):
        raise AssertionError('Sample included a final, non-actionable observation.')
    return {'action_index': indices, 'episode_record_index': episode,
            'episode_timestep': timestep, 'observation_index': observation}


def _score_kernel(policy, decoder):
    jax, jnp = policy.jax, policy.jnp
    grid = jnp.asarray(list(itertools.product((-1., -.5, 0., .5, 1.), repeat=2)), jnp.float32)
    local = jnp.asarray(list(itertools.product((-1., 0., 1.), repeat=2)), jnp.float32) * .25

    def one(agent, state, goal, native):
        candidates = (jnp.concatenate([native[None], grid], axis=0) if decoder == 'q_grid'
                      else jnp.clip(native[None] + local, -1., 1.))
        # Match Decoder.select_one's candidate vmap and twin-min arithmetic.
        heads = jax.vmap(lambda action: agent.network.select('critic')(state, goal, action))(candidates)
        scores = jnp.min(heads, axis=-1)
        winner = jnp.argmax(scores)
        return {'candidates': candidates, 'critic_heads': heads, 'scores': scores,
                'winner_index': winner, 'recomputed_action': candidates[winner]}

    return jax.jit(lambda agent, states, goals, native: jax.lax.map(
        lambda row: one(agent, *row), (states, goals, native)))


def _decision_metrics(candidates, scores, heads, winner, native_index, near_atol, near_rtol):
    n = len(scores)
    rows = np.arange(n)
    best = scores[rows, winner].astype(np.float64)
    native = scores[:, native_index].astype(np.float64)
    tolerance = near_atol + near_rtol * np.abs(best)
    exact = scores == best[:, None]
    near = np.abs(scores.astype(np.float64) - best[:, None]) <= tolerance[:, None]
    exact_distinct, near_distinct, candidate_distinct = [], [], []
    unique_runner_up_margin = []
    for cs, qs, e, close, maximum in zip(candidates, scores, exact, near, best):
        _, unique_indices = np.unique(cs, axis=0, return_index=True)
        distinct_scores = np.sort(qs[unique_indices].astype(np.float64))
        candidate_distinct.append(len(unique_indices))
        exact_distinct.append(len(np.unique(cs[e], axis=0)))
        near_distinct.append(len(np.unique(cs[close], axis=0)))
        unique_runner_up_margin.append(float(maximum - distinct_scores[-2]) if len(distinct_scores) > 1 else np.nan)
    chosen_heads = heads[rows, winner]
    native_heads = heads[:, native_index]
    return {
        'native_min_q': native, 'selected_min_q': best,
        'selected_minus_native_q': best - native,
        'selected_relative_to_native_absolute_q': (best - native) / (np.abs(native) + 1e-6),
        'near_tie_tolerance': tolerance,
        'exact_max_candidate_count': exact.sum(axis=-1),
        'near_max_candidate_count': near.sum(axis=-1),
        'exact_max_distinct_action_count': np.asarray(exact_distinct),
        'near_max_distinct_action_count': np.asarray(near_distinct),
        'distinct_candidate_count': np.asarray(candidate_distinct),
        'best_minus_distinct_runner_up_q': np.asarray(unique_runner_up_margin),
        'native_is_exact_max': exact[:, native_index],
        'native_is_near_max': near[:, native_index],
        'selected_head_disagreement': np.abs(chosen_heads[:, 0] - chosen_heads[:, 1]),
        'native_head_disagreement': np.abs(native_heads[:, 0] - native_heads[:, 1]),
        'selected_minus_native_head_q': chosen_heads - native_heads,
        'head_argmax_indices': np.argmax(heads, axis=1),
    }


def run(policy, source, output, decoder='q_local', count=256, seed=20261116,
        batch_size=32, near_atol=1e-6, near_rtol=1e-6, action_atol=1e-6):
    """Run against a completed source; the caller owns a new output directory."""
    source, output = Path(source), Path(output)
    if not 1 <= count <= 256 or batch_size < 1:
        raise ValueError('count must be 1..256 and batch_size must be positive.')
    if min(near_atol, near_rtol, action_atol) < 0:
        raise ValueError('Tolerances must be nonnegative.')
    if decoder not in ('q_local', 'q_grid'):
        raise ValueError('Only deterministic Q decoders can be audited.')
    if policy.method not in ('crl', 'gciql') or not policy.record['env'].startswith('pointmaze'):
        raise ValueError('Audit supports CRL/GCIQL PointMaze only.')
    if policy.jax.default_backend() != 'cpu':
        raise ValueError('The original decoder trajectory protocol uses CPU inference.')
    if (output / 'arrays.npz').exists() or (output / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite audit outputs.')
    if read(source / 'status.json')['status'] != 'completed':
        raise ValueError('Source rollout is not completed.')
    protocol = read(source / 'protocol.json')
    if protocol['decoder'] != decoder:
        raise ValueError('Requested decoder differs from source protocol.')
    if (source / 'identity.json').exists():
        identity = read(source / 'identity.json')
        if any('cpu' not in str(device).lower() for device in identity.get('devices', [])):
            raise ValueError('Source identity does not describe CPU devices.')
        saved_checkpoint = identity.get('checkpoint', {}).get('checkpoint_sha256')
        if saved_checkpoint is not None and saved_checkpoint != policy.record.get('checkpoint_sha256'):
            raise ValueError('Source and audit checkpoint hashes differ.')
    source_files = {name: sha256(source / name) for name in
                    ('records.json', 'trajectories.npz', 'protocol.json', 'summary.json', 'status.json')}
    records = read(source / 'records.json')
    with np.load(source / 'trajectories.npz', allow_pickle=False) as z:
        observations, actions = z['observations'], z['actions']
        mapping = _sample_executed(z['observation_offsets'], z['action_offsets'], records,
                                   len(observations), len(actions), count, seed)
        states = np.asarray(observations[mapping['observation_index']], np.float32)
        saved_actions = np.asarray(actions[mapping['action_index']], np.float32)
    goals = np.asarray([records[i].get('policy_goal', records[i]['goal'])
                        for i in mapping['episode_record_index']], np.float32)
    if states.shape[0] != len(goals) or saved_actions.shape != (len(states), 2):
        raise ValueError('Invalid point action or goal dimensions.')
    if not all(np.isfinite(x).all() for x in (states, goals, saved_actions)):
        raise FloatingPointError('Nonfinite saved executed input.')
    # Native T=0 and both Q decoders are key-independent. The fixed key here is
    # deliberate, not a reconstruction of the rollout's stochastic key stream.
    keys = np.zeros((len(states), 2), np.uint32)
    native_actions = policy.actions(states, goals, keys)
    score = _score_kernel(policy, decoder)
    pieces = []
    status(output, 'running', stage='recompute_q_decisions', job=policy.record['id'])
    for begin in range(0, len(states), batch_size):
        end = min(begin + batch_size, len(states))
        part = score(policy.agent, states[begin:end], goals[begin:end], native_actions[begin:end])
        pieces.append({key: np.asarray(value) for key, value in part.items()})
    scored = {key: np.concatenate([part[key] for part in pieces], axis=0) for key in pieces[0]}
    if not all(np.isfinite(x).all() for x in scored.values()):
        raise FloatingPointError('Nonfinite recomputed candidate values.')
    if scored['critic_heads'].shape[-1] != 2:
        raise ValueError('Expected a twin critic.')
    native_index = 4 if decoder == 'q_local' else 0
    if not np.array_equal(scored['candidates'][:, native_index], native_actions):
        raise AssertionError('Native candidate index is wrong.')
    # Independently invoke the decoder implementation used by the rollout.
    # Constructing it does not monkeypatch the policy or execute a transition.
    from .flat_decode import Decoder
    reference_decoder = Decoder(policy, decoder)
    decoder_reference = np.asarray(reference_decoder.select(policy.agent, states, goals, native_actions, keys))
    independent_error = np.max(np.abs(scored['recomputed_action'] - decoder_reference), axis=-1)
    saved_error = np.max(np.abs(scored['recomputed_action'] - saved_actions), axis=-1)
    saved_exact = np.all(scored['recomputed_action'] == saved_actions, axis=-1)
    decision = _decision_metrics(scored['candidates'], scored['scores'], scored['critic_heads'],
                                 scored['winner_index'], native_index, near_atol, near_rtol)
    result_arrays = {**mapping, **scored, **decision, 'states': states, 'goals': goals,
                     'native_action': native_actions, 'saved_action': saved_actions,
                     'decoder_reference_action': decoder_reference,
                     'saved_action_max_absolute_error': saved_error,
                     'saved_action_exact': saved_exact,
                     'independent_decoder_max_absolute_error': independent_error,
                     'task': np.asarray([records[i]['task'] for i in mapping['episode_record_index']]),
                     'episode': np.asarray([records[i]['episode'] for i in mapping['episode_record_index']])}
    exact_distinct = decision['exact_max_distinct_action_count'] > 1
    near_distinct = decision['near_max_distinct_action_count'] > 1
    no_margin_changed = decision['native_is_exact_max'] & np.any(scored['recomputed_action'] != native_actions, axis=-1)
    summary = {
        'job': policy.record['id'], 'method': policy.method, 'env': policy.record['env'],
        'decoder': decoder, 'source': str(source), 'source_file_hashes': source_files,
        'checkpoint_sha256': policy.record.get('checkpoint_sha256'),
        'queries': len(states), 'source_episodes': len(records),
        'represented_episodes': int(len(np.unique(mapping['episode_record_index']))),
        'sampling': {'seed': seed, 'maximum_queries': count,
                     'method': 'Uniform without replacement among all actually executed action indices; sorted after sampling. Observation offsets and action offsets are mapped separately; final states are excluded.'},
        'protocol': {'platform': 'cpu', 'native_temperature': 0., 'native_candidate_index': native_index,
                     'candidate_count': scored['candidates'].shape[1],
                     'tie_break': 'First candidate attaining the maximum, matching JAX argmax.',
                     'near_atol': near_atol, 'near_rtol': near_rtol,
                     'near_definition': 'abs(candidate_minQ-max_minQ) <= near_atol + near_rtol*abs(max_minQ)',
                     'action_match_atol': action_atol, 'action_match_rtol': 0.},
        'ties': {
            'exact_max_multiple_candidate_fraction': float(np.mean(decision['exact_max_candidate_count'] > 1)),
            'near_max_multiple_candidate_fraction': float(np.mean(decision['near_max_candidate_count'] > 1)),
            'exact_max_multiple_distinct_action_fraction': float(np.mean(exact_distinct)),
            'near_max_multiple_distinct_action_fraction': float(np.mean(near_distinct)),
            'duplicate_candidate_present_fraction': float(np.mean(decision['distinct_candidate_count'] < scored['candidates'].shape[1])),
            'native_is_exact_max_fraction': float(np.mean(decision['native_is_exact_max'])),
            'native_is_near_max_fraction': float(np.mean(decision['native_is_near_max'])),
            'action_changes_with_zero_q_margin_fraction': float(np.mean(no_margin_changed)),
            'candidate_zero_selected_fraction': float(np.mean(scored['winner_index'] == 0)),
            'winner_index_counts': {str(i): int(np.sum(scored['winner_index'] == i)) for i in range(scored['candidates'].shape[1])},
            'exact_tie_selected_action_delta_mean': (scored['recomputed_action'][exact_distinct] - native_actions[exact_distinct]).mean(0).tolist() if exact_distinct.any() else None,
            'note': 'Duplicate clipped candidates can tie trivially. Directional tie bias requires different candidate actions with exactly tied scores. Near ties are tolerance-based sensitivity indicators, not exact argmax ties.',
        },
        'q_scores': {name: _stats(decision[name]) for name in
                     ('native_min_q', 'selected_min_q', 'selected_minus_native_q',
                      'selected_relative_to_native_absolute_q', 'best_minus_distinct_runner_up_q',
                      'native_head_disagreement', 'selected_head_disagreement')},
        'head_argmax_disagreement_fraction': float(np.mean(decision['head_argmax_indices'][:, 0] != decision['head_argmax_indices'][:, 1])),
        'selected_minus_native_head_q': [_stats(decision['selected_minus_native_head_q'][:, i]) for i in range(2)],
        'saved_action_check': {'exact_match_fraction': float(np.mean(saved_exact)),
                               'within_tolerance_fraction': float(np.mean(saved_error <= action_atol)),
                               'mismatch_count': int(np.sum(saved_error > action_atol)),
                               'max_absolute_error': _stats(saved_error)},
        'independent_decoder_check': {'within_tolerance_fraction': float(np.mean(independent_error <= action_atol)),
                                      'max_absolute_error': _stats(independent_error)},
        'scope': ['All states are pre-action observations from the selected completed decoder trajectory. These are not the native-policy state distribution.',
                  'Q improvements are frozen-model predictions, not independently established improvements in environment return.',
                  'CRL uses contrastive logits and GCIQL uses Q estimates; cross-method absolute magnitudes are not comparable.',
                  'A mismatch is reported rather than repaired. Source records and trajectories are never changed.',
                  'No environment steps, model updates, or GPU inference are performed.'],
    }
    after_hashes = {name: sha256(source / name) for name in source_files}
    if after_hashes != source_files:
        raise RuntimeError('Source files changed during read-only audit.')
    summary['source_files_unchanged'] = True
    np.savez_compressed(output / 'arrays.npz', **result_arrays)
    write(output / 'summary.json', summary)
    status(output, 'completed', stage='flat_decode_audit', job=policy.record['id'])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decoder', choices=('q_local', 'q_grid'), default='q_local')
    parser.add_argument('--phase', help='Source phase/tag; defaults to pilot_<decoder>_cpu.')
    parser.add_argument('--queries', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--near-atol', type=float, default=1e-6)
    parser.add_argument('--near-rtol', type=float, default=1e-6)
    parser.add_argument('--action-atol', type=float, default=1e-6)
    args = parser.parse_args()
    record = next(r for r in read(args.campaign / 'inventory.json')['selected'] if r['id'] == args.job)
    source = args.campaign / (args.phase or ('pilot_' + args.decoder + '_cpu')) / args.job
    if args.output.resolve() == source.resolve() or source.resolve() in args.output.resolve().parents:
        parser.error('Output must be separate from the source rollout directory.')
    args.output.mkdir(parents=True, exist_ok=False)
    status(args.output, 'running', stage='load_cpu_checkpoint', job=args.job)
    policy = None
    try:
        # Set before importing Policy/JAX, so this standalone CPU audit cannot
        # accidentally initialize a GPU merely because one is available.
        os.environ['JAX_PLATFORMS'] = 'cpu'
        from .adapter import Policy
        policy = Policy(record, platform='cpu')
        write(args.output / 'identity.json', {
            'arguments': vars(args), 'checkpoint': record,
            'devices': [str(x) for x in policy.jax.devices()],
            'audit_source_sha256': sha256(__file__),
            'decoder_source_sha256': sha256(Path(__file__).with_name('flat_decode.py')),
        })
        run(policy, source, args.output, args.decoder, args.queries, args.seed,
            args.batch_size, args.near_atol, args.near_rtol, args.action_atol)
    except BaseException as error:
        status(args.output, 'failed', job=args.job, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if policy is not None:
            policy.env.close()


if __name__ == '__main__':
    main()
