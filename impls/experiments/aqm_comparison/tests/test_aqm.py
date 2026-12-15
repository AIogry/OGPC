import numpy as np
import pytest

from impls.experiments.aqm_comparison.controller import Plan, cutoff, graph_weights
from impls.experiments.aqm_comparison.eval_runner import match_episode
from impls.experiments.aqm_comparison.keypoints import candidate_rank, sample_rows, select_radius
from impls.experiments.aqm_comparison.metric import Kernel, compile_kernel
from impls.experiments.metric_test.scoring import directional_heads


@pytest.fixture(scope='session')
def kernel(tmp_path_factory):
    library = tmp_path_factory.mktemp('aqm') / 'controller.so'
    compile_kernel(library)
    return Kernel(library)


def test_directional_iqe_matches_8095_cached_reduction(kernel):
    rng = np.random.default_rng(21)
    features = rng.normal(size=(9, 2, 512)).astype('f4')
    alpha = np.array([.3, .7])
    expected = directional_heads(features[:, None], features[None, :], alpha).mean(-1)
    actual = kernel.pairwise(features, alpha=alpha)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(kernel.pairwise(features[:3], features[6:], alpha=alpha),
                               expected[:3, 6:], atol=1e-12, rtol=0)
    assert not np.allclose(actual, actual.T)


def test_first_vertex_uses_degree_and_repulsion_uses_directional_min(kernel):
    d = np.full((5, 5), 3.)
    np.fill_diagonal(d, 0.)
    d[2, 0] = d[1, 2] = 1.
    order, energy = kernel.retain(d, 2.)
    assert list(order) == [2, 3, 4]
    assert energy == pytest.approx(6. / (3 + 1e-6))


def test_greedy_requires_strict_bidirectional_connection_and_breaks_ties_by_index(kernel):
    d = np.array([[0., 2., 2., 2., 2.],
                  [3., 0., 3., 7., 7.],
                  [3., 3., 0., 7., 7.],
                  [4., 7., 7., 0., 7.],
                  [9., 7., 7., 7., 0.]])
    order, energy = kernel.retain(d, 2.)
    assert list(order) == [0, 1, 2]
    sub = d[np.ix_(order, order)]
    assert energy == pytest.approx(np.sum(1 / (sub[~np.eye(3, dtype=bool)] + 1e-6)))


def test_count_then_inverse_energy_then_attempt():
    assert candidate_rank([0, 1, 2], 10, 4) < candidate_rank([0, 1], 1, 0)
    assert candidate_rank([0, 1], 1, 4) < candidate_rank([0, 1], 2, 0)
    assert candidate_rank([0, 1], 1, 0) < candidate_rank([0, 1], 1, 4)


def test_uniform_sampler_is_repeatable_and_supports_replacement():
    a = sample_rows(100)
    assert a.shape == (2048, 512)
    assert np.array_equal(a, sample_rows(100))
    assert not np.array_equal(a, sample_rows(100, seed=0))
    counts = np.bincount(a.ravel(), minlength=100)
    assert len(counts) == 100 and np.all(abs(counts - counts.mean()) < .05 * counts.mean())


def test_calibration_preferences_and_ant_lock():
    base = dict(train_bidirectional_iqe_coverage=.8)
    table = [dict(base, R=6., M=360, strong_components=1, train_cell_coverage=.99),
             dict(base, R=8., M=300, strong_components=2, train_cell_coverage=.98),
             dict(base, R=10., M=200, strong_components=1, train_cell_coverage=.88),
             dict(base, R=12., M=125, strong_components=1, train_cell_coverage=.90)]
    assert select_radius('point', table) == 12.
    assert select_radius('ant', table) == 10.


def test_cutoff_eager_numpy_jax_and_jit_mask_parity():
    import jax
    import jax.numpy as jnp
    d = np.array([[0., 4., 7.], [8., 0., 2.], [8., 1., 0.]], dtype='f4')
    with np.errstate(invalid='raise'):
        assert cutoff(d) == 8.
    assert cutoff(jnp.asarray(d), xp=jnp) == 8.
    assert jax.jit(lambda x: cutoff(x, xp=jnp))(d) == 8.
    np.testing.assert_array_equal(graph_weights(d, 7.), [[0., 4., 7.], [np.inf, 0., 2.],
                                                        [np.inf, 1., 0.]])


def test_floyd_warshall_preserves_zero_cost_directed_edges(kernel):
    matrix = [[0., 0., np.inf], [np.inf, 0., 2.], [np.inf, np.inf, 0.]]
    np.testing.assert_array_equal(kernel.shortest_paths(matrix),
                                  [[0., 0., 2.], [np.inf, 0., 2.], [np.inf, np.inf, 0.]])


@pytest.fixture
def distances():
    return np.array([[0., 1., 9., 9.], [1., 0., 2., 9.],
                     [9., 2., 0., 1.], [9., 9., 1., 0.]])


def test_static_uses_shortest_path_scores_goal_and_first_index_disconnection(kernel, distances):
    plan = Plan(distances, kernel.shortest_paths)
    assert plan.delta == 2.
    assert plan.step(np.array([.1, .2, 8., 8.])).index == 1
    assert plan.step(np.array([8., 8., .6, 2.])).index == 2
    decision = plan.step(np.array([8., 8., .6, 1.]))
    assert decision.index == 3 and decision.direct
    decision = plan.step(np.full(4, 7.))
    assert decision.index == 0 and decision.disconnected and not decision.direct
    assert plan.counters['disconnections'] == plan.counters['direct_to_goal'] == 1
    assert plan.counters['timeouts'] == 0


def test_timeout_strict_clock_isolation_prev_preserved_and_fw_recomputed(kernel, distances):
    plan = Plan(distances, kernel.shortest_paths, timeout=True)
    a = np.array([8., .25, 8., 8.])
    b = np.array([8., 8., .5, 8.])
    assert plan.step(a).index == 1
    assert (plan.prev_idx, plan.current_time, plan.time_limit) == (0, 0, .5)
    assert plan.step(b).index == 2
    assert (plan.prev_idx, plan.current_time, plan.time_limit) == (1, 0, 1.)
    for elapsed in (1, 2):
        assert plan.step(b).index == 2
        assert plan.current_time == elapsed and plan.counters['timeouts'] == 0
    decision = plan.step(np.array([8., .1, .1, .2]))
    assert decision.index == 3 and plan.prev_idx == 1 and plan.current_time == 0
    np.testing.assert_array_equal(plan.weights[2], [np.inf, np.inf, 0., np.inf])
    np.testing.assert_array_equal(plan.weights[:, 2], [np.inf, np.inf, 0., np.inf])
    assert np.isposinf(plan.scores[0, -1])
    assert plan.counters['timeouts'] == plan.counters['fw_recomputes'] == 1
    assert plan.counters['vertices_isolated'] == 1
    assert plan.counters['edges_removed'] == 4


def test_pruning_all_inf_tie_never_reselects_an_isolated_start(kernel, distances):
    plan = Plan(distances, kernel.shortest_paths, timeout=True)
    disconnected = np.full(4, 8.)
    assert plan.step(disconnected).index == 0
    plan.current_time = 17
    choice = plan.step(disconnected)
    assert choice.index == 1 and choice.disconnected and plan.isolated[0]
    assert plan.prev_idx == 0


def test_goal_timeout_removes_edge_only_and_resets_when_reselected(kernel, distances):
    plan = Plan(distances, kernel.shortest_paths, timeout=True)
    assert plan.step(np.array([8., 8., .3, 8.])).index == 2
    direct = np.array([8., 8., 8., .4])
    assert plan.step(direct).index == 3 and plan.prev_idx == 2
    assert plan.step(direct).index == 3 and plan.counters['timeouts'] == 0
    assert plan.step(direct).index == 3
    assert plan.counters['goal_timeout_reselect'] == plan.counters['prune_events'] == 1
    assert plan.counters['edges_removed'] == 2 and plan.counters['vertices_isolated'] == 0
    assert plan.prev_idx == 2 and plan.current_time == 0 and plan.time_limit == .8
    assert plan.weights[3, 3] == 0 and np.isposinf(plan.weights[2, 3])
    assert plan.step(direct).index == 3 and plan.counters['timeouts'] == 1


def test_timeout_accepts_no_predecessor(kernel, distances):
    plan = Plan(distances, kernel.shortest_paths, timeout=True)
    goal = np.array([8., 8., 8., 0.])
    plan.step(goal)
    plan.prev_idx = -1
    plan.step(goal)
    plan.step(goal)
    assert plan.counters['goal_timeout_reselect'] == 1
    assert plan.counters['edges_removed'] == 0


def test_pair_verification_requires_bit_exact_state_goal_and_seeds():
    expected = dict(task=1, episode=0, env_seed=1, actor_seed=2,
                    initial_state=[-0., .25], goal=[.1, .2])
    match_episode(expected, expected)
    for changed in (dict(initial_state=[0., .25]), dict(goal=[.1, np.nextafter(.2, 1.)]),
                    dict(actor_seed=3), dict(episode=1)):
        with pytest.raises(ValueError, match='mismatch'):
            match_episode(dict(expected, **changed), expected)
