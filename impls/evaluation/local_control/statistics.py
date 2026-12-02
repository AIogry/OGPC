"""Frozen two-look decisions for Ant local-policy reliability prefixes."""
from functools import lru_cache

from scipy.stats import beta, binom


def alpha_per_look(config):
    return config['familywise_alpha'] / (config['primary_range_claims'] *
                                        config['positive_looks_per_shell'])


@lru_cache(maxsize=None)
def lower_bound(k, n, alpha):
    """Single-sided exact Clopper–Pearson lower confidence limit."""
    if not 0 <= k <= n:
        raise ValueError(f'Invalid binomial count {k}/{n}')
    return float(beta.ppf(alpha, k, n - k + 1)) if k else 0.0


@lru_cache(maxsize=None)
def descriptive_interval(k, n):
    """Ordinary two-sided 95% interval for the raw per-shell proportions."""
    if not n:
        return [None, None]
    return [lower_bound(k, n, 0.025),
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def _look(k, n, fixed_n, alpha):
    if not 0 <= k <= n <= fixed_n:
        raise ValueError(f'Invalid look {k}/{n}, expected at most {fixed_n}')
    return dict(successes=k, n=n, fixed_n=fixed_n, rate=k / n if n else None,
                corrected_lower=lower_bound(k, n, alpha) if n else None,
                descriptive_interval_95=descriptive_interval(k, n))


def decide_shell(config, *, active, first, supplemented=False, second=None):
    """Evaluate one shell of the active prefixes, with an optional cumulative look.

    Incomplete geometry support is recorded with the actual denominator and
    cannot pass a planned fixed-size look. A first-look pass survives a
    second look triggered for the other threshold.
    """
    alpha = alpha_per_look(config)
    primary = _look(*first, config['confirm_cases_per_shell'], alpha)
    outcomes, eligible = {}, []
    active = sorted(active)
    for threshold in active:
        if threshold not in config['thresholds']:
            raise ValueError(f'Unregistered threshold {threshold}')
        key = str(threshold)
        evidence = dict(look=1, lower=primary['corrected_lower'])
        if primary['n'] != primary['fixed_n']:
            outcomes[key] = dict(status='stopped', reason='insufficient_geometry', **evidence)
        elif primary['corrected_lower'] >= threshold:
            outcomes[key] = dict(status='passed', reason='confirmed', **evidence)
        elif primary['rate'] < threshold:
            outcomes[key] = dict(status='stopped', reason='first_estimate_below_threshold', **evidence)
        elif supplemented:
            outcomes[key] = dict(status='stopped', reason='supplement_already_used', **evidence)
        else:
            eligible.append(threshold)
            outcomes[key] = dict(status='needs_second', reason='estimate_qualifies_lower_does_not',
                                 **evidence)
    looks = [primary]
    if second is not None:
        if not eligible:
            raise ValueError('Second look was not triggered by an active threshold')
        refined = _look(*second, config['borderline_total_cases'], alpha)
        if (refined['n'] < primary['n'] or refined['successes'] < primary['successes']
            or refined['n'] - refined['successes'] < primary['n'] - primary['successes']):
            raise ValueError('Second look must include all first-look outcomes')
        looks.append(refined)
        for threshold in eligible:
            evidence = dict(look=2, lower=refined['corrected_lower'])
            if refined['n'] != refined['fixed_n']:
                status, reason = 'stopped', 'insufficient_geometry'
            elif refined['corrected_lower'] >= threshold:
                status, reason = 'passed', 'confirmed'
            else:
                status, reason = 'stopped', 'second_lower_below_threshold'
            outcomes[str(threshold)] = dict(status=status, reason=reason, **evidence)
    pending = bool(eligible and second is None)
    return dict(needs_second=pending, used_supplement=bool(supplemented or second is not None),
                passed=None if pending else [t for t in active if outcomes[str(t)]['status'] == 'passed'],
                looks=looks, thresholds=outcomes)


def statistical_regression(config):
    """Check the numerical examples in the frozen protocol before scoring."""
    alpha = alpha_per_look(config)
    first = [lower_bound(k, 1024, alpha) for k in (1024, 1023, 1022)]
    second = [lower_bound(k, 6000, alpha) for k in (5964, 5963)]
    power = float(binom.cdf(36, 6000, 0.005))
    if ([round(100 * x, 3) for x in first] != [99.292, 99.063, 98.866] or
        not second[0] >= 0.99 > second[1] or not 0.87 < power < 0.89):
        raise ValueError('Clopper–Pearson regression disagrees with frozen protocol')
    a = decide_shell(config, active=[.95, .99], first=(1022, 1024))
    b = decide_shell(config, active=[.95, .99], first=(1022, 1024), second=(5963, 6000))
    c = decide_shell(config, active=[.95, .99], first=(1022, 1024), second=(5964, 6000))
    d = decide_shell(config, active=[.95, .99], first=(1022, 1024), supplemented=True)
    e = decide_shell(config, active=[.95, .99], first=(1023, 1023))
    if not (a['needs_second'] and b['passed'] == [.95] and c['passed'] == [.95, .99]
            and d['passed'] == [.95] and e['passed'] == []):
        raise ValueError('Adaptive shell decision regression failed')
    return dict(alpha_per_look=alpha, first_1024_bounds=first, second_6000_bounds=second,
                second_look_power_at_99_5_percent=power, passed=True)
