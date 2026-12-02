"""Small numerical summaries shared by graph construction and diagnostics."""
import numpy as np

def statistics(values):
    x = np.asarray(values, np.float64).reshape(-1); good = np.isfinite(x); y = x[good]
    return {'n': len(x), 'finite': int(good.sum()), 'mean': float(y.mean()) if len(y) else None,
            'quantiles': dict(zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'],
                                 map(float, np.quantile(y, [0, .05, .25, .5, .75, .95, 1])))) if len(y) else {}}
