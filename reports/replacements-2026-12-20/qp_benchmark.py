"""Engineering check of fixed-structure QP reuse; not a scientific experiment."""
from pathlib import Path
import hashlib
from importlib.metadata import version
import json
from time import perf_counter
import sys

import cvxpy as cp
import numpy as np

from quanttoolbox.optim.quadprog import ReusableQP, solve_qp
import quanttoolbox.optim.quadprog as implementation

report_path = Path(__file__).with_name('qp-benchmark.json')
source_path = Path(implementation.__file__)
source_before = hashlib.sha256(source_path.read_bytes()).hexdigest()
rng = np.random.default_rng(20261220)
rows = []
for n in (10, 50, 100):
    m = rng.normal(size=(n, n))
    q = m.T @ m / n + .5 * np.eye(n)
    center = np.full(n, 1 / n)
    objectives = [q @ center + rng.normal(scale=.04, size=n) for _ in range(10)]
    options = dict(a_eq=np.ones((1, n)), b_eq=np.ones(1),
                   c_ineq=np.linspace(.2, 1.8, n)[None, :], d_ineq=np.array([1.1]),
                   lb=np.zeros(n), ub=np.full(n, min(1., 4 / n)))
    start = perf_counter()
    reusable = ReusableQP(q, **options)
    construction = perf_counter() - start
    start = perf_counter()
    reusable.solve(objectives[0])
    first_solve = perf_counter() - start
    gaps, violations = [], []
    for r in objectives:
        x = cp.Variable(n)
        problem = cp.Problem(cp.Minimize(.5 * cp.quad_form(x, q) - r @ x),
            [options['a_eq'] @ x == options['b_eq'], options['c_ineq'] @ x <= options['d_ineq'],
             x >= options['lb'], x <= options['ub']])
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
        assert problem.status == 'optimal'
        for candidate in (solve_qp(q, r, **options), reusable.solve(r)):
            gap = abs(.5 * candidate @ q @ candidate - r @ candidate - problem.value)
            violation = max(float(np.max(abs(options['a_eq'] @ candidate - options['b_eq']))),
                float(np.max(options['c_ineq'] @ candidate - options['d_ineq'])),
                float(np.max(options['lb'] - candidate)), float(np.max(candidate - options['ub'])), 0.)
            assert gap < 2e-7 and violation < 1e-7
            gaps.append(gap)
            violations.append(violation)
    timings = {}
    for label, fn in [('one_off', lambda r: solve_qp(q, r, **options)),
                      ('reusable_cold', lambda r: reusable.solve(r, warm_start=False)),
                      ('reusable_warm', reusable.solve)]:
        [fn(r) for r in objectives]
        samples = []
        for _ in range(5):
            start = perf_counter()
            [fn(r) for r in objectives]
            samples.append(perf_counter() - start)
        timings[label] = {'seconds': samples, 'median_seconds': float(np.median(samples))}
    rows.append({'assets': n, 'objectives_per_batch': len(objectives),
                 'construction_seconds': construction, 'first_solve_seconds': first_solve,
                 'max_objective_gap_to_clarabel': float(max(gaps)),
                 'max_constraint_violation': float(max(violations)),
                 'batch_timings': timings,
                 'warm_speedup': timings['one_off']['median_seconds'] / timings['reusable_warm']['median_seconds']})
source_after = hashlib.sha256(source_path.read_bytes()).hexdigest()
assert source_before == source_after
report = {'python': sys.version, 'source': str(source_path), 'source_sha256': source_after,
          'dependencies': {name: version(name) for name in ('numpy', 'scipy', 'cvxpy', 'osqp', 'clarabel')},
          'seed': 20261220, 'repetitions': 5,
          'caveat': 'Local engineering timing while other package work may be active; no CI speed threshold. Construction and first solve separately reported, excluded from steady-state batch timing.',
          'rows': rows}
report_path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'report': str(report_path), 'speedups': [row['warm_speedup'] for row in rows],
                  'objective_gap': max(row['max_objective_gap_to_clarabel'] for row in rows),
                  'violation': max(row['max_constraint_violation'] for row in rows)}, indent=2))
