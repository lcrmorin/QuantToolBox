"""Check release contents and import an installed wheel outside the checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_contents(wheel: Path, sdist: Path) -> int:
    """Require every source module and typing marker in both distributions."""
    sources = sorted((ROOT / "src" / "quanttoolbox").rglob("*.py"))
    sources.append(ROOT / "src" / "quanttoolbox" / "py.typed")
    with zipfile.ZipFile(wheel) as binary, tarfile.open(sdist) as source:
        members = {m.name.split("/", 1)[1]: m for m in source.getmembers() if "/" in m.name}
        for path in sources:
            relative = path.relative_to(ROOT / "src").as_posix()
            if binary.read(relative) != path.read_bytes():
                raise RuntimeError(f"Wheel content differs: {relative}")
            entry = source.extractfile(members["src/" + relative])
            if entry is None or entry.read() != path.read_bytes():
                raise RuntimeError(f"Source distribution content differs: {relative}")
    return len(sources) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    wheels, sdists = list(args.dist_dir.glob("*.whl")), list(args.dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit("Use a directory containing exactly one wheel and one source distribution")
    wheel, sdist = wheels[0].resolve(), sdists[0].resolve()
    count = check_contents(wheel, sdist)
    with tempfile.TemporaryDirectory(prefix="quanttoolbox-installed-") as temporary:
        directory = Path(temporary)
        environment = directory / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        executable = environment / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        # A nested venv inherits the base interpreter, not its parent's installed
        # dependencies. Add dependency directories, never checkout/src paths.
        purelib = subprocess.check_output(
            [str(executable), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
        dependencies = [str(Path(p).resolve()) for p in sys.path if Path(p).name == "site-packages"]
        (Path(purelib) / "candidate_dependencies.pth").write_text("\n".join(dependencies) + "\n")
        subprocess.run(
            [str(executable), "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)],
            cwd=directory,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        probe = r"""
import importlib, json, pkgutil, sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import quanttoolbox
path = Path(quanttoolbox.__file__).resolve()
assert Path(sys.prefix).resolve() in path.parents, path
assert (path.parent / "py.typed").is_file()
modules = sorted(m.name for m in pkgutil.walk_packages(quanttoolbox.__path__, "quanttoolbox."))
for name in modules:
    importlib.import_module(name)
from quanttoolbox.bond.pricing import bond_price
assert np.isclose(bond_price(1, [105], 0.05, compounding="annual"), 100)
from quanttoolbox.stats.distributions import bates_cdf
from quanttoolbox.stats.regression.lasso import elastic_net_fit
from quanttoolbox.stats.regression.ridge import ridge
from quanttoolbox.optim.quadprog import ReusableQP
from quanttoolbox.svm.svm import svm_regression
from quanttoolbox.mixtures.gaussian_mixture import gaussian_mixture_fit
from quanttoolbox.spline.spline import fit_smoothing_spline, evaluate_spline
assert np.isclose(bates_cdf(0.5, 50), 0.5)
x = np.array([[1., 1.], [2., 2.], [3., 3.]])
y = np.array([1., 2., 3.])
assert np.all(np.isfinite(ridge(y, x, 0.)[0]))
assert np.all(np.isfinite(elastic_net_fit(y, x, 0.2, 0.5).beta))
qp = ReusableQP(np.eye(2))
assert np.all(np.isfinite(qp.solve(np.ones(2))))
assert np.isfinite(svm_regression(np.arange(5.), np.arange(5.)[:, None]).beta).all()
assert gaussian_mixture_fit(np.r_[np.zeros(10), np.ones(10)]).converged
knots = np.linspace(0, 4, 8)
assert np.allclose(evaluate_spline(fit_smoothing_spline(knots, 2 * knots, p=0.5), knots), 2 * knots)
from quanttoolbox.portfolio.carbon import maximum_ci_reduction
from quanttoolbox.portfolio.tracking_error import portfolio_constraint_diagnostics
from quanttoolbox.sustainable_finance.carbon import reduction_rate_for_budget
from quanttoolbox.sustainable_finance.appraisal import project_appraisal
from quanttoolbox.sustainable_finance.ecology import chao2_bias_corrected
from quanttoolbox.sustainable_finance.atmosphere import integrated_radiative_forcing
from quanttoolbox.credit.vasicek import finite_default_pmf, conditional_transition_probabilities
from quanttoolbox.credit.markov_chain import group_migration
assert maximum_ci_reduction([0.5, 0.5], [0, 10]).reduction == 1
assert portfolio_constraint_diagnostics([0.5, 0.5], lb=0, ub=1).success
assert reduction_rate_for_budget(2020, 2030, 750, 100, discrete=True) > 0
assert project_appraisal([100, 0], [0, 110], 0.03).irr_status == "unique"
assert np.isclose(chao2_bias_corrected([1, 1, 2, 0], 3), 10/3)
assert integrated_radiative_forcing(10, 2, [1], [np.inf]) == 20
assert np.isclose(finite_default_pmf(10, 0.1, 0.5).sum(), 1)
assert np.allclose(conditional_transition_probabilities(np.eye(2), 0, 0), np.eye(2))
assert np.isclose(group_migration([[-1, 1], [0, 0]], [1], [0], 1).item(), 1-np.exp(-1))
Path(sys.argv[1]).write_text(json.dumps({"version": version("quanttoolbox"), "module_path": str(path),
                  "imported_modules": len(modules), "smoke_checks": "passed"}))
"""
        receipt = directory / "probe.json"
        output = subprocess.check_output(
            [str(executable), "-I", "-c", probe, str(receipt)], cwd=directory, text=True
        )
        result = json.loads(receipt.read_text())
        result["probe_stdout"] = output.strip()
    if args.expected_version and result["version"] != args.expected_version:
        raise RuntimeError(f"Expected version {args.expected_version}, got {result['version']}")
    result.update(
        source_files_verified=count,
        wheel=wheel.name,
        wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
        sdist=sdist.name,
        sdist_sha256=hashlib.sha256(sdist.read_bytes()).hexdigest(),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
