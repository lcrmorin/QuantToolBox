"""Run the library-interoperability page in reading order and save its checks."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import textwrap
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--render-plots", action="store_true")
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(f"Refusing to overwrite an existing report: {args.report}")
    page = ROOT / "docs/library_interoperability.md"
    source = page.read_text()
    blocks = re.findall(r"```python\s*\n(.*?)```", source, re.S)
    code = "\n\n".join(textwrap.dedent(block) for block in blocks)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qtb-interop-mpl"))
    sys.path.insert(0, str(ROOT / "src"))
    if args.render_plots:
        figures = re.findall(r"!\[[^\]]*\]\((assets/examples/[^)]+\.png)\)", source)
        if len(figures) != code.count("plt.show()"):
            raise ValueError("Every displayed plot must have one documented image")
        for figure in figures:
            target = ROOT / "docs" / figure
            target.parent.mkdir(parents=True, exist_ok=True)
            code = code.replace(
                "plt.show()",
                f"plt.gcf().savefig({str(target)!r}, dpi=160); plt.close('all')",
                1,
            )
    else:
        code = code.replace("plt.show()", "plt.gcf().canvas.draw(); plt.close('all')")
    namespace = {"__name__": "__main__"}
    stdout, stderr = io.StringIO(), io.StringIO()
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "page": str(page.relative_to(ROOT)),
        "page_sha256": hashlib.sha256(page.read_bytes()).hexdigest(),
        "python": sys.version,
        "python_blocks": len(blocks),
        "rendered_plots": args.render_plots,
        "dependencies": {
            name: version(name)
            for name in ("numpy", "scipy", "pandas", "statsmodels", "scikit-learn", "matplotlib")
        },
    }
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            exec(compile(code, str(page), "exec"), namespace)
            report["status"] = "passed"
        except Exception:
            report["status"] = "failed"
            traceback.print_exc()
    report["checks"] = namespace.get("checks", {})
    report["stdout"], report["stderr"] = stdout.getvalue(), stderr.getvalue()
    report["package_sources"] = {}
    for relative in (
        "econometrics/var.py",
        "stats/distributions.py",
        "stats/moments.py",
        "maths/simulation.py",
        "stats/regression/lasso.py",
    ):
        path = ROOT / "src/quanttoolbox" / relative
        report["package_sources"][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["toolbox_source_directory"] = str(ROOT / "src")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {page.relative_to(ROOT)} ({len(blocks)} Python blocks)")
    if report["status"] != "passed":
        print(report["stderr"], file=sys.stderr)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
