"""The release gate must reject stale or incomplete distribution contents."""

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "artifact_gate", Path(__file__).resolve().parents[1] / "scripts/check_installed_artifact.py"
)
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


@pytest.mark.parametrize("stale", [None, "wheel", "sdist"])
def test_distribution_contents_match_the_candidate(tmp_path, monkeypatch, stale):
    package = tmp_path / "src/quanttoolbox"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Candidate package."""\n')
    (package / "py.typed").write_text("")
    wheel, sdist = tmp_path / "candidate.whl", tmp_path / "candidate.tar.gz"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in package.iterdir():
            data = b"stale\n" if stale == "wheel" and path.suffix == ".py" else path.read_bytes()
            archive.writestr("quanttoolbox/" + path.name, data)
    with tarfile.open(sdist, "w:gz") as archive:
        for path in package.iterdir():
            data = b"stale\n" if stale == "sdist" and path.suffix == ".py" else path.read_bytes()
            info = tarfile.TarInfo("candidate/src/quanttoolbox/" + path.name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    if stale:
        with pytest.raises(RuntimeError, match="content differs"):
            gate.check_contents(wheel, sdist)
    else:
        assert gate.check_contents(wheel, sdist) == 1
