"""The dependency pins: pyproject.toml's ranges, requirements-lock.txt's exact versions and the CI that installs them."""

import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
LOCK = {canonicalize_name(name): version for name, version in
        (line.split("==") for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
         if line and not line.startswith("#"))}
DECLARED = [Requirement(r) for r in PROJECT["dependencies"]
            + [r for extra in PROJECT["optional-dependencies"].values() for r in extra]
            if canonicalize_name(Requirement(r).name) != "swarmprov"]


def test_every_dependency_stops_below_an_untested_release():
    assert [str(r) for r in DECLARED if not any(s.operator == "<" for s in r.specifier)] == []


def test_the_lock_pins_every_dependency_inside_its_range():
    assert [str(r) for r in DECLARED if canonicalize_name(r.name) not in LOCK] == []
    assert [f"{r} (locked {LOCK[canonicalize_name(r.name)]})" for r in DECLARED
            if LOCK[canonicalize_name(r.name)] not in r.specifier] == []


def test_ci_tests_the_oldest_python_the_project_allows_and_installs_the_lock():
    jobs = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]
    pythons = [m["python"] for m in jobs["test"]["strategy"]["matrix"]["include"]]
    floor = min(v for v in pythons if v in SpecifierSet(PROJECT["requires-python"]))
    assert floor == PROJECT["requires-python"].removeprefix(">=") and pythons == sorted(pythons)
    installs = [s["run"] for job in ("test", "reproduce") for s in jobs[job]["steps"] if "pip install" in s.get("run", "")]
    assert installs and all("-c requirements-lock.txt" in run for run in installs)
