"""Supply chain and scheduling pipelines with simulated annealing only, results in a temp dir."""

from pathlib import Path

import yaml

from common.results import load_result
from domains.scheduling.run import run as run_scheduling
from domains.supply_chain.run import run as run_supply_chain

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("domain", "n_vars", "penalties", "seeds", "num_reads", "stats", "formulation_check", "runtime_s", "package_versions")


def _cfg(name: str, tmp_path: Path) -> dict:
    return yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text()) | {"solvers": ["sa"], "results_dir": str(tmp_path)}


def test_supply_chain_sa(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    (s,) = run_supply_chain(_cfg("supply_chain", tmp_path))
    assert s["best"]["objective"] == 18.0
    rec = load_result(s["path"])
    assert rec["domain"] == "supply_chain" and all(k in rec for k in KEYS)


def test_scheduling_sa(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    (s,) = run_scheduling(_cfg("scheduling", tmp_path))
    assert s["best"]["imbalance_sq"] == 0 and s["best"]["makespan"] == 7
    rec = load_result(s["path"])
    assert rec["domain"] == "scheduling" and all(k in rec for k in KEYS)
