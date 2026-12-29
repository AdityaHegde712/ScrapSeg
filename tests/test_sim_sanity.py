"""The five frozen sanity tests from PLAN.md."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

from sim_scenarios import COPPER, simulate_and_score, two_belt_result
from scrapseg.mock import MockPiece
from scrapseg.sim.scorer import ScoreSummary


def counts(summary: ScoreSummary) -> dict[str, int]:
    return {
        "recovered": summary.recovered,
        "missed": summary.missed,
        "passed": summary.passed,
        "lost": summary.lost,
    }


def digest(hash_seed: str) -> str:
    script: Path = Path(__file__).resolve().parent / "sim_scenarios.py"
    done = subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def test_1_isolated_copper_on_time_is_recovered() -> None:
    assert counts(simulate_and_score([COPPER])) == dict(recovered=1, missed=0, passed=0, lost=0)


def test_2_delayed_perfect_prediction_is_missed() -> None:
    summary = simulate_and_score([COPPER], duration_ns=700_000_000)
    assert counts(summary) == dict(recovered=0, missed=1, passed=0, lost=0)


def test_3_steel_inside_the_pulse_lowers_purity() -> None:
    # The steel sits beside the copper, inside nozzle 54's 1296 to 1320 px.
    steel = MockPiece("st1", "steel", 1302.0, 1318.0, 300.0, 0)
    assert simulate_and_score([COPPER]).purity == 1.0
    both = simulate_and_score([COPPER, steel])
    assert (both.recovered, both.lost, both.purity) == (1, 1, 0.5)


def test_4_split_track_counts_the_piece_once() -> None:
    summary = simulate_and_score([replace(COPPER, split=True)])
    assert counts(summary) == dict(recovered=1, missed=0, passed=0, lost=0)


def test_5_same_seed_gives_identical_logs_across_processes() -> None:
    logged = {r["event"] for r in two_belt_result().log.records()}
    assert logged == {
        "admission",
        "job_start",
        "job_finish",
        "commit",
        "command_rejected",
        "pulse",
    }
    first = digest(hash_seed="0")
    assert len(first) == 64
    assert first == digest(hash_seed="1")
