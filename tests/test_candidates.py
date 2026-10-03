import numpy as np

from helpers.candidates import Candidate, select_candidates


def _candidate(index: int, fingerprint: str | None = None) -> Candidate:
    return Candidate(
        identifier=f"candidate_{index:03d}",
        fingerprint=fingerprint or f"policy_{index:03d}",
        weight=np.array([index / 99, 1 - index / 99]),
        act=lambda observation: np.zeros(1),
    )


def test_candidate_limit_is_even_and_keeps_endpoints():
    selected = select_candidates([_candidate(index) for index in range(100)], limit=50)
    assert len(selected) == 50
    assert selected[0].identifier == "candidate_000"
    assert selected[-1].identifier == "candidate_099"


def test_candidate_deduplication_precedes_limit():
    candidates = [_candidate(0, "same"), _candidate(1, "same"), _candidate(2)]
    selected = select_candidates(candidates, limit=50)
    assert [candidate.identifier for candidate in selected] == ["candidate_000", "candidate_002"]
