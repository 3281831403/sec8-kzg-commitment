"""Public contract tests for the KZG polynomial commitment."""

from __future__ import annotations

import pytest

from kzg import (
    add_opening,
    begin_batch,
    commit,
    decode_proof,
    encode_proof,
    open,
    seal_batch,
    setup,
    verify,
)

SEED = bytes(range(32))
GENERATOR = (2232268, 2074866)
SECRET_POINT = (5789393, 3560870)
COEFFS = [1, 2, 3, 4]
COMMITMENT = (3460322, 3074163)
SEVEN = (3557121, 3372649)
OPENING = {"point": 5, "value": 586, "proof": (1746952, 6844363)}
DIGEST = "bd56695cf5e28e000146b71061a550529f100b47e879476f3609e2e6efb04161"


def _srs():
    return setup(SEED, 4)


def test_public_reference_string() -> None:
    srs = _srs()
    assert srs["degree"] == 4
    assert len(srs["powers"]) == 5
    assert srs["powers"][0] == GENERATOR
    assert srs["powers"][1] == SECRET_POINT
    assert setup(SEED, 4) == srs
    assert commit(srs, COEFFS) == COMMITMENT
    with pytest.raises(ValueError):
        setup(b"short", 4)
    with pytest.raises(ValueError):
        setup(SEED, 0)


def test_public_commitment_answers() -> None:
    srs = _srs()
    assert commit(srs, COEFFS) == COMMITMENT
    assert commit(srs, [7]) == SEVEN
    assert commit(srs, [0]) is None
    with pytest.raises(ValueError):
        commit(srs, COEFFS + [5, 6])
    with pytest.raises(ValueError):
        commit(srs, [-1])


def test_public_opening_verifies() -> None:
    srs = _srs()
    opening = open(srs, COEFFS, 5)
    assert opening["value"] == 586
    assert opening["proof"] == OPENING["proof"]
    assert verify(srs, COMMITMENT, [opening]) is True
    assert verify(srs, COMMITMENT, [dict(opening, value=587)]) is False
    assert verify(srs, COMMITMENT, [dict(opening, point=6)]) is False


def test_public_batch_ceremony() -> None:
    srs = _srs()
    state = begin_batch(srs, COMMITMENT, COEFFS)
    assert state["phase"] == "opened"
    state = add_opening(state, 5)
    state = add_opening(state, 9)
    assert [item["point"] for item in state["openings"]] == [5, 9]
    state = seal_batch(state)
    assert state["phase"] == "sealed"
    assert state["digest"] == DIGEST
    assert verify(state["srs"], state["commitment"], state["openings"]) is True
    with pytest.raises(ValueError):
        add_opening(state, 5)
    assert state["openings"][1]["value"] == 3178


def test_public_canonical_point_text() -> None:
    srs = _srs()
    proof = open(srs, COEFFS, 5)["proof"]
    assert encode_proof(proof) == "kzg1 031aa808"
    assert decode_proof("kzg1 031aa808") == proof
    for bad in (
        "kzg1 031AA808",
        "kzg1 031aa80",
        "kzg1 031aa808 ",
        "bls1 031aa808",
        "kzg1 041aa808",
    ):
        with pytest.raises(ValueError):
            decode_proof(bad)
    with pytest.raises(ValueError):
        encode_proof(None)