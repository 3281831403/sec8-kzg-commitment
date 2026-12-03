"""Independent design-contract tests for the six review constraints.

Written from the review brief (not copied from any prior run): every
constraint in the task statement gets explicit boundary / adversarial
coverage, plus randomized end-to-end property checks over degrees 1..8.
"""

from __future__ import annotations

import copy
import random
import re

import pytest

from kzg import (
    add_opening,
    begin_batch,
    commit,
    decode_proof,
    encode_proof,
    open as kzg_open,
    seal_batch,
    setup,
    verify,
)
import kzg.kzg as k

SEED = bytes(range(32))
GENERATOR = (2232268, 2074866)
SECRET_POINT = (5789393, 3560870)
COEFFS = [1, 2, 3, 4]
COMMITMENT = (3460322, 3074163)
SEVEN = (3557121, 3372649)
GOLDEN_PROOF = (1746952, 6844363)
GOLDEN_TEXT = "kzg1 031aa808"
DIGEST = "bd56695cf5e28e000146b71061a550529f100b47e879476f3609e2e6efb04161"
FIXED_TEXT_RE = re.compile(r"^kzg1 (02|03)[0-9a-f]{6}\Z")


@pytest.fixture(scope="module")
def srs4():
    return setup(SEED, 4)


def direct_eval(coeffs, z):
    return sum(c * pow(z, i, k._R) for i, c in enumerate(coeffs)) % k._R


def correct_quotient(coeffs, z):
    """Reference synthetic division by (x - z), low-degree-first coeffs."""
    degree = len(coeffs) - 1
    q = [0] * degree
    carry = 0
    for index in range(degree, 0, -1):
        carry = (coeffs[index] + z * carry) % k._R
        q[index - 1] = carry
    return q


def manual_proof(srs, coeffs, z):
    q = correct_quotient(coeffs, z)
    proof = None
    for i, c in enumerate(q):
        if c:
            proof = k._g1_add(proof, k._g1_mul(c, srs["powers"][i]))
    return q, proof


# ======================================================================
# Constraint 1: seed-determined reference string
# ======================================================================
class TestConstraint1ReferenceString:
    def test_golden_shape_first_term_generator_and_secret_point(self, srs4):
        assert srs4["degree"] == 4
        assert len(srs4["powers"]) == 5  # degree + 1
        assert srs4["powers"][0] == GENERATOR
        assert srs4["powers"][1] == SECRET_POINT

    def test_srs_is_powers_of_secret_times_generator(self, srs4):
        secret = int.from_bytes(
            __import__("hashlib").sha256(b"kzg-secret|" + SEED).digest(), "big"
        ) % k._R
        assert secret != 0
        point = GENERATOR
        for i in range(5):
            assert srs4["powers"][i] == point
            point = k._g1_mul(secret, point)

    def test_same_input_same_srs(self):
        assert setup(SEED, 4) == setup(SEED, 4)
        assert setup(bytearray(SEED), 4) == setup(SEED, 4)

    def test_different_seed_changes_srs(self):
        other_seed = bytes((i * 7 + 1) % 256 for i in range(32))
        assert setup(other_seed, 4) != setup(SEED, 4)

    @pytest.mark.parametrize("degree", range(1, 9))
    def test_degree_one_to_eight_well_formed(self, degree):
        srs = setup(SEED, degree)
        assert srs["degree"] == degree
        assert len(srs["powers"]) == degree + 1
        assert srs["powers"][0] == GENERATOR
        for point in srs["powers"]:
            assert k._on_curve(point)
            assert k._g1_mul(k._R, point) is None  # in the R-order subgroup

    @pytest.mark.parametrize("bad_degree", [0, 9, 100, -1, -8, 4.0, 4.5, True, False, "4", None])
    def test_degree_out_of_range_or_wrong_type_rejected(self, bad_degree):
        with pytest.raises(ValueError):
            setup(SEED, bad_degree)

    @pytest.mark.parametrize(
        "bad_seed",
        [b"short", b"", bytes(31), bytes(33), b"x" * 31, b"x" * 33, "a" * 32, None, 32],
    )
    def test_seed_length_or_type_rejected(self, bad_seed):
        with pytest.raises(ValueError):
            setup(bad_seed, 4)

    def test_tampered_srs_is_rejected_by_consumers(self, srs4):
        bad_first = copy.deepcopy(srs4)
        bad_first["powers"][0] = SECRET_POINT
        with pytest.raises(ValueError):
            commit(bad_first, COEFFS)
        with pytest.raises(ValueError):
            verify(bad_first, COMMITMENT, [kzg_open(srs4, COEFFS, 5)])

        truncated = copy.deepcopy(srs4)
        truncated["powers"] = truncated["powers"][:4]
        with pytest.raises(ValueError):
            commit(truncated, COEFFS)

        off_curve = copy.deepcopy(srs4)
        off_curve["powers"][1] = (1, 2)
        with pytest.raises(ValueError):
            commit(off_curve, COEFFS)

        wrong_subgroup = copy.deepcopy(srs4)
        wrong_subgroup["powers"][1] = (0, 0)  # order-2 point, R odd -> not in R subgroup
        with pytest.raises(ValueError):
            commit(wrong_subgroup, COEFFS)


# ======================================================================
# Constraint 2: ordered commitments
# ======================================================================
class TestConstraint2Commitment:
    def test_golden_commitment(self, srs4):
        assert commit(srs4, COEFFS) == COMMITMENT

    def test_commitment_is_in_order_coeff_times_matching_power(self, srs4):
        manual = None
        for c, power in zip(COEFFS, srs4["powers"]):
            if c:
                manual = k._g1_add(manual, k._g1_mul(c, power))
        assert commit(srs4, COEFFS) == manual

    def test_single_coefficient_matches_golden_seven(self, srs4):
        assert commit(srs4, [7]) == SEVEN
        assert commit(srs4, [7]) == k._g1_mul(7, GENERATOR)

    def test_zero_polynomial_commits_to_zero_point(self, srs4):
        assert commit(srs4, [0]) is None
        assert commit(srs4, [0, 0, 0, 0]) is None
        assert commit(srs4, [0]) == commit(srs4, [0, 0])

    def test_commitment_unique_and_deterministic(self, srs4):
        assert commit(srs4, COEFFS) == commit(srs4, list(COEFFS))
        assert commit(srs4, COEFFS) == commit(srs4, COEFFS)

    def test_commit_does_not_mutate_coefficients(self, srs4):
        coeffs = list(COEFFS)
        snapshot = copy.deepcopy(coeffs)
        commit(srs4, coeffs)
        assert coeffs == snapshot

    @pytest.mark.parametrize(
        "bad",
        [
            [],
            [-1],
            [k._R],
            [k._R + 1],
            [-k._R],
            [1.0],
            [True],
            [False],
            ["1"],
            [None],
            COEFFS + [5, 6],          # 6 coeffs > degree+1=5 for the degree-4 SRS
        ],
    )
    def test_coefficient_domain_and_length_rejected(self, srs4, bad):
        with pytest.raises(ValueError):
            commit(srs4, bad)

    def test_degree_cap_follows_srs_degree(self):
        srs1 = setup(SEED, 1)
        assert commit(srs1, [1, 2]) == k._g1_add(k._G, k._g1_mul(2, srs1["powers"][1]))
        with pytest.raises(ValueError):
            commit(srs1, [1, 2, 3])
        srs8 = setup(SEED, 8)
        assert commit(srs8, [1] * 9) is not None
        with pytest.raises(ValueError):
            commit(srs8, [1] * 10)

    @pytest.mark.parametrize("degree", range(1, 9))
    def test_random_commitments_are_deterministic_and_ordered(self, degree):
        rng = random.Random(1000 + degree)
        srs = setup(SEED, degree)
        for _ in range(5):
            count = rng.randint(1, degree + 1)
            coeffs = [rng.randrange(k._R) for _ in range(count)]
            assert commit(srs, coeffs) == commit(srs, list(coeffs))
            manual = None
            for c, power in zip(coeffs, srs["powers"]):
                if c:
                    manual = k._g1_add(manual, k._g1_mul(c, power))
            assert commit(srs, coeffs) == manual


# ======================================================================
# Constraint 3: opening = evaluation + synthetic-division quotient proof
# ======================================================================
class TestConstraint3Opening:
    def test_golden_evaluation_and_proof(self, srs4):
        opening = kzg_open(srs4, COEFFS, 5)
        assert opening["point"] == 5
        assert opening["value"] == 586
        assert opening["proof"] == GOLDEN_PROOF

    def test_second_golden_point(self, srs4):
        assert kzg_open(srs4, COEFFS, 9)["value"] == 3178

    def test_evaluation_advances_high_to_low(self):
        assert k._evaluate(COEFFS, 5) == direct_eval(COEFFS, 5) == 586
        # Explicit Horner trace for [1,2,3,4] at 5: 4 -> 23 -> 117 -> 586.
        trace = []
        value = 0
        for coefficient in reversed(COEFFS):
            value = (value * 5 + coefficient) % k._R
            trace.append(value)
        assert trace == [4, 23, 117, 586]

    def test_quotient_is_synthetic_division_degree_one_lower(self, srs4):
        q = correct_quotient(COEFFS, 5)
        assert q == [117, 23, 4]
        assert len(q) == len(COEFFS) - 1
        assert q[-1] == COEFFS[-1]
        _, proof = manual_proof(srs4, COEFFS, 5)
        assert kzg_open(srs4, COEFFS, 5)["proof"] == proof

        # (p(x) - p(5)) == (x - 5) * q(x) coefficient-wise over F_R
        value = 586
        for i, c in enumerate(COEFFS):
            lhs = (c - (value if i == 0 else 0)) % k._R
            rhs = ((q[i - 1] if i >= 1 else 0) - 5 * (q[i] if i < len(q) else 0)) % k._R
            assert lhs == rhs

    def test_opening_deterministic_and_independent_of_caller_list(self, srs4):
        coeffs = list(COEFFS)
        first = kzg_open(srs4, coeffs, 5)
        snapshot = copy.deepcopy(coeffs)
        second = kzg_open(srs4, coeffs, 5)
        assert first == second
        assert coeffs == snapshot

    @pytest.mark.parametrize("bad_point", [-1, k._R, k._R + 1, 5.0, True, "5", None])
    def test_bad_point_rejected(self, srs4, bad_point):
        with pytest.raises(ValueError):
            kzg_open(srs4, COEFFS, bad_point)

    def test_overlong_coeffs_rejected_at_open(self, srs4):
        with pytest.raises(ValueError):
            kzg_open(srs4, COEFFS + [1, 2], 5)

    @pytest.mark.parametrize("degree", range(1, 9))
    def test_random_openings_match_math_and_verify(self, degree):
        rng = random.Random(2000 + degree)
        srs = setup(SEED, degree)
        for _ in range(6):
            count = rng.randint(2, degree + 1)
            coeffs = [rng.randrange(0, 10 ** 6) for _ in range(count)]
            z = rng.randrange(0, 10 ** 6)
            opening = kzg_open(srs, coeffs, z)
            assert opening["value"] == direct_eval(coeffs, z)
            q = correct_quotient(coeffs, z)
            assert len(q) == len(coeffs) - 1
            assert q[-1] == coeffs[-1]
            assert opening["proof"] == manual_proof(srs, coeffs, z)[1]
            assert verify(srs, commit(srs, coeffs), [opening]) is True
            # repeat determinism
            assert kzg_open(srs, coeffs, z) == opening


# ======================================================================
# Constraint 4: per-opening bilateral pairing verification
# ======================================================================
class TestConstraint4PairingVerification:
    def test_golden_opening_and_two_opening_batch(self, srs4):
        op5 = kzg_open(srs4, COEFFS, 5)
        op9 = kzg_open(srs4, COEFFS, 9)
        assert verify(srs4, COMMITMENT, [op5]) is True
        assert verify(srs4, COMMITMENT, (op5, op9)) is True  # tuple accepted

    @pytest.mark.parametrize(
        "tamper",
        [
            lambda o: dict(o, value=587),
            lambda o: dict(o, value=585),
            lambda o: dict(o, value=0),
            lambda o: dict(o, point=6),
            lambda o: dict(o, point=4),
            lambda o: dict(o, point=0),
        ],
    )
    def test_value_and_point_tampering_judged_false(self, srs4, tamper):
        opening = kzg_open(srs4, COEFFS, 5)
        assert verify(srs4, COMMITMENT, [tamper(opening)]) is False

    def test_proof_substitution_and_point_addition_judged_false(self, srs4):
        op5 = kzg_open(srs4, COEFFS, 5)
        op9 = kzg_open(srs4, COEFFS, 9)
        assert verify(srs4, COMMITMENT, [dict(op5, proof=op9["proof"])]) is False
        assert verify(
            srs4, COMMITMENT, [dict(op5, proof=k._g1_add(op5["proof"], GENERATOR))]
        ) is False
        assert verify(srs4, COMMITMENT, [dict(op5, proof=k._g1_neg(op5["proof"]))]) is False

    def test_wrong_commitment_judged_false(self, srs4):
        opening = kzg_open(srs4, COEFFS, 5)
        assert verify(srs4, k._g1_add(COMMITMENT, GENERATOR), [opening]) is False
        assert verify(srs4, k._g1_sub(COMMITMENT, GENERATOR), [opening]) is False

    def test_every_opening_checked_separately_and_one_bad_fails_all(self, srs4):
        points = [0, 1, 2, 3, 5, 7, 9, 11]
        openings = [kzg_open(srs4, COEFFS, z) for z in points]
        assert verify(srs4, COMMITMENT, openings) is True
        for index in range(len(openings)):
            tampered = [dict(o) for o in openings]
            tampered[index] = dict(tampered[index], value=tampered[index]["value"] + 1)
            assert verify(srs4, COMMITMENT, tampered) is False, f"tamper at {index} missed"

    def test_exact_equation_and_the_three_named_wrong_forms(self, srs4):
        op = kzg_open(srs4, COEFFS, 5)
        z, v, pi = op["point"], op["value"], op["proof"]
        left = k._g1_sub(COMMITMENT, k._g1_mul(v, GENERATOR))
        shifted = k._g1_sub(srs4["powers"][1], k._g1_mul(z, GENERATOR))
        # The mandated equation itself holds on both sides in full.
        assert k._pairing(left, GENERATOR) == k._pairing(pi, shifted)
        # 1) only one side / wrong sign on the left (C + vG)
        wrong_left = k._g1_add(COMMITMENT, k._g1_mul(v, GENERATOR))
        assert k._pairing(wrong_left, GENERATOR) != k._pairing(pi, shifted)
        # 2) sign reversed on the shifted reference point (P1 + zG)
        wrong_shift = k._g1_add(srs4["powers"][1], k._g1_mul(z, GENERATOR))
        assert k._pairing(left, GENERATOR) != k._pairing(pi, wrong_shift)
        # 3) right side replaced by proof pairing with bare generator
        assert k._pairing(left, GENERATOR) != k._pairing(pi, GENERATOR)

    @pytest.mark.parametrize(
        "bad_openings",
        [[], (), "not-a-list", [("not", "dict")], [{}], [{"point": 5, "value": 586}],
         [{"point": 5, "value": 586, "proof": None}],
         [{"point": 5, "value": 586, "proof": (1, 2)}],
         [{"point": -1, "value": 586, "proof": GOLDEN_PROOF}],
         [{"point": 5, "value": k._R, "proof": GOLDEN_PROOF}]],
    )
    def test_malformed_openings_raise_value_error(self, srs4, bad_openings):
        with pytest.raises(ValueError):
            verify(srs4, COMMITMENT, bad_openings)

    def test_proof_outside_r_subgroup_rejected(self, srs4):
        op = kzg_open(srs4, COEFFS, 5)
        bad = dict(op, proof=(0, 0))  # order-2 point fails R-subgroup check
        with pytest.raises(ValueError):
            verify(srs4, COMMITMENT, [bad])

    def test_commitment_validation(self, srs4):
        op = kzg_open(srs4, COEFFS, 5)
        with pytest.raises(ValueError):
            verify(srs4, None, [op])
        with pytest.raises(ValueError):
            verify(srs4, (1, 2), [op])

    def test_verify_does_not_mutate_inputs(self, srs4):
        openings = [kzg_open(srs4, COEFFS, 5), kzg_open(srs4, COEFFS, 9)]
        snapshot = copy.deepcopy(openings)
        assert verify(srs4, COMMITMENT, openings) is True
        assert openings == snapshot

    def test_batch_of_more_than_eight_openings_verifies(self, srs4):
        openings = [kzg_open(srs4, COEFFS, z) for z in range(25)]
        assert verify(srs4, COMMITMENT, openings) is True


# ======================================================================
# Constraint 5: four-stage batch ceremony state machine
# ======================================================================
class TestConstraint5BatchCeremony:
    def test_full_ceremony_golden_digest_and_verification(self, srs4):
        state = begin_batch(srs4, COMMITMENT, COEFFS)
        assert state["phase"] == "opened"
        state = add_opening(state, 5)
        state = add_opening(state, 9)
        assert [item["point"] for item in state["openings"]] == [5, 9]
        assert state["openings"][1]["value"] == 3178
        sealed = seal_batch(state)
        assert sealed["phase"] == "sealed"
        assert sealed["digest"] == DIGEST
        assert verify(sealed["srs"], sealed["commitment"], sealed["openings"]) is True

    def test_begin_confirmes_commitment_matches_coefficients(self, srs4):
        with pytest.raises(ValueError, match="commitment mismatch"):
            begin_batch(srs4, COMMITMENT, [1, 2, 3, 5])
        with pytest.raises(ValueError, match="commitment mismatch"):
            begin_batch(srs4, k._g1_add(COMMITMENT, GENERATOR), COEFFS)
        with pytest.raises(ValueError):
            begin_batch(srs4, None, COEFFS)
        with pytest.raises(ValueError):
            begin_batch(srs4, (1, 2), COEFFS)
        with pytest.raises(ValueError):
            begin_batch(srs4, COMMITMENT, [-1])

    def test_empty_batch_cannot_be_sealed(self, srs4):
        state = begin_batch(srs4, COMMITMENT, COEFFS)
        snapshot = copy.deepcopy(state)
        with pytest.raises(ValueError, match="empty batch"):
            seal_batch(state)
        assert state == snapshot
        assert state["phase"] == "opened"
        assert "digest" not in state

    def test_duplicate_points_rejected(self, srs4):
        state = add_opening(begin_batch(srs4, COMMITMENT, COEFFS), 5)
        snapshot = copy.deepcopy(state)
        with pytest.raises(ValueError, match="duplicate point"):
            add_opening(state, 5)
        assert state == snapshot  # failed join leaves session untouched

        state2 = add_opening(state, 9)
        with pytest.raises(ValueError, match="duplicate point"):
            add_opening(state2, 9)
        # a repeated point that only differs in nothing else is still rejected
        with pytest.raises(ValueError):
            add_opening(state2, 5)

    @pytest.mark.parametrize("bad_point", [-1, k._R, 1.0, True, "5"])
    def test_add_opening_validates_point(self, srs4, bad_point):
        state = begin_batch(srs4, COMMITMENT, COEFFS)
        with pytest.raises(ValueError):
            add_opening(state, bad_point)
        assert state["openings"] == []

    def test_calls_outside_phase_rejected(self, srs4):
        opened = begin_batch(srs4, COMMITMENT, COEFFS)
        sealed = seal_batch(add_opening(add_opening(opened, 5), 9))
        assert sealed["phase"] == "sealed"
        with pytest.raises(ValueError, match="bad phase"):
            add_opening(sealed, 10)
        with pytest.raises(ValueError, match="bad phase"):
            seal_batch(sealed)
        for bad in ({}, None, ["not", "a", "state"], {"phase": "sealed"},
                    {"phase": "opened"}, {"phase": "opened", "openings": []},
                    {"phase": "opened", "openings": [{"point": 1}]}):
            with pytest.raises(ValueError):
                add_opening(bad, 5)
            with pytest.raises(ValueError):
                seal_batch(bad)

    def test_session_is_not_mutated_and_ceremony_is_deterministic(self, srs4):
        base = begin_batch(srs4, COMMITMENT, COEFFS)
        base_snap = copy.deepcopy(base)
        after_first = add_opening(base, 5)
        assert base == base_snap
        assert base["openings"] == []
        assert len(after_first["openings"]) == 1

        after_second = add_opening(after_first, 9)
        snap = copy.deepcopy(after_second)
        sealed = seal_batch(after_second)
        assert after_second == snap
        assert after_second["phase"] == "opened"
        assert "digest" not in after_second
        assert sealed["phase"] == "sealed"
        assert sealed["digest"] == DIGEST
        # sealing did not mutate the opened session's openings list
        assert len(after_second["openings"]) == 2

        def ceremony():
            t = begin_batch(srs4, COMMITMENT, COEFFS)
            t = add_opening(t, 5)
            t = add_opening(t, 9)
            return seal_batch(t)

        assert ceremony() == ceremony()

    def test_long_batch_ceremony(self, srs4):
        state = begin_batch(srs4, COMMITMENT, COEFFS)
        for z in range(25):
            state = add_opening(state, z)
        sealed = seal_batch(state)
        assert len(sealed["openings"]) == 25
        assert verify(sealed["srs"], sealed["commitment"], sealed["openings"]) is True
        with pytest.raises(ValueError):  # duplicate of z=0, still opened input
            add_opening(state, 0)
        with pytest.raises(ValueError):  # sealed phase guard first
            add_opening(sealed, 100)


# ======================================================================
# Constraint 6: fixed-width lowercase canonical point text
# ======================================================================
class TestConstraint6PointText:
    def test_golden_text_and_roundtrip(self, srs4):
        proof = kzg_open(srs4, COEFFS, 5)["proof"]
        assert encode_proof(proof) == GOLDEN_TEXT
        assert decode_proof(GOLDEN_TEXT) == GOLDEN_PROOF
        assert FIXED_TEXT_RE.fullmatch(encode_proof(proof))

    def test_all_srs_points_use_exact_six_digit_field(self, srs4):
        for point in srs4["powers"]:
            text = encode_proof(point)
            assert FIXED_TEXT_RE.fullmatch(text)
            body = text.removeprefix("kzg1 ")
            assert len(body) == 8
            assert body[:2] in ("02", "03")
            assert len(body[2:]) == 6 and body[2:] == body[2:].lower()
            assert decode_proof(text) == point

    def test_left_zero_padding_for_small_x(self, srs4):
        small = srs4["powers"][2]
        assert small == (796486, 1943764)  # x = 0xc2746, only five hex digits
        assert encode_proof(small) == "kzg1 020c2746"
        assert decode_proof("kzg1 020c2746") == small
        # The unpadded short write must be rejected on format grounds even
        # though a lax parser would recover the same field element.
        with pytest.raises(ValueError):
            decode_proof("kzg1 02c2746")

    @pytest.mark.parametrize(
        "bad",
        [
            "kzg1 031AA808",        # uppercase hex
            "kzg1 031Aa808",        # mixed case
            "kzg1 031aa80",         # five hex digits (short write)
            "kzg1 02c2746",         # short form of a real small-x SRS point
            "kzg1 031aa",           # too short
            "kzg1 03",              # no x field
            "kzg1 ",                # no token
            "kzg1",                 # no separator/token
            "",
            "kzg1 031aa808 ",       # trailing space
            "kzg1 031aa808\n",      # trailing newline
            "kzg1 031aa808\t",      # trailing tab
            "kzg1 031aa808x",       # trailing char
            "bls1 031aa808",        # illegal prefix
            "KZG1 031aa808",        # uppercase prefix
            "kzg 031aa808",         # wrong prefix token
            " kzg1 031aa808",       # leading space
            "kzg1 041aa808",        # illegal parity prefix
            "kzg1 001aa808",
            "kzg1 011aa808",
            "kzg1 051aa808",
            "kzg1 991aa808",
            "kzg1 03ffffff",        # x = 2^24-1 >= P (out of field range)
            "kzg1 038001a3",        # x == P (out of field range)
            "kzg1 02000001",        # width-valid x=1 but x^3+x=2 is a non-residue
            "kzg1 038001a2",        # x=P-1 is on curve but outside the R subgroup
        ],
    )
    def test_decode_rejects_canonical_violations(self, bad):
        with pytest.raises(ValueError):
            decode_proof(bad)

    def test_decode_rejects_non_string(self):
        for bad in [b"kzg1 031aa808", None, 123, ["kzg1 031aa808"]]:
            with pytest.raises(ValueError):
                decode_proof(bad)

    def test_decode_rejects_off_curve_and_wrong_subgroup(self):
        # x = 1 with the parity that makes y invalid: curve y^2 = x^3+x = 2;
        # 2 is a non-residue for this p? The decoder's sqrt check must reject
        # whatever string does not yield a curve point.
        # (0,0) decodes to the order-2 point, which fails the R-subgroup check.
        with pytest.raises(ValueError):
            decode_proof("kzg1 02000000")

    def test_encode_rejects_invalid_points(self):
        with pytest.raises(ValueError):
            encode_proof(None)
        with pytest.raises(ValueError):
            encode_proof((1, 2))
        with pytest.raises(ValueError):
            encode_proof((0, 0))  # not in R subgroup
        with pytest.raises(ValueError):
            encode_proof("(1,2)")

    @pytest.mark.parametrize("degree", range(1, 9))
    def test_random_encode_decode_roundtrip_and_determinism(self, degree):
        rng = random.Random(3000 + degree)
        srs = setup(SEED, degree)
        for _ in range(5):
            count = rng.randint(2, degree + 1)
            coeffs = [rng.randrange(1, 10 ** 6) for _ in range(count)]
            z = rng.randrange(0, 10 ** 6)
            proof = kzg_open(srs, coeffs, z)["proof"]
            text = encode_proof(proof)
            assert FIXED_TEXT_RE.fullmatch(text)
            assert encode_proof(proof) == text  # deterministic
            assert decode_proof(text) == proof
            # decoding again from the decoded point yields the same text
            assert encode_proof(decode_proof(text)) == text

    def test_roundtrip_every_srs_point(self, srs4):
        for point in srs4["powers"]:
            assert decode_proof(encode_proof(point)) == point
