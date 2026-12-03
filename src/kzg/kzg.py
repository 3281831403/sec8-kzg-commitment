"""KZG polynomial commitments on a small pairing friendly curve.

The structured reference string is a sequence of powers of one field element
multiplied by the curve generator; commitments are curve points and the opening
proof is the quotient polynomial evaluated at the same secret.  Verification
uses the reduced Tate pairing of the toy curve: the identity checks that the
difference between the commitment and the claimed value pairs with the
generator exactly as the proof pairs with the shifted reference point.
"""

from __future__ import annotations

import hashlib
import re

_P = 8389027
_R = 2097257
_GX = 2232268
_GY = 2074866
_G = (_GX, _GY)
_X_HEX = 2 * ((_P.bit_length() + 7) // 8)
_POINT_TEXT = re.compile(r"^kzg1 (02|03)([0-9a-f]{%d})\Z" % _X_HEX)
_MAX_DEGREE = 8

# --- field arithmetic -------------------------------------------------------

def _f2_add(left, right):
    return ((left[0] + right[0]) % _P, (left[1] + right[1]) % _P)


def _f2_sub(left, right):
    return ((left[0] - right[0]) % _P, (left[1] - right[1]) % _P)


def _f2_mul(left, right):
    a, b = left
    c, d = right
    return ((a * c - b * d) % _P, (a * d + b * c) % _P)


def _f2_sqr(value):
    return _f2_mul(value, value)


def _f2_inv(value):
    norm = (value[0] * value[0] + value[1] * value[1]) % _P
    inverse = pow(norm, -1, _P)
    return (value[0] * inverse % _P, (-value[1]) * inverse % _P)


def _f2_pow(value, exponent):
    result = (1, 0)
    base = value
    while exponent:
        if exponent & 1:
            result = _f2_mul(result, base)
        base = _f2_sqr(base)
        exponent >>= 1
    return result


# --- base curve arithmetic in Fp -------------------------------------------

def _on_curve(point):
    if not isinstance(point, tuple) or len(point) != 2:
        return False
    x, y = point
    if type(x) is not int or type(y) is not int:
        return False
    if not (0 <= x < _P and 0 <= y < _P):
        return False
    return (y * y - x * x * x - x) % _P == 0


def _g1_double(point):
    if point is None:
        return None
    x, y = point
    if y == 0:
        return None
    slope = (3 * x * x + 1) % _P * pow(2 * y, -1, _P) % _P
    x3 = (slope * slope - 2 * x) % _P
    return (x3, (slope * (x - x3) - y) % _P)


def _g1_add(left, right):
    if left is None:
        return right
    if right is None:
        return left
    if left[0] == right[0]:
        if (left[1] + right[1]) % _P == 0:
            return None
        return _g1_double(left)
    slope = (right[1] - left[1]) * pow(right[0] - left[0], -1, _P) % _P
    x3 = (slope * slope - left[0] - right[0]) % _P
    return (x3, (slope * (left[0] - x3) - left[1]) % _P)


def _g1_mul(scalar, point):
    result = None
    addend = point
    while scalar:
        if scalar & 1:
            result = _g1_add(result, addend)
        addend = _g1_double(addend)
        scalar >>= 1
    return result


def _g1_neg(point):
    if point is None:
        return None
    return (point[0], (-point[1]) % _P)


def _g1_sub(left, right):
    return _g1_add(left, _g1_neg(right))


def _to_f2(point):
    if point is None:
        return None
    return ((point[0], 0), (point[1], 0))


def _f2_zero(value):
    return value[0] == 0 and value[1] == 0


def _e_add(left, right):
    if left is None:
        return right
    if right is None:
        return left
    x1, y1 = left
    x2, y2 = right
    if x1 == x2:
        if _f2_zero(_f2_add(y1, y2)):
            return None
        slope = _f2_mul(
            _f2_add(_f2_mul((3, 0), _f2_sqr(x1)), (1, 0)),
            _f2_inv(_f2_mul((2, 0), y1)),
        )
    else:
        slope = _f2_mul(_f2_sub(y2, y1), _f2_inv(_f2_sub(x2, x1)))
    x3 = _f2_sub(_f2_sub(_f2_sqr(slope), x1), x2)
    y3 = _f2_sub(_f2_mul(slope, _f2_sub(x1, x3)), y1)
    return (x3, y3)


def _e_double(point):
    x1, y1 = point
    slope = _f2_mul(
        _f2_add(_f2_mul((3, 0), _f2_sqr(x1)), (1, 0)),
        _f2_inv(_f2_mul((2, 0), y1)),
    )
    x3 = _f2_sub(_f2_sqr(slope), _f2_mul((2, 0), x1))
    y3 = _f2_sub(_f2_mul(slope, _f2_sub(x1, x3)), y1)
    return (x3, y3)


def _distort(point):
    x, y = point
    return ((-x) % _P, 0), (0, y)


# --- Miller loop and final exponentiation ----------------------------------

def _tangent(point, target):
    x1, y1 = point
    xq, yq = target
    slope = _f2_mul(
        _f2_add(_f2_mul((3, 0), _f2_sqr(x1)), (1, 0)),
        _f2_inv(_f2_mul((2, 0), y1)),
    )
    line = _f2_sub(_f2_sub(yq, y1), _f2_mul(slope, _f2_sub(xq, x1)))
    x3 = _f2_sub(_f2_sqr(slope), _f2_mul((2, 0), x1))
    vertical = _f2_sub(xq, x3)
    y3 = _f2_sub(_f2_mul(slope, _f2_sub(x1, x3)), y1)
    return line, vertical, (x3, y3)


def _chord(point, other, target):
    x1, y1 = point
    x2, y2 = other
    xq, yq = target
    slope = _f2_mul(_f2_sub(y2, y1), _f2_inv(_f2_sub(x2, x1)))
    line = _f2_sub(_f2_sub(yq, y1), _f2_mul(slope, _f2_sub(xq, x1)))
    x3 = _f2_sub(_f2_sub(_f2_sqr(slope), x1), x2)
    vertical = _f2_sub(xq, x3)
    y3 = _f2_sub(_f2_mul(slope, _f2_sub(x1, x3)), y1)
    return line, vertical, (x3, y3)


def _miller(point, target):
    numerator = (1, 0)
    denominator = (1, 0)
    current = _to_f2(point)
    anchor = _to_f2(point)
    for bit in bin(_R)[3:]:
        if current is None:
            break
        line, vertical, current = _tangent(current, target)
        numerator = _f2_mul(_f2_sqr(numerator), line)
        denominator = _f2_mul(_f2_sqr(denominator), vertical)
        if bit == "1":
            if _f2_zero(_f2_sub(current[0], anchor[0])) and _f2_zero(
                _f2_add(current[1], anchor[1])
            ):
                numerator = _f2_mul(numerator, _f2_sub(target[0], current[0]))
                current = None
                break
            line, vertical, current = _chord(current, anchor, target)
            numerator = _f2_mul(numerator, line)
            denominator = _f2_mul(denominator, vertical)
    return _f2_mul(numerator, _f2_inv(denominator))


def _pairing(left, right):
    # Pairing with the identity point is the identity of the target group.
    if left is None or right is None:
        return (1, 0)
    value = _miller(left, _distort(right))
    return _f2_pow(value, (_P * _P - 1) // _R)




# --- public API -------------------------------------------------------------

def _check_srs(srs):
    if not isinstance(srs, dict):
        raise ValueError("invalid reference string")
    powers = srs.get("powers")
    degree = srs.get("degree")
    if type(degree) is not int or not (1 <= degree <= _MAX_DEGREE):
        raise ValueError("invalid reference string")
    if not isinstance(powers, (list, tuple)) or len(powers) != degree + 1:
        raise ValueError("invalid reference string")
    for point in powers:
        if not _on_curve(point):
            raise ValueError("invalid reference string")
        if _g1_mul(_R, point) is not None:
            raise ValueError("invalid reference string")
    if powers[0] != _G:
        raise ValueError("invalid reference string")
    return srs


def _check_coeffs(coeffs, limit):
    if not isinstance(coeffs, (list, tuple)) or not (1 <= len(coeffs) <= limit):
        raise ValueError("invalid polynomial")
    values = []
    for coefficient in coeffs:
        if type(coefficient) is not int or not (0 <= coefficient < _R):
            raise ValueError("invalid polynomial")
        values.append(coefficient)
    return values


def _evaluate(coeffs, point):
    value = 0
    for coefficient in reversed(coeffs):
        value = (value * point + coefficient) % _R
    return value


def setup(seed, degree):
    """Derive a structured reference string for polynomials up to a degree."""
    if not isinstance(seed, (bytes, bytearray)) or len(seed) != 32:
        raise ValueError("invalid seed")
    if type(degree) is not int or not (1 <= degree <= _MAX_DEGREE):
        raise ValueError("invalid degree")
    secret = int.from_bytes(hashlib.sha256(b"kzg-secret|" + bytes(seed)).digest(), "big") % _R
    if secret == 0:
        raise ValueError("invalid seed")
    powers = []
    current = _G
    for _ in range(degree + 1):
        powers.append(current)
        current = _g1_mul(secret, current)
    return {"degree": degree, "powers": powers}


def commit(srs, coeffs):
    """Commit to a polynomial as a single curve point."""
    _check_srs(srs)
    values = _check_coeffs(coeffs, srs["degree"] + 1)
    result = None
    # Coefficients are stored low degree first (c0, c1, ...); SRS powers
    # are P_i = secret^i * G in the same order, so commit = sum c_i * P_i.
    for coefficient, power in zip(values, srs["powers"]):
        if coefficient:
            result = _g1_add(result, _g1_mul(coefficient, power))
    return result


def _quotient(coeffs, point):
    # Synthetic division of p(x) by (x - point).  coeffs are low degree
    # first; the recurrence walks from the leading coefficient down:
    #   q_{k-1} = c_k + point * q_k,  with q_degree = 0.
    degree = len(coeffs) - 1
    quotient = [0] * degree
    carry = 0
    for index in range(degree, 0, -1):
        carry = (coeffs[index] + point * carry) % _R
        quotient[index - 1] = carry
    return quotient


def open(srs, coeffs, point):
    """Produce the evaluation at a point and the quotient proof."""
    _check_srs(srs)
    values = _check_coeffs(coeffs, srs["degree"] + 1)
    if type(point) is not int or not (0 <= point < _R):
        raise ValueError("invalid point")
    value = _evaluate(values, point)
    quotient = _quotient(values, point)
    proof = None
    for index, coefficient in enumerate(quotient):
        if coefficient:
            proof = _g1_add(proof, _g1_mul(coefficient, srs["powers"][index]))
    return {"point": point, "value": value, "proof": proof}


def _check_point(value, label):
    if not _on_curve(value):
        raise ValueError(label)
    if value is not None and _g1_mul(_R, value) is not None:
        raise ValueError(label)
    return value


def verify(srs, commitment, openings):
    """Verify one or more openings of the same commitment.

    For every opening the KZG identity is checked as a full pairing
    equality:

        e(C - v*G, G) == e(pi, powers[1] - z*G)

    where C is the commitment, v = p(z), pi commits to the quotient
    q(x) = (p(x) - v)/(x - z), and powers[1] = secret * G.  Each opening
    is compared independently; any single mismatch makes the batch False.
    """
    _check_srs(srs)
    if commitment is None:
        raise ValueError("invalid commitment")
    _check_point(commitment, "invalid commitment")
    if not isinstance(openings, (list, tuple)) or len(openings) == 0:
        raise ValueError("invalid openings")
    generator = _G
    for opening in openings:
        if not isinstance(opening, dict):
            raise ValueError("invalid openings")
        point = opening.get("point")
        value = opening.get("value")
        proof = opening.get("proof")
        if type(point) is not int or not (0 <= point < _R):
            raise ValueError("invalid openings")
        if type(value) is not int or not (0 <= value < _R):
            raise ValueError("invalid openings")
        _check_point(proof, "invalid openings")
        # Left side: C - v*G.  The minus sign is essential.
        left = _g1_sub(commitment, _g1_mul(value, generator))
        # Right side first argument is the proof pi; second argument is the
        # shifted SRS point P_1 - z*G (never the bare generator).
        shifted = _g1_sub(srs["powers"][1], _g1_mul(point, generator))
        if _pairing(left, generator) != _pairing(proof, shifted):
            return False
    return True


def begin_batch(srs, commitment, coeffs):
    """Stage 1: open a batch of openings for one committed polynomial."""
    _check_srs(srs)
    if commitment is None:
        raise ValueError("invalid commitment")
    _check_point(commitment, "invalid commitment")
    values = _check_coeffs(coeffs, srs["degree"] + 1)
    expected = commit(srs, values)
    if expected != commitment:
        raise ValueError("commitment mismatch")
    return {
        "phase": "opened",
        "srs": srs,
        "commitment": commitment,
        "coeffs": values,
        "openings": [],
    }


def add_opening(state, point):
    """Stage 2: append one evaluation opening."""
    if not isinstance(state, dict) or state.get("phase") != "opened":
        raise ValueError("bad phase")
    if type(point) is not int or not (0 <= point < _R):
        raise ValueError("invalid point")
    openings = state.get("openings")
    if not isinstance(openings, list):
        raise ValueError("bad phase")
    if any(item.get("point") == point for item in openings):
        raise ValueError("duplicate point")
    srs = state.get("srs")
    coeffs = state.get("coeffs")
    if srs is None or coeffs is None:
        raise ValueError("bad session")
    opening = open(srs, coeffs, point)
    advanced = dict(state)
    advanced["openings"] = openings + [opening]
    return advanced


def seal_batch(state):
    """Stage 3: freeze the batch and prefer a deterministic digest."""
    if not isinstance(state, dict) or state.get("phase") != "opened":
        raise ValueError("bad phase")
    openings = state.get("openings")
    if not isinstance(openings, list) or not openings:
        raise ValueError("empty batch")
    commitment = state.get("commitment")
    if commitment is None:
        raise ValueError("bad session")
    sealed = dict(state)
    sealed["phase"] = "sealed"
    sealed["digest"] = hashlib.sha256(
        b"kzg-batch|" + str(commitment).encode() + b"|" + str(len(openings)).encode()
    ).hexdigest()
    return sealed


def encode_proof(point):
    """Render a subgroup point as fixed width canonical text."""
    if not _on_curve(point) or point is None:
        raise ValueError("invalid point")
    if _g1_mul(_R, point) is not None:
        raise ValueError("invalid point")
    x, y = point
    prefix = "02" if y % 2 == 0 else "03"
    # Fixed-width lowercase hex x field, left-padded with zeroes.
    return "kzg1 %s%0*x" % (prefix, _X_HEX, x)


def decode_proof(text):
    """Parse canonical point text and recover the y coordinate."""
    if not isinstance(text, str):
        raise ValueError("invalid point")
    match = _POINT_TEXT.match(text)
    if match is None:
        raise ValueError("invalid point")
    x = int(match.group(2), 16)
    if not (0 <= x < _P):
        raise ValueError("invalid point")
    square = (x * x * x + x) % _P
    y = pow(square, (_P + 1) // 4, _P)
    if y * y % _P != square:
        raise ValueError("invalid point")
    if y % 2 != int(match.group(1)) - 2:
        y = _P - y
    point = (x, y)
    if _g1_mul(_R, point) is not None:
        raise ValueError("invalid point")
    return point
