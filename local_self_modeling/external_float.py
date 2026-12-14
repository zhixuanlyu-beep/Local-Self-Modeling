"""Binary64 arithmetic shared by the small pinned external-study reductions."""

from fractions import Fraction
from functools import cache
from math import ulp


@cache
def binary64_fma():
    try:
        from math import fma
    except ImportError:  # Pinned CPython 3.12 on Linux, before math.fma.
        from ctypes import CDLL, c_double

        try:
            fma = CDLL(None).fma
        except AttributeError as exc:
            raise RuntimeError("external replay requires binary64 libm fma") from exc
        fma.argtypes = [c_double] * 3
        fma.restype = c_double
    return fma


def fused_dot(left, right):
    """Sequential fused dot product, as in the archived four-outcome KL sum."""
    fma = binary64_fma()
    total = 0.0
    for x, y in zip(left, right, strict=True):
        total = fma(x, y, total)
    return total


def vote_power(probability, count):
    """Replay the registered multicell game's small integer powers.

    Scalar libm and vector pow disagree by one ulp near a midpoint. This
    affects a tied last probe even though every choice gives the same sign.
    An exact rational power, rounded nearest/even with four guard bits and
    then to binary64, reproduces every reference term on the two physical
    fixtures (counts 0..6). This is not a general emulation of vector pow.
    The two rounding errors sum to at most 17/32 of a binary64 ulp.
    """
    exact = Fraction(float(probability)) ** count
    quantum = Fraction(ulp(float(exact))) / 16
    return float(round(exact / quantum) * quantum)
