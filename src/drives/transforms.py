"""Clarke and Park transforms (amplitude invariant convention).

abc to alpha/beta to dq, with theta the electrical rotor angle and the d axis
aligned with the rotor flux. Amplitude invariant means a balanced set of
peak amplitude I gives i_alpha and i_d/i_q of peak amplitude I.
"""
import numpy as np


def clarke(ia, ib, ic):
    """abc to alpha-beta (amplitude invariant, 2/3 scaling)."""
    alpha = (2.0 / 3.0) * (ia - 0.5 * ib - 0.5 * ic)
    beta = (2.0 / 3.0) * (np.sqrt(3) / 2.0) * (ib - ic)
    return alpha, beta


def inv_clarke(alpha, beta):
    """alpha-beta to abc, assuming zero sequence is zero."""
    a = alpha
    b = -0.5 * alpha + (np.sqrt(3) / 2.0) * beta
    c = -0.5 * alpha - (np.sqrt(3) / 2.0) * beta
    return a, b, c


def park(alpha, beta, theta):
    """alpha-beta to dq at electrical angle theta (rad)."""
    c, s = np.cos(theta), np.sin(theta)
    d = c * alpha + s * beta
    q = -s * alpha + c * beta
    return d, q


def inv_park(d, q, theta):
    """dq to alpha-beta at electrical angle theta (rad)."""
    c, s = np.cos(theta), np.sin(theta)
    alpha = c * d - s * q
    beta = s * d + c * q
    return alpha, beta


def abc_to_dq(ia, ib, ic, theta):
    return park(*clarke(ia, ib, ic), theta)


def dq_to_abc(d, q, theta):
    return inv_clarke(*inv_park(d, q, theta))
