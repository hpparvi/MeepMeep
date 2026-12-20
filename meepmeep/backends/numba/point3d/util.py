#  MeepMeep: fast orbit calculations for exoplanet modelling
#  Copyright (C) 2022-2026 Hannu Parviainen
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Transit geometry from a single 3D expansion: contact points, bounding box, durations, and minimum separation."""

from numba import njit
from numpy import sqrt
from numpy.typing import NDArray

from .separation import sep_c

# The contact-point search widens its bracket at most to 2**MAX_BRACKET_DOUBLINGS times the initial one.
MAX_BRACKET_DOUBLINGS = 10


@njit
def find_contact_point(k: float, point: int, c: NDArray):
    """Find the contact point time for a planet.

    Parameters
    ----------
    k : float
        Radius ratio.
    point : int
        Contact point, can be 1, 2, 3, or 4.
    c : NDArray, shape (3, 5)
        Taylor coefficient matrix from :func:`solve3d`.

    Returns
    -------
    t_contact : float
        Time of the contact point relative to the expansion point [days].
    """
    if point == 1 or point == 2 or point == 12:
        s = -1.0
    else:
        s = 1.0

    if point == 1 or point == 4:
        zt = 1.0 + k
    elif point == 2 or point == 3:
        zt = 1.0 - k
    else:
        zt = 1.0

    # Bracket the contact point using the sky-plane speed at the expansion
    # point. The speed (rather than the x-velocity alone) keeps the bracket
    # finite and on the correct side of the transit in time when a nonzero
    # lan has rotated the transit chord away from the x-axis.
    speed = sqrt(c[0, 1] ** 2 + c[1, 1] ** 2)

    t0 = 0.0
    # The bracket starts at 2/speed from the expansion point, which is about the outer contact
    # of a central transit with k = 1, and is doubled until it contains the contact point. A
    # longer event (k > 1, or a small a/Rs) is otherwise left outside the bracket.
    t2 = s * 2.0 / speed
    j = 0
    while sep_c(t2, c) < zt and j < MAX_BRACKET_DOUBLINGS:
        t2 *= 2.0
        j += 1
    t1 = 0.5 * t2

    z0 = sep_c(t0, c) - zt
    z1 = sep_c(t1, c) - zt

    j = 0
    while abs(t2 - t0) > 1e-6 and j < 100:
        if z0 * z1 <= 0.0:
            t1, t2 = 0.5 * (t0 + t1), t1
            z1 = sep_c(t1, c) - zt
        else:
            t0, t1 = t1, 0.5 * (t1 + t2)
            z0, z1 = z1, sep_c(t1, c) - zt
        j += 1
    return t1


@njit
def bounding_box(k: float, coeffs: NDArray):
    """Calculate the bounding box for a transit.

    Parameters
    ----------
    k : float
        Radius ratio.
    coeffs : NDArray, shape (3, 5)
        Taylor coefficient matrix from :func:`solve3d`.

    Returns
    -------
    t1 : float
        Time of first contact relative to the expansion point [days].
    t4 : float
        Time of fourth contact relative to the expansion point [days].
    """
    t1 = find_contact_point(k, 1, coeffs)
    t4 = find_contact_point(k, 4, coeffs)
    return t1, t4


@njit
def t14(k: float, c: NDArray) -> float:
    """Total transit duration T14 (first to fourth contact).

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t14 : float
        Duration between first and fourth contact.
    """
    t1 = find_contact_point(k, 1, c)
    t4 = find_contact_point(k, 4, c)
    return t4 - t1


@njit
def t23(k: float, c: NDArray) -> float:
    """Full-transit duration T23 (second to third contact).

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t23 : float
        Duration between second and third contact.
    """
    t2 = find_contact_point(k, 2, c)
    t3 = find_contact_point(k, 3, c)
    return t3 - t2


@njit
def t12(k: float, c: NDArray) -> float:
    """Ingress duration T12 (first to second contact).

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t12 : float
        Duration between first and second contact.
    """
    t1 = find_contact_point(k, 1, c)
    t2 = find_contact_point(k, 2, c)
    return t2 - t1


@njit
def t34(k: float, c: NDArray) -> float:
    """Egress duration T34 (third to fourth contact).

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t34 : float
        Duration between third and fourth contact.
    """
    t3 = find_contact_point(k, 3, c)
    t4 = find_contact_point(k, 4, c)
    return t4 - t3


@njit
def t1(k: float, c: NDArray) -> float:
    """First contact time.

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t1 : float
        Time of first contact.
    """
    return find_contact_point(k, 1, c)


@njit
def t4(k: float, c: NDArray) -> float:
    """Fourth contact time.

    Parameters
    ----------
    k : float
        Radius ratio.
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t4 : float
        Time of fourth contact.
    """
    return find_contact_point(k, 4, c)


@njit
def find_z_min(tc: float, c: NDArray):
    """Locate the local minimum of the projected separation.

    Uses golden-section search in a tight window around an initial guess.
    Operates in the centered coordinate system of `c` (times are offsets
    from the expansion point).

    Parameters
    ----------
    tc : float
        Initial guess for the minimum (offset from the expansion point).
    c : NDArray
        A (3, 5) Taylor coefficient matrix.

    Returns
    -------
    t_min : float
        Time of minimum projected separation.
    z_min : float
        Projected distance at the minimum.
    """
    r = 0.61803399
    cc = 1.0 - r
    x0, x3 = tc - 0.01, tc + 0.01
    x1 = tc
    x2 = tc + cc * (x3 - tc)

    f1 = sep_c(x1, c)
    f2 = sep_c(x2, c)

    j = 0
    while abs(x3 - x0) > 1e-7 and j < 100:
        if f2 < f1:
            x0, x1, x2 = x1, x2, r * x2 + cc * x3
            f1, f2 = f2, sep_c(x2, c)
        else:
            x3, x2, x1 = x2, x1, r * x1 + cc * x0
            f2, f1 = f1, sep_c(x1, c)
        j += 1

    if f1 < f2:
        return x1, f1
    else:
        return x2, f2
