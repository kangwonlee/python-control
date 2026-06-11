# statefbk.py - tools for state feedback control
#
# Initial authors: Richard M. Murray, Roberto Bucher
# Creation date: 31 May 2010

"""Routines for designing state space controllers."""

import warnings

import numpy as np
import scipy as sp

from . import statesp
from .config import _process_legacy_keyword
from .exception import ControlArgument, ControlDimension, ControlSlycot
from .iosys import _process_indices, _process_labels, isctime, isdtime
from .lti import LTI
from .mateqn import care, dare, _slycot_or_scipy
from .nlsys import NonlinearIOSystem, interconnect
from .statesp import StateSpace, _ssmatrix, ss

# Make sure we have access to the right Slycot routines
try:
    from slycot import sb03md57

    # wrap without the deprecation warning
    def sb03md(n, C, A, U, dico, job='X',fact='N',trana='N',ldwork=None):
        ret = sb03md57(A, U, C, dico, job, fact, trana, ldwork)
        return ret[2:]
except ImportError:
    try:
        from slycot import sb03md
    except ImportError:
        sb03md = None

try:
    from slycot import sb03od
except ImportError:
    sb03od = None


__all__ = ['ctrb', 'obsv', 'gram', 'place', 'place_varga', 'lqr',
           'dlqr', 'acker', 'place_acker', 'create_statefbk_iosystem']


# Pole placement
def place(A, B, p):
    """Place closed loop eigenvalues.

    K = place(A, B, p)

    Parameters
    ----------
    A : 2D array_like
        Dynamics matrix.
    B : 2D array_like
        Input matrix.
    p : 1D array_like
        Desired eigenvalue locations.

    Returns
    -------
    K : 2D array
        Gain such that A - B K has eigenvalues given in p.

    Notes
    -----
    This is a wrapper function for `scipy.signal.place_poles`, which
    implements the Tits and Yang algorithm [1]_. It will handle SISO, MISO,
    and MIMO systems. If you want more control over the algorithm, use
    `scipy.signal.place_poles` directly.

    Limitations: The algorithm will not place poles at the same location
    more than rank(B) times.

    References
    ----------
    .. [1] A.L. Tits and Y. Yang, "Globally convergent algorithms for robust
       pole assignment by state feedback, IEEE Transactions on Automatic
       Control, Vol. 41, pp. 1432-1452, 1996.

    Examples
    --------
    >>> A = [[-1, -1], [0, 1]]
    >>> B = [[0], [1]]
    >>> K = ct.place(A, B, [-2, -5])

    See Also
    --------
    place_acker, place_varga

    """
    from scipy.signal import place_poles

    # Convert the system inputs to NumPy arrays
    A_mat = _ssmatrix(A, square=True, name="A")
    B_mat = _ssmatrix(B, axis=0, rows=A_mat.shape[0])

    # Convert desired poles to numpy array
    placed_eigs = np.atleast_1d(np.squeeze(np.asarray(p)))

    result = place_poles(A_mat, B_mat, placed_eigs, method='YT')
    K = result.gain_matrix
    return K


def place_varga(A, B, p, dtime=False, alpha=None):
    """Place closed loop eigenvalues using Varga method.

    K = place_varga(A, B, p, dtime=False, alpha=None)

    Parameters
    ----------
    A : 2D array_like
        Dynamics matrix.
    B : 2D array_like
        Input matrix.
    p : 1D array_like
        Desired eigenvalue locations.
    dtime : bool, optional
        False (default) for continuous-time pole placement or True
        for discrete time.
    alpha : float, optional
        If `dtime` is false then place_varga will leave the eigenvalues with
        real part less than alpha untouched.  If `dtime` is true then
        place_varga will leave eigenvalues with modulus less than alpha
        untouched.

        By default (alpha=None), place_varga computes alpha such that all
        poles will be placed.

    Returns
    -------
    K : 2D array
        Gain such that A - B K has eigenvalues given in p.

    See Also
    --------
    place, place_acker

    Notes
    -----
    This function implements the pole placement algorithm of Varga
    [1]_, using the Slycot function sb01bd if the slycot package is
    available and a scipy-based implementation of the same Schur method
    otherwise. In contrast to the algorithm used by `place`, the Varga
    algorithm can place multiple poles at the same location. The
    placement, however, may not be as robust.

    References
    ----------
    .. [1] Varga A. "A Schur method for pole assignment."  IEEE Trans.
           Automatic Control, Vol. AC-26, pp. 517-519, 1981.

    Examples
    --------
    >>> A = [[-1, -1], [0, 1]]
    >>> B = [[0], [1]]
    >>> K = ct.place_varga(A, B, [-2, -5])

    """

    # Use slycot if it is installed, otherwise fall back to scipy
    try:
        from slycot import sb01bd
    except ImportError:
        return _place_varga_scipy(A, B, p, dtime, alpha)

    # Convert the system inputs to NumPy arrays
    A_mat = _ssmatrix(A, square=True, name="A")
    B_mat = _ssmatrix(B, axis=0, rows=A_mat.shape[0])

    # Compute the system eigenvalues and convert poles to numpy array
    system_eigs = np.linalg.eig(A_mat)[0]
    placed_eigs = np.atleast_1d(np.squeeze(np.asarray(p)))

    # Need a character parameter for SB01BD
    if dtime:
        DICO = 'D'
    else:
        DICO = 'C'

    if alpha is None:
        # SB01BD ignores eigenvalues with real part less than alpha
        # (if DICO='C') or with modulus less than alpha
        # (if DICO = 'D').
        if dtime:
            # For discrete time, Slycot only cares about modulus, so just make
            # alpha the smallest it can be.
            alpha = 0.0
        else:
            # Choosing alpha=min_eig is insufficient and can lead to an
            # error or not having all the eigenvalues placed that we wanted.
            # Evidently, what python thinks are the eigs is not precisely
            # the same as what Slycot thinks are the eigs. So we need some
            # numerical breathing room. The following is pretty heuristic,
            # but does the trick
            alpha = -2*abs(min(system_eigs.real))
    elif dtime and alpha < 0.0:
        raise ValueError("Discrete time systems require alpha > 0")

    # Call Slycot routine to place the eigenvalues
    A_z, w, nfp, nap, nup, F, Z = \
        sb01bd(B_mat.shape[0], B_mat.shape[1], len(placed_eigs), alpha,
               A_mat, B_mat, placed_eigs, DICO)

    # Return the gain matrix, with MATLAB gain convention
    return -F


def _conjugate_groups(vals, tol=1e-12):
    """Group a self-conjugate list of values into reals and conjugate pairs.

    Returns a list of tuples (value, size) where size is 1 for a real
    value and 2 for a complex conjugate pair (value has positive
    imaginary part).
    """
    pool = list(np.atleast_1d(np.asarray(vals, dtype=complex)))
    groups = []
    while pool:
        v = pool.pop(0)
        if abs(v.imag) <= tol * max(1.0, abs(v)):
            groups.append((complex(v.real, 0.0), 1))
        else:
            # Find and remove the conjugate partner
            j = int(np.argmin([abs(np.conj(v) - q) for q in pool]))
            pool.pop(j)
            groups.append((v if v.imag > 0 else np.conj(v), 2))
    return groups


def _expand_group(value, size):
    """Expand a (value, size) group into a list of eigenvalues."""
    if size == 1:
        return [value]
    return [value, np.conj(value)]


def _place_select_poles(poles, movable):
    """Select which of the desired poles to assign to the movable eigenvalues.

    Mirrors the strategy of SLICOT routines SB01BD/SB01BX: as many poles
    as there are movable eigenvalues are assigned; when there are more
    poles than movable eigenvalues, each movable eigenvalue is replaced
    by the nearest remaining pole.  When there are fewer poles than
    movable eigenvalues, the remaining movable eigenvalues are kept at
    their current locations.

    Returns a self-conjugate array of len(movable) target eigenvalues.
    """
    poles = np.atleast_1d(np.asarray(poles, dtype=complex))
    movable = np.atleast_1d(np.asarray(movable, dtype=complex))
    if len(poles) == len(movable):
        return poles

    pgroups = _conjugate_groups(poles)
    mgroups = _conjugate_groups(movable)
    targets = []

    if len(poles) > len(movable):
        # More poles than movable eigenvalues: replace each movable
        # eigenvalue (or conjugate pair) with the nearest pole (or pair)
        for mv, ms in mgroups:
            cand = [i for i, (pv, ps) in enumerate(pgroups) if ps == ms]
            if cand:
                i = min(cand, key=lambda i: abs(pgroups[i][0] - mv))
                targets += _expand_group(*pgroups.pop(i))
            elif ms == 2:
                # Assign two real poles to a complex pair
                reals = [i for i, (pv, ps) in enumerate(pgroups) if ps == 1]
                if len(reals) < 2:
                    raise ControlArgument(
                        "could not find a self-conjugate subset of poles "
                        "to assign to the movable eigenvalues")
                for _ in range(2):
                    reals = [i for i, (pv, ps) in enumerate(pgroups)
                             if ps == 1]
                    i = min(reals, key=lambda i: abs(pgroups[i][0] - mv))
                    targets += _expand_group(*pgroups.pop(i))
            else:
                raise ControlArgument(
                    "could not find a real pole to assign to a real "
                    "movable eigenvalue")
    else:
        # Fewer poles than movable eigenvalues: each pole replaces the
        # nearest movable eigenvalue; remaining eigenvalues are kept
        for pv, ps in pgroups:
            cand = [i for i, (mv, ms) in enumerate(mgroups) if ms == ps]
            if not cand:
                raise ControlArgument(
                    "could not match desired poles with movable "
                    "eigenvalues of the same type (real/complex)")
            i = min(cand, key=lambda i: abs(mgroups[i][0] - pv))
            mgroups.pop(i)
            targets += _expand_group(pv, ps)
        for mv, ms in mgroups:
            targets += _expand_group(mv, ms)

    return np.array(targets)


def _real_block_diag(targets):
    """Real block-diagonal matrix with the given (self-conjugate) spectrum.

    Real eigenvalues become 1x1 blocks; complex conjugate pairs become
    2x2 blocks [[re, im], [-im, re]].
    """
    blocks = []
    for value, size in _conjugate_groups(targets):
        if size == 1:
            blocks.append(np.array([[value.real]]))
        else:
            blocks.append(np.array([[value.real, value.imag],
                                    [-value.imag, value.real]]))
    return sp.linalg.block_diag(*blocks)


def _place_sylvester(A, B, targets):
    """Pole placement via a Sylvester equation (Bhattacharyya-de Souza).

    Solves A X - X M = B G for a random G, where M is a real
    block-diagonal matrix with the target spectrum; then K = G X^{-1}
    assigns eig(A - B K) = eig(M).  O(n^3), in contrast to the iterative
    scipy.signal.place_poles, which becomes very slow for large n.

    Requires eig(A) and the targets to be disjoint; when they overlap
    (e.g. some eigenvalues are kept in place), a small preliminary
    random feedback K0 shifts the spectrum of A first.

    Returns the gain matrix, or None if no attempt produced the target
    spectrum to within a verification tolerance (e.g. for repeated
    targets with multiplicity greater than the number of inputs, where
    X is structurally singular) -- callers should then fall back to
    other methods.

    [1] Bhattacharyya S.P. and de Souza E. "Pole assignment via
        Sylvester's equation."  Systems & Control Letters, Vol. 1,
        pp. 261-263, 1982.
    """
    n, nin = B.shape
    targets = np.atleast_1d(np.asarray(targets, dtype=complex))
    M = _real_block_diag(targets)
    scale = max(1.0, np.linalg.norm(A, 2))
    bnorm = max(np.linalg.norm(B, 2), np.finfo(float).tiny)
    atol = 1e-7 * max(1.0, np.max(np.abs(targets)))
    tsorted = np.sort_complex(targets)
    rng = np.random.default_rng(1234)

    best_K, best_err = None, np.inf
    K0 = np.zeros((nin, n))
    A_shift = A
    for attempt in range(8):
        # The Sylvester equation requires eig(A_shift) and the targets
        # to be disjoint; shift overlapping eigenvalues with a small
        # random feedback (also retried if an attempt fails)
        eigs = np.linalg.eigvals(A_shift)
        if np.min(np.abs(eigs[:, np.newaxis] - targets)) < 1e-6 * scale:
            K0 = rng.standard_normal((nin, n)) * (0.1 * scale / bnorm)
            A_shift = A - B @ K0
            eigs = np.linalg.eigvals(A_shift)
            if np.min(np.abs(eigs[:, np.newaxis] - targets)) \
                    < 1e-6 * scale:
                continue
        G = rng.standard_normal((nin, n))
        try:
            X = sp.linalg.solve_sylvester(A_shift, -M, B @ G)
            K = np.linalg.solve(X.T, G.T).T + K0
        except np.linalg.LinAlgError:
            continue
        achieved = np.sort_complex(np.linalg.eigvals(A - B @ K))
        err = np.max(np.abs(achieved - tsorted))
        if err < best_err:
            best_K, best_err = K, err
        if best_err <= atol:
            break
    return best_K if best_err <= atol else None


def _schur_active_blocks(T, start):
    """List the diagonal blocks of a real Schur matrix from row `start`.

    Returns a list of tuples (position, size, eigenvalue); for a 2x2
    block the eigenvalue with positive imaginary part is reported.
    """
    n = T.shape[0]
    blocks, k = [], start
    while k < n:
        if k + 1 < n and T[k + 1, k] != 0.0:
            ev = np.linalg.eigvals(T[k:k + 2, k:k + 2])
            blocks.append((k, 2, ev[np.argmax(ev.imag)]))
            k += 2
        else:
            blocks.append((k, 1, complex(T[k, k], 0.0)))
            k += 1
    return blocks


def _schur_swap_down(T, Z, pos, stop):
    """Move a diagonal Schur block down by adjacent orthogonal swaps.

    Moves the block starting at (0-based) row `pos` of the real Schur
    matrix `T` down until it starts at row `stop`, swapping with one
    adjacent block at a time (LAPACK dtrexc) and accumulating the
    transformations in `Z`.  Returns (T, Z, success).
    """
    from scipy.linalg import lapack
    n = T.shape[0]
    s = 2 if pos + 1 < n and T[pos + 1, pos] != 0.0 else 1
    while pos < stop:
        nxt = pos + s          # start of the block below
        s2 = 2 if nxt + 1 < n and T[nxt + 1, nxt] != 0.0 else 1
        Tn, Zn, info = lapack.dtrexc(T, Z, nxt + 1, pos + 1, wantq=1)
        if info != 0:
            return T, Z, False
        T, Z = Tn, Zn
        pos += s2
    return T, Z, True


def _schur_swap_up(T, Z, pos, stop):
    """Move a diagonal Schur block up by adjacent orthogonal swaps.

    Counterpart of `_schur_swap_down`: moves the block starting at row
    `pos` up until it starts at row `stop`.  Returns (T, Z, success).
    """
    from scipy.linalg import lapack
    while pos > stop:
        prev = pos - 1
        if prev > 0 and T[prev, prev - 1] != 0.0:
            prev = pos - 2
        Tn, Zn, info = lapack.dtrexc(T, Z, pos + 1, prev + 1, wantq=1)
        if info != 0:
            return T, Z, False
        T, Z = Tn, Zn
        pos = prev
    return T, Z, True


def _place_sequential(A, B, poles):
    """Multi-input pole placement by Schur deflation (Varga, 1981).

    Computes one real Schur form and then, for each desired eigenvalue
    (or conjugate pair), moves a victim block to the trailing position
    by orthogonal swaps (LAPACK dtrexc), applies a feedback that acts
    only on the trailing 1x1 or 2x2 block, and parks the assigned block
    at the top of the matrix.  The feedback changes only the trailing
    columns of the Schur factor, so the form is preserved and no
    re-decomposition is needed: O(n^3) overall, one Schur decomposition
    total (cf. SLICOT routine SB01BD).  Handles repeated poles of any
    multiplicity, unlike scipy.signal.place_poles.

    Returns a tuple (K, err) with the gain matrix and the maximum
    deviation of the achieved spectrum from the request; K is None if a
    Schur reordering fails or a trailing block is unreachable (callers
    should then fall back to other methods).  A large `err` with a
    valid K indicates an ill-conditioned pole configuration (large
    feedback gains make the closed-loop eigenvalues hypersensitive);
    slycot's sb01bd behaves the same way and warns about violations of
    its stability condition NORM(F) <= 100*NORM(A)/NORM(B).
    """
    n, nin = B.shape
    T, Z = sp.linalg.schur(np.asarray(A, dtype=float), output='real')
    K = np.zeros((nin, n))
    tgroups = _conjugate_groups(poles)
    ndone = 0     # rows [0, ndone) hold the already assigned blocks

    while tgroups:
        rblocks = _schur_active_blocks(T, ndone)
        tval, tsize = tgroups.pop(0)
        targets = _expand_group(tval, tsize)

        # Pick the victim block(s): nearest of the same type when
        # available, otherwise pair real values with a complex pair to
        # keep the set of eigenvalues being replaced self-conjugate
        cand = [b for b in rblocks if b[1] == tsize]
        if cand:
            victims = [min(cand, key=lambda b: abs(b[2] - tval))]
        elif tsize == 1:
            # Assign two real poles to a complex eigenvalue pair
            t2 = [j for j, (tv, ts) in enumerate(tgroups) if ts == 1]
            pairs = [b for b in rblocks if b[1] == 2]
            if not t2 or not pairs:
                raise ControlArgument(
                    "cannot assign a real pole to the remaining "
                    "complex eigenvalues")
            targets += _expand_group(*tgroups.pop(t2[0]))
            victims = [min(pairs, key=lambda b: abs(b[2] - tval))]
        else:
            # Assign a complex pole pair to two real eigenvalues
            reals = sorted([b for b in rblocks if b[1] == 1],
                           key=lambda b: abs(b[2] - tval))
            if len(reals) < 2:
                raise ControlArgument(
                    "cannot assign a complex pole pair to the remaining "
                    "real eigenvalues")
            victims = reals[:2]
        s = len(targets)

        # Move the victim block(s) to the trailing position
        if len(victims) == 1:
            T, Z, ok = _schur_swap_down(T, Z, victims[0][0], n - s)
            if not ok:
                return None, np.inf
        else:
            # Two real victims: move the lower one to the bottom first
            # (this does not change the position of the upper one)
            p1, p2 = sorted(v[0] for v in victims)
            T, Z, ok = _schur_swap_down(T, Z, p2, n - 1)
            if not ok:
                return None, np.inf
            T, Z, ok = _schur_swap_down(T, Z, p1, n - 2)
            if not ok:
                return None, np.inf

        # Feedback acting only on the trailing block: in Schur
        # coordinates only the trailing s columns of T change, so the
        # real Schur form is preserved and the other eigenvalues are
        # left untouched
        G = Z.T @ B
        if s == 1:
            g = G[-1:, :]
            if not np.any(g):
                return None, np.inf   # trailing block not reachable
            k2 = np.linalg.pinv(g) * (T[-1, -1] - targets[0].real)
        else:
            T22 = T[-2:, -2:]
            G2 = G[-2:, :]
            # Real 2x2 matrix with the desired eigenvalues
            if abs(targets[0].imag) > 0:
                M = np.array([[targets[0].real, targets[0].imag],
                              [-targets[0].imag, targets[0].real]])
            else:
                M = np.diag([targets[0].real, targets[1].real])
            if np.linalg.matrix_rank(G2) >= 2:
                k2 = np.linalg.pinv(G2) @ (T22 - M)
            else:
                # Rank-one input on this block: reduce to single input
                u, sv, vt = np.linalg.svd(G2)
                if sv[0] == 0.0:
                    return None, np.inf   # trailing block not reachable
                b2 = u[:, :1] * sv[0]
                k2 = vt[:1, :].T @ np.asarray(place_acker(T22, b2, targets))
        K = K + np.hstack([np.zeros((nin, n - s)), k2]) @ Z.T
        T[:, n - s:] -= G @ k2

        # Re-standardize the modified trailing block so T remains in
        # real Schur canonical form for subsequent reorderings
        if s == 2:
            S2, W = sp.linalg.schur(T[-2:, -2:], output='real')
            T[-2:, :] = W.T @ T[-2:, :]
            T[:, -2:] = T[:, -2:] @ W
            T[-2:, -2:] = S2
            Z[:, -2:] = Z[:, -2:] @ W
        else:
            T[-1, -1] = targets[0].real

        # Park the assigned block(s) at the top, out of the active range
        if s == 2 and T[-1, -2] == 0.0:
            # the trailing 2x2 split into two 1x1 blocks
            T, Z, ok = _schur_swap_up(T, Z, n - 2, ndone)
            if not ok:
                return None, np.inf
            T, Z, ok = _schur_swap_up(T, Z, n - 1, ndone + 1)
        else:
            T, Z, ok = _schur_swap_up(T, Z, n - s, ndone)
        if not ok:
            return None, np.inf
        ndone += s

    # Report the accuracy of the achieved spectrum with the gain
    achieved = np.sort_complex(np.linalg.eigvals(A - B @ K))
    expected = np.sort_complex(np.atleast_1d(
        np.asarray(poles, dtype=complex)))
    return K, np.max(np.abs(achieved - expected))


def _place_varga_scipy(A, B, p, dtime=False, alpha=None):
    """Scipy-based implementation of place_varga.

    Implements the Schur method of Varga [1] following SLICOT routine
    SB01BD: a real Schur decomposition separates the eigenvalues to be
    kept (real part, or modulus for discrete time, not greater than
    alpha) from the assignable ones, and the poles are assigned on the
    assignable block only, leaving the kept eigenvalues untouched.

    [1] Varga A. "A Schur method for pole assignment."  IEEE Trans.
        Automatic Control, Vol. AC-26, pp. 517-519, 1981.
    """
    # Convert the system inputs to NumPy arrays
    A_mat = np.array(A)
    B_mat = np.array(B)
    if (A_mat.shape[0] != A_mat.shape[1] or A_mat.shape[0] != B_mat.shape[0]):
        raise ControlDimension("matrix dimensions are incorrect")

    # Compute the system eigenvalues and convert poles to numpy array
    system_eigs = np.linalg.eig(A_mat)[0]
    placed_eigs = np.atleast_1d(np.squeeze(np.asarray(p)))

    if alpha is None:
        # place_varga ignores eigenvalues with real part less than alpha
        # (continuous time) or with modulus less than alpha (discrete
        # time); by default, compute alpha such that all eigenvalues are
        # assignable (see place_varga for details)
        if dtime:
            alpha = 0.0
        else:
            alpha = -2*abs(min(system_eigs.real))
    elif dtime and alpha < 0.0:
        raise ValueError("Discrete time systems require alpha > 0")

    # Real Schur decomposition with the eigenvalues to keep (not greater
    # than alpha) ordered first; the trailing block is assignable
    if dtime:
        def keep(re, im, alpha=alpha):
            return np.hypot(re, im) <= alpha
    else:
        def keep(re, im, alpha=alpha):
            return re <= alpha
    T, Z, nfixed = sp.linalg.schur(A_mat, output='real', sort=keep)

    n = A_mat.shape[0]
    nin = B_mat.shape[1]
    nmov = n - nfixed
    if nmov == 0:
        # No assignable eigenvalues; nothing to do
        return _ssmatrix(np.zeros((nin, n)))

    # Assignable subsystem in Schur coordinates
    A22 = T[nfixed:, nfixed:]
    B2 = Z[:, nfixed:].T @ B_mat

    # Select the target eigenvalues for the assignable block (assigns
    # min(len(p), nmov) poles, keeping any leftover movable eigenvalues)
    targets = _place_select_poles(
        placed_eigs, np.linalg.eigvals(A22))

    # Place the eigenvalues of the assignable block.  The one-shot
    # Sylvester-equation method is cheapest but fails when the targets
    # are far outside the open-loop spectrum (X becomes singular); the
    # Schur deflation handles those cases, plus repeated poles of any
    # multiplicity, in O(n^3).  The iterative scipy.signal.place_poles,
    # which becomes very slow for large blocks, is kept as a last
    # resort only (with Ackermann for single-input repeated poles).
    K2 = _place_sylvester(A22, B2, targets)
    if K2 is None:
        K2, err = _place_sequential(A22, B2, targets)
        if K2 is not None \
                and err > 1e-6 * max(1.0, np.max(np.abs(targets))):
            # Best-effort result, like slycot's sb01bd, which warns
            # about violations of its numerical stability condition
            # NORM(F) <= 100*NORM(A)/NORM(B) and returns anyway
            warnings.warn(
                "pole placement achieved with reduced accuracy (max "
                f"eigenvalue deviation {err:.2g}); the requested pole "
                "configuration appears ill-conditioned for this system",
                UserWarning, stacklevel=2)
    if K2 is None:
        try:
            K2 = sp.signal.place_poles(A22, B2, targets).gain_matrix
        except ValueError:
            # scipy.signal.place_poles refuses poles repeated more than
            # rank(B) times
            if nin == 1:
                K2 = np.asarray(place_acker(A22, B2, targets))
            else:
                raise ControlArgument(
                    "could not place the requested poles; the system "
                    "may be insufficiently reachable")

    # Map the feedback back to the original coordinates; the closed loop
    # A - B K is block triangular in Schur coordinates, with the kept
    # eigenvalues unchanged in the leading block
    K = np.hstack([np.zeros((nin, nfixed)), K2]) @ Z.T
    return _ssmatrix(K)


# Contributed by Roberto Bucher <roberto.bucher@supsi.ch>
def place_acker(A, B, poles):
    """Pole placement using Ackermann method.

    Call:
    K = place_acker(A, B, poles)

    Parameters
    ----------
    A, B : 2D array_like
        State and input matrix of the system.
    poles : 1D array_like
        Desired eigenvalue locations.

    Returns
    -------
    K : 2D array
        Gains such that A - B K has given eigenvalues.

    See Also
    --------
    place, place_varga

    """
    # Convert the inputs to matrices
    A = _ssmatrix(A, square=True, name="A")
    B = _ssmatrix(B, axis=0, rows=A.shape[0], name="B")

    # Make sure the system is controllable
    ct = ctrb(A, B)
    if np.linalg.matrix_rank(ct) != A.shape[0]:
        raise ValueError("System not reachable; pole placement invalid")

    # Compute the desired characteristic polynomial
    p = np.real(np.poly(poles))

    # Place the poles using Ackermann's method
    # TODO: compute pmat using Horner's method (O(n) instead of O(n^2))
    n = np.size(p)
    pmat = p[n-1] * np.linalg.matrix_power(A, 0)
    for i in np.arange(1, n):
        pmat = pmat + p[n-i-1] * np.linalg.matrix_power(A, i)
    K = np.linalg.solve(ct, pmat)

    K = K[-1:, :]               # Extract the last row
    return K


def lqr(*args, **kwargs):
    r"""lqr(A, B, Q, R[, N])

    Linear quadratic regulator design.

    The lqr() function computes the optimal state feedback controller
    u = -K x that minimizes the quadratic cost

    .. math:: J = \int_0^\infty (x' Q x + u' R u + 2 x' N u) dt

    The function can be called with either 3, 4, or 5 arguments:

    * ``K, S, E = lqr(sys, Q, R)``
    * ``K, S, E = lqr(sys, Q, R, N)``
    * ``K, S, E = lqr(A, B, Q, R)``
    * ``K, S, E = lqr(A, B, Q, R, N)``

    where `sys` is an `LTI` object, and `A`, `B`, `Q`, `R`, and `N` are
    2D arrays or matrices of appropriate dimension.

    Parameters
    ----------
    A, B : 2D array_like
        Dynamics and input matrices.
    sys : LTI `StateSpace` system
        Linear system.
    Q, R : 2D array
        State and input weight matrices.
    N : 2D array, optional
        Cross weight matrix.
    integral_action : ndarray, optional
        If this keyword is specified, the controller includes integral
        action in addition to state feedback.  The value of the
        `integral_action` keyword should be an ndarray that will be
        multiplied by the current state to generate the error for the
        internal integrator states of the control law.  The number of
        outputs that are to be integrated must match the number of
        additional rows and columns in the `Q` matrix.
    method : str, optional
        Set the method used for computing the result.  Current methods are
        'slycot' and 'scipy'.  If set to None (default), try 'slycot'
        first and then 'scipy'.

    Returns
    -------
    K : 2D array
        State feedback gains.
    S : 2D array
        Solution to Riccati equation.
    E : 1D array
        Eigenvalues of the closed loop system.

    See Also
    --------
    lqe, dlqr, dlqe

    Notes
    -----
    If the first argument is an LTI object, then this object will be used
    to define the dynamics and input matrices.  Furthermore, if the LTI
    object corresponds to a discrete-time system, the `dlqr` function
    will be called.

    Examples
    --------
    >>> K, S, E = lqr(sys, Q, R, [N])                           # doctest: +SKIP
    >>> K, S, E = lqr(A, B, Q, R, [N])                          # doctest: +SKIP

    """
    #
    # Process the arguments and figure out what inputs we received
    #

    # If we were passed a discrete-time system as the first arg, use dlqr()
    if isinstance(args[0], LTI) and isdtime(args[0], strict=True):
        # Call dlqr
        return dlqr(*args, **kwargs)

    # Get the system description
    if (len(args) < 3):
        raise ControlArgument("not enough input arguments")

    # If we were passed a state space  system, use that to get system matrices
    if isinstance(args[0], StateSpace):
        A = np.array(args[0].A, ndmin=2, dtype=float)
        B = np.array(args[0].B, ndmin=2, dtype=float)
        index = 1

    elif isinstance(args[0], LTI):
        # Don't allow other types of LTI systems
        raise ControlArgument("LTI system must be in state space form")

    else:
        # Arguments should be A and B matrices
        A = np.array(args[0], ndmin=2, dtype=float)
        B = np.array(args[1], ndmin=2, dtype=float)
        index = 2

    # Get the weighting matrices (converting to matrices, if needed)
    Q = np.array(args[index], ndmin=2, dtype=float)
    R = np.array(args[index+1], ndmin=2, dtype=float)
    if (len(args) > index + 2):
        N = np.array(args[index+2], ndmin=2, dtype=float)
    else:
        N = None

    #
    # Process keywords
    #

    # Get the method to use (if specified as a keyword)
    method = kwargs.pop('method', None)

    # See if we should augment the controller with integral feedback
    integral_action = kwargs.pop('integral_action', None)
    if integral_action is not None:
        # Figure out the size of the system
        nstates = A.shape[0]
        ninputs = B.shape[1]

        # Make sure that the integral action argument is the right type
        if not isinstance(integral_action, np.ndarray):
            raise ControlArgument("Integral action must pass an array")
        elif integral_action.shape[1] != nstates:
            raise ControlArgument(
                "Integral gain size must match system state size")

        # Process the states to be integrated
        nintegrators = integral_action.shape[0]
        C = integral_action

        # Augment the system with integrators
        A = np.block([
            [A, np.zeros((nstates, nintegrators))],
            [C, np.zeros((nintegrators, nintegrators))]
        ])
        B = np.vstack([B, np.zeros((nintegrators, ninputs))])

    if kwargs:
        raise TypeError("unrecognized keywords: ", str(kwargs))

    # Compute the result (dimension and symmetry checking done in care())
    X, L, G = care(A, B, Q, R, N, None, method=method, _Ss="N")
    return G, X, L


def dlqr(*args, **kwargs):
    r"""dlqr(A, B, Q, R[, N])

    Discrete-time linear quadratic regulator design.

    The dlqr() function computes the optimal state feedback controller
    u[n] = - K x[n] that minimizes the quadratic cost

    .. math:: J = \sum_0^\infty (x[n]' Q x[n] + u[n]' R u[n] + 2 x[n]' N u[n])

    The function can be called with either 3, 4, or 5 arguments:

    * ``dlqr(dsys, Q, R)``
    * ``dlqr(dsys, Q, R, N)``
    * ``dlqr(A, B, Q, R)``
    * ``dlqr(A, B, Q, R, N)``

    where `dsys` is a discrete-time `StateSpace` system, and `A`, `B`,
    `Q`, `R`, and `N` are 2d arrays of appropriate dimension (`dsys.dt` must
    not be 0.)

    Parameters
    ----------
    A, B : 2D array
        Dynamics and input matrices.
    dsys : LTI `StateSpace`
        Discrete-time linear system.
    Q, R : 2D array
        State and input weight matrices.
    N : 2D array, optional
        Cross weight matrix.
    integral_action : ndarray, optional
        If this keyword is specified, the controller includes integral
        action in addition to state feedback.  The value of the
        `integral_action` keyword should be an ndarray that will be
        multiplied by the current state to generate the error for the
        internal integrator states of the control law.  The number of
        outputs that are to be integrated must match the number of
        additional rows and columns in the `Q` matrix.
    method : str, optional
        Set the method used for computing the result.  Current methods are
        'slycot' and 'scipy'.  If set to None (default), try 'slycot'
        first and then 'scipy'.

    Returns
    -------
    K : 2D array
        State feedback gains.
    S : 2D array
        Solution to Riccati equation.
    E : 1D array
        Eigenvalues of the closed loop system.

    See Also
    --------
    lqr, lqe, dlqe

    Examples
    --------
    >>> K, S, E = dlqr(dsys, Q, R, [N])                         # doctest: +SKIP
    >>> K, S, E = dlqr(A, B, Q, R, [N])                         # doctest: +SKIP
    """

    #
    # Process the arguments and figure out what inputs we received
    #

    # Get the system description
    if (len(args) < 3):
        raise ControlArgument("not enough input arguments")

    # If we were passed a continues time system as the first arg, raise error
    if isinstance(args[0], LTI) and isctime(args[0], strict=True):
        raise ControlArgument("dsys must be discrete time (dt != 0)")

    # If we were passed a state space  system, use that to get system matrices
    if isinstance(args[0], StateSpace):
        A = np.array(args[0].A, ndmin=2, dtype=float)
        B = np.array(args[0].B, ndmin=2, dtype=float)
        index = 1

    elif isinstance(args[0], LTI):
        # Don't allow other types of LTI systems
        raise ControlArgument("LTI system must be in state space form")

    else:
        # Arguments should be A and B matrices
        A = np.array(args[0], ndmin=2, dtype=float)
        B = np.array(args[1], ndmin=2, dtype=float)
        index = 2

    # Get the weighting matrices (converting to matrices, if needed)
    Q = np.array(args[index], ndmin=2, dtype=float)
    R = np.array(args[index+1], ndmin=2, dtype=float)
    if (len(args) > index + 2):
        N = np.array(args[index+2], ndmin=2, dtype=float)
    else:
        N = np.zeros((Q.shape[0], R.shape[1]))

    #
    # Process keywords
    #

    # Get the method to use (if specified as a keyword)
    method = kwargs.pop('method', None)

    # See if we should augment the controller with integral feedback
    integral_action = kwargs.pop('integral_action', None)
    if integral_action is not None:
        # Figure out the size of the system
        nstates = A.shape[0]
        ninputs = B.shape[1]

        if not isinstance(integral_action, np.ndarray):
            raise ControlArgument("Integral action must pass an array")
        elif integral_action.shape[1] != nstates:
            raise ControlArgument(
                "Integral gain size must match system state size")
        else:
            nintegrators = integral_action.shape[0]
            C = integral_action

            # Augment the system with integrators
            A = np.block([
                [A, np.zeros((nstates, nintegrators))],
                [C, np.eye(nintegrators)]
            ])
            B = np.vstack([B, np.zeros((nintegrators, ninputs))])

    if kwargs:
        raise TypeError("unrecognized keywords: ", str(kwargs))

    # Compute the result (dimension and symmetry checking done in dare())
    S, E, K = dare(A, B, Q, R, N, method=method, _Ss="N")
    return K, S, E


# Function to create an I/O systems representing a state feedback controller
def create_statefbk_iosystem(
        sys, gain, feedfwd_gain=None, integral_action=None, estimator=None,
        controller_type=None, xd_labels=None, ud_labels=None, ref_labels=None,
        feedfwd_pattern='trajgen', gainsched_indices=None,
        gainsched_method='linear', control_indices=None, state_indices=None,
        name=None, inputs=None, outputs=None, states=None, params=None,
        **kwargs):
    r"""Create an I/O system using a (full) state feedback controller.

    This function creates an input/output system that implements a
    state feedback controller of the form

    .. math:: u = u_d - K_p (x - x_d) - K_i \int(C x - C x_d)

    by calling

        ctrl, clsys = ct.create_statefbk_iosystem(sys, K)

    where `sys` is the process dynamics and `K` is the state (+ integral)
    feedback gain (e.g., from LQR).  The function returns the controller
    `ctrl` and the closed loop systems `clsys`, both as I/O systems.

    A gain scheduled controller can also be created, by passing a list of
    gains and a corresponding list of values of a set of scheduling
    variables.  In this case, the controller has the form

    .. math:: u = u_d - K_p(\mu) (x - x_d) - K_i(\mu) \int(C x - C x_d)

    where :math:`\mu` represents the scheduling variable.

    Alternatively, a controller of the form

    .. math:: u = k_f r - K_p x - K_i \int(C x - r)

    can be created by calling

        ctrl, clsys = ct.create_statefbk_iosystem(
            sys, K, kf, feedfwd_pattern='refgain')

    In either form, an estimator can also be used to compute the estimated
    state from the input and output measurements.

    Parameters
    ----------
    sys : `NonlinearIOSystem`
        The I/O system that represents the process dynamics.  If no estimator
        is given, the output of this system should represent the full state.

    gain : ndarray, tuple, or I/O system
        If an array is given, it represents the state feedback gain (`K`).
        This matrix defines the gains to be applied to the system.  If
        `integral_action` is None, then the dimensions of this array
        should be (sys.ninputs, sys.nstates).  If `integral action` is
        set to a matrix or a function, then additional columns
        represent the gains of the integral states of the controller.

        If a tuple is given, then it specifies a gain schedule.  The tuple
        should be of the form ``(gains, points)`` where gains is a list of
        gains `K_j` and points is a list of values `mu_j` at which the
        gains are computed.  The `gainsched_indices` parameter should be
        used to specify the scheduling variables.

        If an I/O system is given, the error e = x - xd is passed to the
        system and the output is used as the feedback compensation term.

    feedfwd_gain : array_like, optional
        Specify the feedforward gain, `k_f`.  Used only for the reference
        gain design pattern.  If not given and if `sys` is a `StateSpace`
        (linear) system, will be computed as -1/(C (A-BK)^{-1}) B.

    feedfwd_pattern : str, optional
        If set to 'refgain', the reference gain design pattern is used to
        create the controller instead of the trajectory generation
        ('trajgen') pattern.

    integral_action : ndarray, optional
        If this keyword is specified, the controller can include integral
        action in addition to state feedback.  The value of the
        `integral_action` keyword should be an ndarray that will be
        multiplied by the current and desired state to generate the error
        for the internal integrator states of the control law.

    estimator : `NonlinearIOSystem`, optional
        If an estimator is provided, use the states of the estimator as
        the system inputs for the controller.

    gainsched_indices : int, slice, or list of int or str, optional
        If a gain scheduled controller is specified, specify the indices of
        the controller input to use for scheduling the gain. The input to
        the controller is the desired state `x_d`, the desired input `u_d`,
        and the system state `x` (or state estimate `xhat`, if an
        estimator is given). If value is an integer `q`, the first `q`
        values of the ``[x_d, u_d, x]`` vector are used.  Otherwise, the
        value should be a slice or a list of indices.  The list of indices
        can be specified as either integer offsets or as signal names. The
        default is to use the desired state `x_d`.

    gainsched_method : str, optional
        The method to use for gain scheduling.  Possible values are 'linear'
        (default), 'nearest', and 'cubic'.  More information is available in
        `scipy.interpolate.griddata`. For points outside of the convex
        hull of the scheduling points, the gain at the nearest point is
        used.

    controller_type : 'linear' or 'nonlinear', optional
        Set the type of controller to create. The default for a linear gain
        is a linear controller implementing the LQR regulator. If the type
        is 'nonlinear', a `NonlinearIOSystem` is created instead, with
        the gain `K` as a parameter (allowing modifications of the gain at
        runtime). If the gain parameter is a tuple, then a nonlinear,
        gain-scheduled controller is created.

    Returns
    -------
    ctrl : `NonlinearIOSystem`
        Input/output system representing the controller.  For the 'trajgen'
        design pattern (default), this system takes as inputs the desired
        state `x_d`, the desired input `u_d`, and either the system state
        `x` or the estimated state `xhat`.  It outputs the controller
        action `u` according to the formula u = u_d - K(x - x_d).  For
        the 'refgain' design pattern, the system takes as inputs the
        reference input `r` and the system or estimated state. If the
        keyword `integral_action` is specified, then an additional set of
        integrators is included in the control system (with the gain matrix
        `K` having the integral gains appended after the state gains).  If
        a gain scheduled controller is specified, the gain (proportional
        and integral) are evaluated using the scheduling variables
        specified by `gainsched_indices`.

    clsys : `NonlinearIOSystem`
        Input/output system representing the closed loop system.  This
        system takes as inputs the desired trajectory (x_d, u_d) and
        outputs the system state `x` and the applied input `u`
        (vertically stacked).

    Other Parameters
    ----------------
    control_indices : int, slice, or list of int or str, optional
        Specify the indices of the system inputs that should be determined
        by the state feedback controller.  If value is an integer `m`, the
        first `m` system inputs are used.  Otherwise, the value should be a
        slice or a list of indices.  The list of indices can be specified
        as either integer offsets or as system input signal names.  If not
        specified, defaults to the system inputs.

    state_indices : int, slice, or list of int or str, optional
        Specify the indices of the system (or estimator) outputs that should
        be used by the state feedback controller.  If value is an integer
        `n`, the first `n` system states are used.  Otherwise, the value
        should be a slice or a list of indices.  The list of indices can be
        specified as either integer offsets or as estimator/system output
        signal names.  If not specified, defaults to the system states.

    xd_labels, ud_labels, ref_labels : str or list of str, optional
        Set the name of the signals to use for the desired state and inputs
        or the reference inputs (for the 'refgain' design pattern).  If a
        single string is specified, it should be a format string using the
        variable `i` as an index.  Otherwise, a list of strings matching
        the size of x_d and u_d, respectively, should be used.
        Default is "xd[{i}]" for xd_labels and "ud[{i}]" for ud_labels.
        These settings can also be overridden using the `inputs` keyword.

    inputs, outputs, states : str, or list of str, optional
        List of strings that name the individual signals of the transformed
        system.  If not given, the inputs, outputs, and states are the same
        as the original system.

    name : string, optional
        System name. If unspecified, a generic name 'sys[id]' is generated
        with a unique integer id.

    params : dict, optional
        System parameter values.  By default, these will be copied from
        `sys` and `ctrl`, but can be overridden with this keyword.

    Examples
    --------
    >>> import control as ct
    >>> import numpy as np
    >>>
    >>> A = [[0, 1], [-0.5, -0.1]]
    >>> B = [[0], [1]]
    >>> C = np.eye(2)
    >>> D = np.zeros((2, 1))
    >>> sys = ct.ss(A, B, C, D)
    >>>
    >>> Q = np.eye(2)
    >>> R = np.eye(1)
    >>>
    >>> K, _, _ = ct.lqr(sys,Q,R)
    >>> ctrl, clsys = ct.create_statefbk_iosystem(sys, K)

    """
    # Make sure that we were passed an I/O system as an input
    if not isinstance(sys, NonlinearIOSystem):
        raise ControlArgument("Input system must be I/O system")

    # Process keywords
    params = sys.params if params is None else params
    controller_type = _process_legacy_keyword(
        kwargs, 'type', 'controller_type', controller_type)
    if kwargs:
        raise TypeError("unrecognized keywords: ", str(kwargs))

    # Check for consistency of positional parameters
    if feedfwd_gain is not None and feedfwd_pattern != 'refgain':
        raise ControlArgument(
            "feedfwd_gain specified but feedfwd_pattern != 'refgain'")

    # Figure out what inputs to the system to use
    control_indices = _process_indices(
        control_indices, 'control', sys.input_labels, sys.ninputs)
    sys_ninputs = len(control_indices)

    # Decide what system is going to pass the states to the controller
    if estimator is None:
        estimator = sys

    # Figure out what outputs (states) from the system/estimator to use
    state_indices = _process_indices(
        state_indices, 'state', estimator.state_labels, sys.nstates)
    sys_nstates = len(state_indices)

    # Make sure the system/estimator states are proper dimension
    if estimator.noutputs < sys_nstates:
        # If no estimator, make sure that the system has all states as outputs
        raise ControlArgument(
            ("system" if estimator == sys else "estimator") +
            " output must include the full state")
    elif estimator == sys:
        # Issue a warning if we can't verify state output
        if (isinstance(sys, NonlinearIOSystem) and
            not isinstance(sys, StateSpace) and sys.outfcn is not None) or \
           (isinstance(sys, StateSpace) and
            not (np.all(sys.C[np.ix_(state_indices, state_indices)] ==
                        np.eye(sys_nstates)) and
                 np.all(sys.D[state_indices, :] == 0))):
            warnings.warn("cannot verify system output is system state")

    # See whether we should implement integral action
    nintegrators = 0
    if integral_action is not None:
        if not isinstance(integral_action, np.ndarray):
            raise ControlArgument("Integral action must pass an array")

        C = np.atleast_2d(integral_action)
        if C.shape[1] != sys_nstates:
            raise ControlArgument(
                "Integral gain size must match system state size")
        nintegrators = C.shape[0]
    else:
        # Create a C matrix with no outputs, just in case update gets called
        C = np.zeros((0, sys_nstates))

    # Check to make sure that state feedback has the right shape
    if isinstance(gain, np.ndarray):
        K = gain
        if K.shape != (sys_ninputs, estimator.noutputs + nintegrators):
            raise ControlArgument(
                f'control gain must be an array of size {sys_ninputs}'
                f' x {sys_nstates}' +
                (f'+{nintegrators}' if nintegrators > 0 else ''))
        gainsched = False

    elif isinstance(gain, tuple):
        # Check for gain scheduled controller
        if len(gain) != 2:
            raise ControlArgument("gain must be a 2-tuple for gain scheduling")
        elif feedfwd_pattern != 'trajgen':
            raise NotImplementedError(
                "Gain scheduling is not implemented for pattern "
                f"'{feedfwd_pattern}'")
        gains, points = gain[0:2]

        # Stack gains and points if past as a list
        gains = np.stack(gains)
        points = np.stack(points)
        gainsched = True

    elif isinstance(gain, NonlinearIOSystem) and feedfwd_pattern != 'refgain':
        if controller_type not in ['iosystem', None]:
            raise ControlArgument(
                f"incompatible controller type '{controller_type}'")
        fbkctrl = gain
        controller_type = 'iosystem'
        gainsched = False

    else:
        raise ControlArgument("gain must be an array or a tuple")

    # Decide on the type of system to create
    if gainsched and controller_type == 'linear':
        raise ControlArgument(
            "controller_type 'linear' not allowed for"
            " gain scheduled controller")
    elif controller_type is None:
        controller_type = 'nonlinear' if gainsched else 'linear'
    elif controller_type not in {'linear', 'nonlinear', 'iosystem'}:
        raise ControlArgument(f"unknown controller_type '{controller_type}'")

    # Figure out the labels to use
    if feedfwd_pattern == 'trajgen':
        xd_labels = _process_labels(xd_labels, 'xd', [
            'xd[{i}]'.format(i=i) for i in range(sys_nstates)])
        ud_labels = _process_labels(ud_labels, 'ud', [
            'ud[{i}]'.format(i=i) for i in range(sys_ninputs)])

        # Create the signal and system names
        if inputs is None:
            inputs = xd_labels + ud_labels + estimator.output_labels
    elif feedfwd_pattern == 'refgain':
        ref_labels = _process_labels(ref_labels, 'r', [
            f'r[{i}]' for i in range(sys_ninputs)])
        if inputs is None:
            inputs = ref_labels + estimator.output_labels
    else:
        raise NotImplementedError(f"unknown pattern '{feedfwd_pattern}'")

    if outputs is None:
        outputs = [sys.input_labels[i] for i in control_indices]
    if states is None:
        states = nintegrators

    # Process gain scheduling variables, if present
    if gainsched:
        # Create a copy of the scheduling variable indices (default = xd)
        gainsched_indices = _process_indices(
            gainsched_indices, 'gainsched', inputs, sys_nstates)

        # If points is a 1D list, convert to 2D
        if points.ndim == 1:
            points = points.reshape(-1, 1)

        # Make sure the scheduling variable indices are the right length
        if len(gainsched_indices) != points.shape[1]:
            raise ControlArgument(
                "length of gainsched_indices must match dimension of"
                " scheduling variables")

        # Create interpolating function
        if points.shape[1] < 2:
            _interp = sp.interpolate.interp1d(
                points[:, 0], gains, axis=0, kind=gainsched_method)
            _nearest = sp.interpolate.interp1d(
                points[:, 0], gains, axis=0, kind='nearest')
        elif gainsched_method == 'nearest':
            _interp = sp.interpolate.NearestNDInterpolator(points, gains)
            def _nearest(mu):
                raise SystemError(f"could not find nearest gain at mu = {mu}")
        elif gainsched_method == 'linear':
            _interp = sp.interpolate.LinearNDInterpolator(points, gains)
            _nearest = sp.interpolate.NearestNDInterpolator(points, gains)
        elif gainsched_method == 'cubic':
            _interp = sp.interpolate.CloughTocher2DInterpolator(points, gains)
            _nearest = sp.interpolate.NearestNDInterpolator(points, gains)
        else:
            raise ControlArgument(
                f"unknown gain scheduling method '{gainsched_method}'")

        def _compute_gain(mu):
            K = _interp(mu)
            if np.isnan(K).any():
                K = _nearest(mu)
            return K

    # Define the controller system
    if controller_type == 'nonlinear' and feedfwd_pattern == 'trajgen':
        # Create an I/O system for the state feedback gains
        def _control_update(t, states, inputs, params):
            # Split input into desired state, nominal input, and current state
            xd_vec = inputs[0:sys_nstates]
            x_vec = inputs[-sys_nstates:]

            # Compute the integral error in the xy coordinates
            return C @ (x_vec - xd_vec)

        def _control_output(t, states, inputs, params):
            if gainsched:
                mu = inputs[gainsched_indices]
                K_ = _compute_gain(mu)
            else:
                K_ = params.get('K')

            # Split input into desired state, nominal input, and current state
            xd_vec = inputs[0:sys_nstates]
            ud_vec = inputs[sys_nstates:sys_nstates + sys_ninputs]
            x_vec = inputs[-sys_nstates:]

            # Compute the control law
            u = ud_vec - K_[:, 0:sys_nstates] @ (x_vec - xd_vec)
            if nintegrators > 0:
                u -= K_[:, sys_nstates:] @ states

            return u

        ctrl_params = {} if gainsched else {'K': K}
        ctrl = NonlinearIOSystem(
            _control_update, _control_output, name=name, inputs=inputs,
            outputs=outputs, states=states, params=ctrl_params)

    elif controller_type == 'iosystem' and feedfwd_pattern == 'trajgen':
        # Use the passed system to compute feedback compensation
        def _control_update(t, states, inputs, params):
            # Split input into desired state, nominal input, and current state
            xd_vec = inputs[0:sys_nstates]
            x_vec = inputs[-sys_nstates:]

            # Compute the integral error in the xy coordinates
            return fbkctrl.updfcn(t, states, (x_vec - xd_vec), params)

        def _control_output(t, states, inputs, params):
            # Split input into desired state, nominal input, and current state
            xd_vec = inputs[0:sys_nstates]
            ud_vec = inputs[sys_nstates:sys_nstates + sys_ninputs]
            x_vec = inputs[-sys_nstates:]

            # Compute the control law
            return ud_vec + fbkctrl.outfcn(t, states, (x_vec - xd_vec), params)

        # TODO: add a way to pass parameters
        ctrl = NonlinearIOSystem(
            _control_update, _control_output, name=name, inputs=inputs,
            outputs=outputs, states=fbkctrl.state_labels, dt=fbkctrl.dt)

    elif controller_type in 'linear' and feedfwd_pattern == 'trajgen':
        # Create the matrices implementing the controller
        if isctime(sys):
            # Continuous time: integrator
            A_lqr = np.zeros((C.shape[0], C.shape[0]))
        else:
            # Discrete time: summer
            A_lqr = np.eye(C.shape[0])
        B_lqr = np.hstack([-C, np.zeros((C.shape[0], sys_ninputs)), C])
        C_lqr = -K[:, sys_nstates:]
        D_lqr = np.hstack([
            K[:, 0:sys_nstates], np.eye(sys_ninputs), -K[:, 0:sys_nstates]
        ])

        ctrl = ss(
            A_lqr, B_lqr, C_lqr, D_lqr, dt=sys.dt, name=name,
            inputs=inputs, outputs=outputs, states=states)

    elif feedfwd_pattern == 'refgain':
        if controller_type not in ['linear', 'iosystem']:
            raise ControlArgument(
                "refgain design pattern only supports linear controllers")

        if feedfwd_gain is None:
            raise ControlArgument(
                "'feedfwd_gain' required for reference gain pattern")

        # Check to make sure the reference gain is valid
        Kf = np.atleast_2d(feedfwd_gain)
        if Kf.ndim != 2 or Kf.shape[0] != sys.ninputs or \
           Kf.shape[1] != sys.ninputs:
            raise ControlArgument("feedfwd_gain is not the right shape")

        # Create the matrices implementing the controller
        # [r, x]->[u]: u = k_f r - K_p x - K_i \int(C x - r)
        if isctime(sys):
            # Continuous time: integrator
            A_lqr = np.zeros((C.shape[0], C.shape[0]))
        else:
            # Discrete time: summer
            A_lqr = np.eye(C.shape[0])
        B_lqr = np.hstack([-np.eye(C.shape[0], sys_ninputs), C])
        C_lqr = -K[:, sys_nstates:]                     # integral gain (opt)
        D_lqr = np.hstack([Kf, -K])

        ctrl = ss(
            A_lqr, B_lqr, C_lqr, D_lqr, dt=sys.dt, name=name,
            inputs=inputs, outputs=outputs, states=states)

    else:
        raise ControlArgument(f"unknown controller_type '{controller_type}'")

    # Define the closed loop system
    inplist=inputs[:-sys.nstates]
    input_labels=inputs[:-sys.nstates]
    outlist=sys.output_labels + [sys.input_labels[i] for i in control_indices]
    output_labels=sys.output_labels + \
        [sys.input_labels[i] for i in control_indices]
    closed = interconnect(
        [sys, ctrl] if estimator == sys else [sys, ctrl, estimator],
        name=sys.name + "_" + ctrl.name, add_unused=True,
        inplist=inplist, inputs=input_labels,
        outlist=outlist, outputs=output_labels,
        params= ctrl.params | params
    )
    return ctrl, closed


def ctrb(A, B, t=None):
    """Controllability matrix.

    Parameters
    ----------
    A, B : array_like or string
        Dynamics and input matrix of the system.
    t : None or integer
        Maximum time horizon of the controllability matrix, max = A.shape[0].

    Returns
    -------
    C : 2D array
        Controllability matrix.

    Examples
    --------
    >>> G = ct.tf2ss([1], [1, 2, 3])
    >>> C = ct.ctrb(G.A, G.B)
    >>> np.linalg.matrix_rank(C)
    np.int64(2)

    """

    # Convert input parameters to matrices (if they aren't already)
    A = _ssmatrix(A, square=True, name="A")
    n = A.shape[0]

    B = _ssmatrix(B, axis=0, rows=n, name="B")
    m = B.shape[1]

    if t is None or t > n:
        t = n

    # Construct the controllability matrix
    ctrb = np.zeros((n, t * m))
    ctrb[:, :m] = B
    for k in range(1, t):
        ctrb[:, k * m:(k + 1) * m] = np.dot(A, ctrb[:, (k - 1) * m:k * m])

    return ctrb


def obsv(A, C, t=None):
    """Observability matrix.

    Parameters
    ----------
    A, C : array_like or string
        Dynamics and output matrix of the system.
    t : None or integer
        Maximum time horizon of the controllability matrix, max = A.shape[0].

    Returns
    -------
    O : 2D array
        Observability matrix.

    Examples
    --------
    >>> G = ct.tf2ss([1], [1, 2, 3])
    >>> C = ct.obsv(G.A, G.C)
    >>> np.linalg.matrix_rank(C)
    np.int64(2)

    """
    # Convert input parameters to matrices (if they aren't already)
    A = _ssmatrix(A, square=True, name="A")
    n = A.shape[0]

    C = _ssmatrix(C, cols=n, name="C")
    p = C.shape[0]

    if t is None or t > n:
        t = n

    # Construct the observability matrix
    obsv = np.zeros((t * p, n))
    obsv[:p, :] = C

    for k in range(1, t):
        obsv[k * p:(k + 1) * p, :] = np.dot(obsv[(k - 1) * p:k * p, :], A)

    return obsv


def gram(sys, type, method=None):
    """Gramian (controllability or observability).

    Parameters
    ----------
    sys : `StateSpace`
        System description.
    type : String
        Type of desired computation.  `type` is either 'c' (controllability)
        or 'o' (observability). To compute the Cholesky factors of Gramians
        use 'cf' (controllability) or 'of' (observability).
    method : str, optional
        Set the method used for computing the result.  Current methods are
        'slycot' and 'scipy'.  If set to None (default), try 'slycot' first
        and then 'scipy'.

    Returns
    -------
    gram : 2D array
        Gramian of system.

    Raises
    ------
    ValueError
        * If system is not instance of `StateSpace` class, or
        * if `type` is not 'c', 'o', 'cf' or 'of', or
        * if system is unstable (sys.A has eigenvalues not in left half plane).

    ControlSlycot
        If method is 'slycot' and slycot routine sb03md or sb03od
        cannot be found.

    Notes
    -----
    The 'scipy' method computes the Gramian by solving a Lyapunov
    equation and, for type 'cf'/'of', obtains the Cholesky factor from
    the computed Gramian.  The 'slycot' method computes the Cholesky
    factor directly without forming the Gramian (Hammarling's method,
    slycot routine sb03od), which is numerically more reliable for
    systems with nearly singular Gramians.

    Examples
    --------
    >>> G = ct.rss(4)
    >>> Wc = ct.gram(G, 'c')
    >>> Wo = ct.gram(G, 'o')
    >>> Rc = ct.gram(G, 'cf')  # where Wc = Rc' * Rc
    >>> Ro = ct.gram(G, 'of')  # where Wo = Ro' * Ro

    """

    # Check for ss system object
    if not isinstance(sys, statesp.StateSpace):
        raise ValueError("System must be StateSpace!")
    if type not in ['c', 'o', 'cf', 'of']:
        raise ValueError("That type is not supported!")

    # Check if system is continuous or discrete
    if sys.isctime():
        dico = 'C'

        # TODO: Check system is stable, perhaps a utility in ctrlutil.py
        # or a method of the StateSpace class?
        if np.any(np.linalg.eigvals(sys.A).real >= 0.0):
            raise ValueError("Oops, the system is unstable!")

    else:
        assert sys.isdtime()
        dico = 'D'

        if np.any(np.abs(sys.poles()) >= 1.):
            raise ValueError("Oops, the system is unstable!")

    # Decide what method to use
    method = _slycot_or_scipy(method)

    if method == 'scipy':
        # Compute the Gramian by solving a Lyapunov equation
        A = np.array(sys.A)
        if type in ('c', 'cf'):
            if dico == 'C':
                W = sp.linalg.solve_continuous_lyapunov(A, -sys.B @ sys.B.T)
            else:
                W = sp.linalg.solve_discrete_lyapunov(A, sys.B @ sys.B.T)
        else:
            if dico == 'C':
                W = sp.linalg.solve_continuous_lyapunov(A.T, -sys.C.T @ sys.C)
            else:
                W = sp.linalg.solve_discrete_lyapunov(A.T, sys.C.T @ sys.C)
        if type in ('cf', 'of'):
            # Upper triangular Cholesky factor R, with W = R^T R.  Note
            # that slycot's sb03od computes the factor directly without
            # forming W (Hammarling's method), which is numerically
            # better for systems with nearly singular Gramians.
            try:
                W = sp.linalg.cholesky(W)
            except np.linalg.LinAlgError:
                # W is numerically semi-definite: rounding in the Lyapunov
                # solve can push its smallest eigenvalues slightly negative
                # and Cholesky fails.  Recover a valid factor from the
                # symmetric eigendecomposition W = V diag(w) V^T, clipping
                # negative eigenvalues, then reduce to upper-triangular
                # form with nonnegative diagonal (Cholesky convention).
                w, V = sp.linalg.eigh(W)
                F = np.sqrt(np.clip(w, 0., None))[:, np.newaxis] * V.T
                W = np.linalg.qr(F, mode='r')
                W *= np.where(np.diag(W) < 0, -1., 1.)[:, np.newaxis]
        return _ssmatrix(W)

    if type == 'c' or type == 'o':
        # Compute Gramian by the Slycot routine sb03md
        # make sure Slycot is installed
        if sb03md is None:
            raise ControlSlycot("can't find slycot module sb03md")
        if type == 'c':
            tra = 'T'
            C = -sys.B @ sys.B.T
        elif type == 'o':
            tra = 'N'
            C = -sys.C.T @ sys.C
        n = sys.nstates
        U = np.zeros((n, n))
        A = np.array(sys.A)         # convert to NumPy array for slycot
        X, scale, sep, ferr, w = sb03md(
            n, C, A, U, dico, job='X', fact='N', trana=tra)
        gram = X
        return gram

    elif type == 'cf' or type == 'of':
        # Compute Cholesky factored Gramian from Slycot routine sb03od
        if sb03od is None:
            raise ControlSlycot("can't find slycot module sb03od")
        tra = 'N'
        n = sys.nstates
        Q = np.zeros((n, n))
        A = np.array(sys.A)         # convert to NumPy array for slycot
        if type == 'cf':
            m = sys.B.shape[1]
            B = np.zeros_like(A)
            B[0:m, 0:n] = sys.B.transpose()
            X, scale, w = sb03od(
                n, m, A.transpose(), Q, B, dico, fact='N', trans=tra)
        elif type == 'of':
            m = sys.C.shape[0]
            C = np.zeros_like(A)
            C[0:n, 0:m] = sys.C.transpose()
            X, scale, w = sb03od(
                n, m, A, Q, C.transpose(), dico, fact='N', trans=tra)
        gram = X
        return gram


# Short versions of functions
acker = place_acker
