# robust.py - tools for robust control
#
# Initial authors: Steve Brunton, Kevin Chen, Lauren Padilla
# Creation date: 24 Dec 2010

"""Robust control synthesis algorithms."""

import warnings

# External packages and modules
import numpy as np

from .exception import ControlArgument, ControlDimension, ControlSlycot
from .mateqn import _slycot_or_scipy
from .statesp import StateSpace


def h2syn(P, nmeas, ncon, method=None):
    """H2 control synthesis for plant P.

    Parameters
    ----------
    P : `StateSpace`
        Partitioned LTI plant (state-space system).
    nmeas : int
        Number of measurements (input to controller).
    ncon : int
        Number of control inputs (output from controller).
    method : str, optional
        Set the method used for computing the result.  Current methods are
        'slycot' and 'scipy'.  If set to None (default), try 'slycot' first
        and then 'scipy'.

    Returns
    -------
    K : `StateSpace`
        Controller to stabilize `P`.

    Raises
    ------
    ImportError
        If `method` = 'slycot' and slycot routine sb10hd is not loaded.

    See Also
    --------
    StateSpace

    Examples
    --------
    >>> # Unstable first order SISO system
    >>> G = ct.tf([1], [1, -1], inputs=['u'], outputs=['y'])
    >>> all(G.poles() < 0)  # Is G stable?
    False

    >>> # Create partitioned system with trivial unity systems
    >>> P11 = ct.tf([0], [1], inputs=['w'], outputs=['z'])
    >>> P12 = ct.tf([1], [1], inputs=['u'], outputs=['z'])
    >>> P21 = ct.tf([1], [1], inputs=['w'], outputs=['y'])
    >>> P22 = G
    >>> P = ct.interconnect([P11, P12, P21, P22],
    ...                     inplist=['w', 'u'], outlist=['z', 'y'])

    >>> # Synthesize H2 optimal stabilizing controller
    >>> K = ct.h2syn(P, nmeas=1, ncon=1)
    >>> T = ct.feedback(G, K, sign=1)
    >>> all(T.poles() < 0)  # Is T stable?
    True

    """
    # Check for ss system object, need a utility for this?

    # TODO: Check for continous or discrete, only continuous supported right now

    method = _slycot_or_scipy(method)
    if method == 'scipy':
        return _h2syn_scipy(P, nmeas, ncon)

    try:
        from slycot import sb10hd
    except ImportError:
        raise ControlSlycot("can't find slycot subroutine sb10hd")

    n = np.size(P.A, 0)
    m = np.size(P.B, 1)
    np_ = np.size(P.C, 0)
    out = sb10hd(n, m, np_, ncon, nmeas, P.A, P.B, P.C, P.D)
    Ak = out[0]
    Bk = out[1]
    Ck = out[2]
    Dk = out[3]

    K = StateSpace(Ak, Bk, Ck, Dk)

    return K


def _h2syn_partition(P, nmeas, ncon):
    """Extract and partition the matrices of plant P.

    Returns A, B1, B2, C1, C2, D11, D12, D21, D22, following the same
    partitioning as the SLICOT routines SB10HD/SB10AD: B2 is the last
    `ncon` columns of B and C2 is the last `nmeas` rows of C.
    """
    A = np.asarray(P.A, dtype=float)
    B = np.asarray(P.B, dtype=float)
    C = np.asarray(P.C, dtype=float)
    D = np.asarray(P.D, dtype=float)

    m = B.shape[1]
    np_ = C.shape[0]
    m1, m2 = m - ncon, ncon
    np1, np2 = np_ - nmeas, nmeas

    if m1 < 0 or np1 < 0 or m2 > np1 or np2 > m1:
        raise ControlDimension(
            "nmeas and ncon must satisfy 0 <= ncon <= noutputs - nmeas "
            "and 0 <= nmeas <= ninputs - ncon")

    B1, B2 = B[:, :m1], B[:, m1:]
    C1, C2 = C[:np1, :], C[np1:, :]
    D11, D12 = D[:np1, :m1], D[:np1, m1:]
    D21, D22 = D[np1:, :m1], D[np1:, m1:]

    return A, B1, B2, C1, C2, D11, D12, D21, D22


def _h2syn_scipy(P, nmeas, ncon):
    """H2 synthesis using scipy (SLICOT SB10HD equivalent).

    Implements the standard two-Riccati H2 solution with cross terms
    (Zhou, Doyle and Glover, "Robust and Optimal Control", Ch. 14),
    under the same assumptions as the SLICOT routine SB10HD:

    (A1) (A, B2) is stabilizable and (C2, A) is detectable;
    (A2) the block D11 of D is zero (D11 is ignored, as in SB10HD);
    (A3) D12 is full column rank and D21 is full row rank.

    As in SB10WD, a nonzero D22 is absorbed into the controller state
    matrix (loop shifting), so that the controller acts on the actual
    measurement y.
    """
    import scipy as sp

    A, B1, B2, C1, C2, D11, D12, D21, D22 = \
        _h2syn_partition(P, nmeas, ncon)
    m2, np2 = ncon, nmeas

    # Check the rank conditions on D12 and D21 (SB10HD INFO = 1, 2)
    tol = np.sqrt(np.finfo(float).eps)
    s12 = sp.linalg.svdvals(D12)
    if s12.size < m2 or s12[m2-1] <= tol * s12[0]:
        raise ControlArgument("D12 must be full column rank")
    s21 = sp.linalg.svdvals(D21)
    if s21.size < np2 or s21[np2-1] <= tol * s21[0]:
        raise ControlArgument("D21 must be full row rank")

    R12 = D12.T @ D12
    R21 = D21 @ D21.T

    # X-Riccati equation (state feedback), with cross term C1'*D12
    try:
        X = sp.linalg.solve_continuous_are(
            A, B2, C1.T @ C1, R12, s=C1.T @ D12)
    except np.linalg.LinAlgError:
        raise ControlArgument("X-Riccati equation was not solved "
                              "successfully") from None
    F2 = -np.linalg.solve(R12, B2.T @ X + D12.T @ C1)

    # Y-Riccati equation (output injection), with cross term B1*D21'
    try:
        Y = sp.linalg.solve_continuous_are(
            A.T, C2.T, B1 @ B1.T, R21, s=B1 @ D21.T)
    except np.linalg.LinAlgError:
        raise ControlArgument("Y-Riccati equation was not solved "
                              "successfully") from None
    L2 = -np.linalg.solve(R21, (Y @ C2.T + B1 @ D21.T).T).T

    # Controller (SB10WD): AK = A + B2*F2 + L2*C2 + L2*D22*F2,
    # BK = -L2, CK = F2, DK = 0
    Ak = A + B2 @ F2 + L2 @ C2 + L2 @ D22 @ F2
    Bk = -L2
    Ck = F2
    Dk = np.zeros((m2, np2))

    return StateSpace(Ak, Bk, Ck, Dk)


def hinfsyn(P, nmeas, ncon, method=None):
    # TODO: document significance of rcond
    """H-infinity control synthesis for plant P.

    Parameters
    ----------
    P : `StateSpace`
        Partitioned LTI plant (state-space system).
    nmeas : int
        Number of measurements (input to controller).
    ncon : int
        Number of control inputs (output from controller).
    method : str, optional
        Set the method used for computing the result.  Current methods are
        'slycot' and 'scipy'.  If set to None (default), try 'slycot' first
        and then 'scipy'.

    Returns
    -------
    K : `StateSpace`
        Controller to stabilize `P`.
    CL : `StateSpace`
        Closed loop system.
    gam : float
        Infinity norm of closed loop system.
    rcond : list
        4-vector, reciprocal condition estimates of:
            1: control transformation matrix
            2: measurement transformation matrix
            3: X-Riccati equation
            4: Y-Riccati equation

    Raises
    ------
    ImportError
        If `method` = 'slycot' and slycot routine sb10ad is not loaded.

    See Also
    --------
    StateSpace

    Examples
    --------
    >>> # Unstable first order SISO system
    >>> G = ct.tf([1], [1,-1], inputs=['u'], outputs=['y'])
    >>> all(G.poles() < 0)
    False

    >>> # Create partitioned system with trivial unity systems
    >>> P11 = ct.tf([0], [1], inputs=['w'], outputs=['z'])
    >>> P12 = ct.tf([1], [1], inputs=['u'], outputs=['z'])
    >>> P21 = ct.tf([1], [1], inputs=['w'], outputs=['y'])
    >>> P22 = G
    >>> P = ct.interconnect([P11, P12, P21, P22], inplist=['w', 'u'], outlist=['z', 'y'])

    >>> # Synthesize Hinf optimal stabilizing controller
    >>> K, CL, gam, rcond = ct.hinfsyn(P, nmeas=1, ncon=1)
    >>> T = ct.feedback(G, K, sign=1)
    >>> all(T.poles() < 0)
    True

    """

    # Check for ss system object, need a utility for this?

    # TODO: Check for continous or discrete, only continuous supported right now

    method = _slycot_or_scipy(method)
    if method == 'scipy':
        return _hinfsyn_scipy(P, nmeas, ncon)

    try:
        from slycot import sb10ad
    except ImportError:
        raise ControlSlycot("can't find slycot subroutine sb10ad")

    n = np.size(P.A, 0)
    m = np.size(P.B, 1)
    np_ = np.size(P.C, 0)
    gamma = 1.e100
    out = sb10ad(n, m, np_, ncon, nmeas, gamma, P.A, P.B, P.C, P.D)
    gam = out[0]
    Ak = out[1]
    Bk = out[2]
    Ck = out[3]
    Dk = out[4]
    Ac = out[5]
    Bc = out[6]
    Cc = out[7]
    Dc = out[8]
    rcond = out[9]

    K = StateSpace(Ak, Bk, Ck, Dk)
    CL = StateSpace(Ac, Bc, Cc, Dc)

    return K, CL, gam, rcond


def _hinfsyn_scipy(P, nmeas, ncon, gtol=1e-9):
    """H-infinity synthesis using scipy (SLICOT SB10AD equivalent).

    Computes the central (DGKF) H-infinity controller using the
    Glover and Doyle 1988 formulas, following the same algorithm as
    the SLICOT routines SB10AD/SB10PD/SB10QD/SB10RD:

    1. Transform the plant so that D12 = [0; I] and D21 = [0, I]
       (SVD-based input/output scalings Tu, Ty; SB10PD).
    2. Bisect on gamma.  A value of gamma is accepted if the X- and
       Y-Riccati equations have stabilizing solutions, all controller
       formula factorizations succeed, and the resulting closed-loop
       system is stable (the same acceptance criterion as SB10AD's
       gamma iteration).
    3. Build the central controller at the smallest accepted gamma
       (SB10QD/SB10RD), transform it back through Tu/Ty, and close
       the loop with a linear fractional transformation.

    The bisection is run to a relative tolerance `gtol` and the
    returned gamma is the smallest gamma found to be feasible (i.e.,
    slightly above the estimated optimum), as in SB10AD.

    The returned `rcond` contains cheap estimates of the reciprocal
    condition numbers documented for SB10AD: rcond[0] and rcond[1]
    are the reciprocal condition numbers of the control and
    measurement transformations (singular value ratios of D12 and
    D21, the same quantities as in SB10PD), while rcond[2] and
    rcond[3] are rough proxies for the conditioning of the X- and
    Y-Riccati equations, computed as 1/cond(I + X) and 1/cond(I + Y).
    They are not the (expensive) separation-based estimates that
    SLICOT computes.
    """
    import scipy as sp

    A, B1, B2, C1, C2, D11, D12, D21, D22 = \
        _h2syn_partition(P, nmeas, ncon)
    n = A.shape[0]
    m1, m2 = B1.shape[1], ncon
    np1, np2 = C1.shape[0], nmeas
    if min(n, m1, m2, np1, np2) == 0:
        raise ControlArgument(
            "scipy-based hinfsyn requires at least one state, "
            "disturbance input, control input, performance output "
            "and measurement output")

    eps = np.finfo(float).eps
    tol = np.sqrt(eps)

    # --- Scale the system so that D12 = [0; I], D21 = [0, I] (SB10PD) ---
    U12, s12, V12t = np.linalg.svd(D12)
    if s12.size < m2 or s12[m2-1] <= tol * s12[0]:
        raise ControlArgument("D12 must be full column rank")
    U21, s21, V21t = np.linalg.svd(D21)
    if s21.size < np2 or s21[np2-1] <= tol * s21[0]:
        raise ControlArgument("D21 must be full row rank")

    # Check that the plant has no invariant zeros on the imaginary axis
    # at omega = 0 (SB10PD INFO = 1, 2; SB10AD assumptions A3, A4)
    s = sp.linalg.svdvals(np.block([[A, B2], [C1, D12]]))
    if s[n + m2 - 1] <= eps * s[0]:
        raise ControlArgument(
            "[A, B2; C1, D12] does not have full column rank at s = 0")
    s = sp.linalg.svdvals(np.block([[A, B1], [C2, D21]]))
    if s[n + np2 - 1] <= eps * s[0]:
        raise ControlArgument(
            "[A, B1; C2, D21] does not have full row rank at s = 0")

    nd1, nd2 = np1 - m2, m1 - np2

    # Q12 reorders the left singular vectors of D12 so that
    # Q12' @ D12 @ Tu = [0; I]; similarly D21 @ Q21' with Ty.
    Q12 = np.hstack([U12[:, m2:], U12[:, :m2]])
    Tu = V12t.T / s12               # Tu = V12 @ diag(1/s12)
    Q21 = np.vstack([V21t[np2:, :], V21t[:np2, :]])
    Ty = (U21 / s21).T              # Ty = diag(1/s21) @ U21'

    B1s = B1 @ Q21.T
    B2s = B2 @ Tu
    C1s = Q12.T @ C1
    C2s = Ty @ C2
    D11s = Q12.T @ D11 @ Q21.T

    Bs = np.hstack([B1s, B2s])
    Cs = np.vstack([C1s, C2s])
    # scaled [D11, D12] and [D11; D21]
    D1col = np.hstack(
        [D11s, np.vstack([np.zeros((nd1, m2)), np.eye(m2)])])
    D1row = np.vstack(
        [D11s, np.hstack([np.zeros((np2, nd2)), np.eye(np2)])])

    # Lower bound for gamma (SB10AD): max singular values of the
    # [D1111, D1112] and [D1111; D1121] blocks of the scaled D11
    gamma_min = 0.0
    if nd1 > 0:
        gamma_min = max(gamma_min, sp.linalg.svdvals(D11s[:nd1, :])[0])
    if nd2 > 0:
        gamma_min = max(gamma_min, sp.linalg.svdvals(D11s[:, :nd2])[0])

    def _try_gamma(gamma):
        """Central controller at given gamma, or None if infeasible."""
        try:
            # --- X- and Y-Riccati equations (SB10QD) ---
            # R = [D11, D12]'[D11, D12] - diag(gamma^2 I_m1, 0)
            R = D1col.T @ D1col
            R[:m1, :m1] -= gamma**2 * np.eye(m1)
            if 1 / np.linalg.cond(R) < eps:
                return None
            X = sp.linalg.solve_continuous_are(
                A, Bs, C1s.T @ C1s, R, s=C1s.T @ D1col)
            F = -np.linalg.solve(R, D1col.T @ C1s + Bs.T @ X)

            # RT = [D11; D21][D11; D21]' - diag(gamma^2 I_np1, 0)
            RT = D1row @ D1row.T
            RT[:np1, :np1] -= gamma**2 * np.eye(np1)
            if 1 / np.linalg.cond(RT) < eps:
                return None
            Y = sp.linalg.solve_continuous_are(
                A.T, Cs.T, B1s @ B1s.T, RT, s=B1s @ D1row.T)
            H = -np.linalg.solve(RT, (B1s @ D1row.T + Y @ Cs.T).T).T

            # --- Controller formulas (SB10RD) ---
            F12, F2 = F[nd2:m1, :], F[m1:, :]
            H12, H2 = H[:, nd1:np1], H[:, np1:]
            D1111 = D11s[:nd1, :nd2]
            D1112 = D11s[:nd1, nd2:]
            D1121 = D11s[nd1:, :nd2]
            D1122 = D11s[nd1:, nd2:]

            D11hat = -D1122.copy()
            D21hat_sq = np.eye(np2)
            D12hat_sq = np.eye(m2)
            if nd1 > 0 and nd2 > 0:
                gdum1 = gamma**2 * np.eye(nd1) - D1111 @ D1111.T
                if 1 / np.linalg.cond(gdum1) < eps:
                    return None
                gd1_D1112 = np.linalg.solve(gdum1, D1112)
                D11hat -= D1121 @ D1111.T @ gd1_D1112
                D21hat_sq -= D1112.T @ gd1_D1112
                gdum2 = gamma**2 * np.eye(nd2) - D1111.T @ D1111
                if 1 / np.linalg.cond(gdum2) < eps:
                    return None
                D12hat_sq -= D1121 @ np.linalg.solve(gdum2, D1121.T)
            elif nd1 > 0:
                D21hat_sq -= D1112.T @ D1112 / gamma**2
            elif nd2 > 0:
                D12hat_sq -= D1121 @ D1121.T / gamma**2
            # Cholesky factors; raises LinAlgError if not pos. definite
            D21hat = sp.linalg.cholesky(D21hat_sq, lower=False)
            D12hat = sp.linalg.cholesky(D12hat_sq, lower=True)

            Zbar = np.eye(n) - Y @ X / gamma**2
            if 1 / np.linalg.cond(Zbar) < eps:
                return None
            Zinv = np.linalg.inv(Zbar)

            C2F12Z = (C2s + F12) @ Zinv
            C1hat = F2 @ Zinv - D11hat @ C2F12Z
            Chat_top = Tu @ C1hat
            Chat_bot = -D21hat @ C2F12Z
            Chat = np.vstack([Chat_top, Chat_bot])
            B2H12 = B2s + H12
            Ahat = A + H @ Cs + B2H12 @ C1hat
            B1hat = -H2 + B2H12 @ D11hat
            Bhat1 = B1hat @ Ty
            Dk0 = Tu @ D11hat @ Ty

            # Absorb a nonzero D22 (SB10RD)
            Pm = np.eye(m2) + Dk0 @ D22
            Qm = np.eye(np2) + D22 @ Dk0
            if 1 / np.linalg.cond(Pm) < eps:
                return None
            Ck = np.linalg.solve(Pm, Chat_top)
            A1 = np.linalg.solve(Qm, D22)
            Qinv = np.linalg.inv(Qm)
            Tyinv = np.linalg.inv(Ty)
            A2 = (Tyinv - Qinv @ Tyinv
                  - A1 @ Tu @ D11hat) @ D21hat
            Ak = Ahat - Bhat1 @ np.hstack([A1, A2]) @ Chat
            Bk = Bhat1 @ Qinv
            Dk = Dk0 @ Qinv

            K = StateSpace(Ak, Bk, Ck, Dk)
            CL = P.lft(K)
            # Accept gamma only if the closed loop is stable (SB10AD)
            if np.max(np.real(np.linalg.eigvals(CL.A))) >= 0:
                return None
        except (np.linalg.LinAlgError, sp.linalg.LinAlgError, ValueError):
            return None

        rcond_x = 1 / np.linalg.cond(np.eye(n) + X)
        rcond_y = 1 / np.linalg.cond(np.eye(n) + Y)
        return K, CL, rcond_x, rcond_y

    # --- Gamma iteration (SB10AD, bisection mode) ---
    # Find a feasible upper bound for gamma
    gam_hi = max(1.0, 2 * gamma_min)
    best = None
    for _ in range(60):
        best = _try_gamma(gam_hi)
        if best is not None:
            break
        gam_hi *= 4
    if best is None:
        raise ControlArgument(
            "could not find a stabilizing H-infinity controller")

    # Bisect down towards gamma_min; keep the smallest feasible gamma
    gam_lo = gamma_min
    while gam_hi - gam_lo > gtol * max(gam_hi, 1.0):
        gam = (gam_lo + gam_hi) / 2
        result = _try_gamma(gam)
        if result is not None:
            gam_hi, best = gam, result
        else:
            gam_lo = gam

    K, CL, rcond_x, rcond_y = best
    rcond = np.array(
        [s12[m2-1] / s12[0], s21[np2-1] / s21[0], rcond_x, rcond_y])

    return K, CL, gam_hi, rcond


def _size_as_needed(w, wname, n):
    """Convert LTI object to appropriately sized StateSpace object.

    Intended for use in .robust only

    Parameters
    ----------
    w: None, 1x1 LTI object, or mxn LTI object
    wname: name of w, for error message
    n: number of inputs to w

    Returns
    -------
    w_: processed weighting function, a `StateSpace` object:
        - if w is None, empty `StateSpace` object
        - if w is scalar, w_ will be w * eye(n)
        - otherwise, w as `StateSpace` object

    Raises
    ------
    ValueError
        If w is not None or scalar, and does not have n inputs.

    See Also
    --------
    augw

    """
    from . import append, ss
    if w is not None:
        if not isinstance(w, StateSpace):
            w = ss(w)
        if 1 == w.ninputs and 1 == w.noutputs:
            w = append(*(w,) * n)
        else:
            if w.ninputs != n:
                msg = ("{}: weighting function has {} inputs, expected {}".
                       format(wname, w.ninputs, n))
                raise ValueError(msg)
    else:
        w = ss([], [], [], [])
    return w


def augw(g, w1=None, w2=None, w3=None):
    """Augment plant for mixed sensitivity problem.

    If a weighting is None, no augmentation is done for it.  At least
    one weighting must not be None.

    If a weighting w is scalar, it will be replaced by I*w, where I is
    ny-by-ny for `w1` and `w3`, and nu-by-nu for `w2`.

    Parameters
    ----------
    g : LTI object, ny-by-nu
        Plant.
    w1 : None, scalar, or k1-by-ny LTI object
        Weighting on S.
    w2 : None, scalar, or k2-by-nu LTI object
        Weighting on KS.
    w3 : None, scalar, or k3-by-ny LTI object
        Weighting on T.

    Returns
    -------
    p : `StateSpace`
        Plant augmented with weightings, suitable for submission to
        `hinfsyn` or `h2syn`.

    Raises
    ------
    ValueError
        If all weightings are None.

    See Also
    --------
    h2syn, hinfsyn, mixsyn

    """

    from . import append, connect, ss

    if w1 is None and w2 is None and w3 is None:
        raise ValueError("At least one weighting must not be None")
    ny = g.noutputs
    nu = g.ninputs

    w1, w2, w3 = [_size_as_needed(w, wname, n)
                  for w, wname, n in zip((w1, w2, w3),
                                         ('w1', 'w2', 'w3'),
                                         (ny, nu, ny))]

    if not isinstance(g, StateSpace):
        g = ss(g)

    #       w         u
    #  z1 [ w1   |   -w1*g  ]
    #  z2 [ 0    |    w2    ]
    #  z3 [ 0    |    w3*g  ]
    #     [------+--------- ]
    #  v  [ I    |    -g    ]

    # error summer: inputs are -y and r=w
    Ie = ss([], [], [], np.eye(ny))
    # control: needed to "distribute" control input
    Iu = ss([], [], [], np.eye(nu))

    sysall = append(w1, w2, w3, Ie, g, Iu)

    niw1 = w1.ninputs
    niw2 = w2.ninputs
    niw3 = w3.ninputs

    now1 = w1.noutputs
    now2 = w2.noutputs
    now3 = w3.noutputs

    q = np.zeros((niw1 + niw2 + niw3 + ny + nu, 2))
    q[:, 0] = np.arange(1, q.shape[0] + 1)

    # Ie -> w1
    q[:niw1, 1] = np.arange(1 + now1 + now2 + now3,
                            1 + now1 + now2 + now3 + niw1)

    # Iu -> w2
    q[niw1:niw1 + niw2, 1] = np.arange(1 + now1 + now2 + now3 + 2 * ny,
                                       1 + now1 + now2 + now3 + 2 * ny + niw2)

    # y -> w3
    q[niw1 + niw2:niw1 + niw2 + niw3, 1] = np.arange(
        1 + now1 + now2 + now3 + ny, 1 + now1 + now2 + now3 + ny + niw3)

    # -y -> Iy; note the leading -
    q[niw1 + niw2 + niw3:niw1 + niw2 + niw3 + ny, 1] = -np.arange(
        1 + now1 + now2 + now3 + ny, 1 + now1 + now2 + now3 + 2 * ny)

    # Iu -> G
    q[niw1 + niw2 + niw3 + ny:niw1 + niw2 + niw3 + ny + nu, 1] = np.arange(
        1 + now1 + now2 + now3 + 2 * ny,
        1 + now1 + now2 + now3 + 2 * ny + nu)

    # input indices: to Ie and Iu
    ii = np.hstack((np.arange(1 + now1 + now2 + now3,
                              1 + now1 + now2 + now3 + ny),
                    np.arange(1 + now1 + now2 + now3 + ny + nu,
                              1 + now1 + now2 + now3 + ny + nu + nu)))

    # output indices
    oi = np.arange(1, 1 + now1 + now2 + now3 + ny)

    # Filter out known warning due to use of connect
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', message="`connect`", category=DeprecationWarning)

        p = connect(sysall, q, ii, oi)

    return p


def mixsyn(g, w1=None, w2=None, w3=None):
    """Mixed-sensitivity H-infinity synthesis.

    mixsyn(g,w1,w2,w3) -> k,cl,info

    Parameters
    ----------
    g : LTI
        The plant for which controller must be synthesized.
    w1 : None, or scalar or k1-by-ny LTI
        Weighting on S = (1+G*K)**-1.
    w2 : None, or scalar or k2-by-nu LTI
        Weighting on K*S.
    w3 : None, or scalar or k3-by-ny LTI
        Weighting on T = G*K*(1+G*K)**-1.

    Returns
    -------
    k : `StateSpace`
        Synthesized controller.
    cl : `StateSpace`
        Closed system mapping evaluation inputs to evaluation outputs.

        Let p be the augmented plant, with::

            [z] = [p11 p12] [w]
            [y]   [p21   g] [u]

        then cl is the system from w -> z with u = -k*y.
    info : tuple
        Two-tuple (`gamma`, `rcond`) containing additional information:
            - `gamma` (scalar): H-infinity norm of cl.
            - `rcond` (array): Estimates of reciprocal condition numbers
               computed during synthesis.  See hinfsyn for details.

    See Also
    --------
    hinfsyn, augw

    Notes
    -----
    If a weighting w is scalar, it will be replaced by I*w, where I is
    ny-by-ny for `w1` and `w3`, and nu-by-nu for `w2`.

    """
    nmeas = g.noutputs
    ncon = g.ninputs
    p = augw(g, w1, w2, w3)

    k, cl, gamma, rcond = hinfsyn(p, nmeas, ncon)
    info = gamma, rcond
    return k, cl, info
