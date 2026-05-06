"""
solver.py
Closed-form solution to the equality-constrained LS portfolio problem
via the KKT equation.

Problem
-------
    min_w  ||Rw - rho * 1_T||^2
    s.t.   [1_T^T R ] w = [T * rho]
           [1_n^T   ]     [  1    ]

KKT system (n+2 x n+2 linear system)
--------------------------------------
    [2R^T R    R^T 1_T   1_n] [w*]   [2 rho R^T 1_T]
    [1_T^T R   0         0  ] [ z] = [    T * rho   ]
    [1_n^T     0         0  ]        [       1      ]
"""

import numpy as np
from numpy.linalg import inv


def build_kkt_matrix(R: np.ndarray) -> np.ndarray:
    """
    Build the (n+2) x (n+2) KKT matrix M.
    Only needs to be computed once for a given R.
    """
    T, n = R.shape
    ones_T = np.ones((T, 1))
    ones_n = np.ones((n, 1))

    M = np.block([
        [2 * R.T @ R,      R.T @ ones_T,  ones_n],
        [ones_T.T @ R,     np.zeros((1, 1)), np.zeros((1, 1))],
        [ones_n.T,         np.zeros((1, 1)), np.zeros((1, 1))],
    ])
    return M


def solve(R: np.ndarray, rho: float, M_inv: np.ndarray | None = None) -> np.ndarray:
    """
    Solve for optimal allocation weights w* given target per-period return rho.

    Parameters
    ----------
    R     : np.ndarray, shape (T, n)  — per-period return matrix
    rho   : float                     — target average per-period return
    M_inv : np.ndarray, optional      — pre-computed inverse of KKT matrix (saves time
                                        when solving for multiple rho values)

    Returns
    -------
    w_star : np.ndarray, shape (n, 1) — optimal allocation weights
    """
    T, n = R.shape
    ones_T = np.ones((T, 1))
    ones_n = np.ones((n, 1))

    if M_inv is None:
        M_inv = inv(build_kkt_matrix(R))

    rhs = np.vstack([
        2 * rho * R.T @ ones_T,   # shape (n, 1)
        [[T * rho]],               # shape (1, 1)
        [[1.0]],                   # shape (1, 1)
    ])

    solution = M_inv @ rhs
    w_star = solution[:n]          # first n entries are w*
    return w_star


if __name__ == '__main__':
    from data import download_returns

    R, tickers = download_returns()
    M = build_kkt_matrix(R)
    M_inv = inv(M)

    rhos = [0.0004, 0.0008, 0.0016, 0.0032]
    print("\nOptimal weights per target return:")
    for rho in rhos:
        w = solve(R, rho, M_inv)
        print(f"  rho={rho}  ->  w = {w.flatten().round(3)}")
