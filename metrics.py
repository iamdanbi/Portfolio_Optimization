"""
metrics.py
Compute annualized return, annualized risk, and leverage for a given portfolio.

Assumes 250 trading days per year.
"""

import numpy as np

TRADING_DAYS = 250


def annualized_return(rho: float) -> float:
    """Annualized return from per-period target return rho."""
    return TRADING_DAYS * rho


def annualized_risk(R: np.ndarray, w: np.ndarray) -> float:
    """
    Annualized risk = sqrt(250) * std(Rw).

    Parameters
    ----------
    R : np.ndarray, shape (T, n)
    w : np.ndarray, shape (n, 1)
    """
    r = R @ w           # per-period portfolio returns, shape (T, 1)
    return np.sqrt(TRADING_DAYS) * np.std(r)


def leverage(w: np.ndarray) -> float:
    """L1 leverage: sum of absolute weights. L=1 => long-only portfolio."""
    return float(np.sum(np.abs(w)))


def naive_weights(n: int) -> np.ndarray:
    """Equal-weight (1/n) benchmark."""
    return np.ones((n, 1)) / n


def naive_return_risk(R: np.ndarray) -> tuple[float, float]:
    """Annualized return and risk for the equal-weight portfolio."""
    n = R.shape[1]
    w_naive = naive_weights(n)
    r_naive = R @ w_naive
    ret  = TRADING_DAYS * float(np.mean(r_naive))
    risk = np.sqrt(TRADING_DAYS) * float(np.std(r_naive))
    return ret, risk


if __name__ == '__main__':
    from data import download_returns
    from solver import build_kkt_matrix, solve
    from numpy.linalg import inv

    R, tickers = download_returns()
    M_inv = inv(build_kkt_matrix(R))

    rhos = [0.0004, 0.0008, 0.0016, 0.0032]
    print("\nOptimal annualized return-risk pairs:")
    for rho in rhos:
        w = solve(R, rho, M_inv)
        ret  = annualized_return(rho)
        risk = annualized_risk(R, w)
        lev  = leverage(w)
        print(f"  ({ret:.2f}, {risk:.3f}),  L={lev:.2f}")

    ret_n, risk_n = naive_return_risk(R)
    print(f"\nNaive (1/n) pair: ({ret_n:.3f}, {risk_n:.3f})")
