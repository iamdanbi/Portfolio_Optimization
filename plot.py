"""
plot.py
Two plots:
  1. Efficient frontier — annualized return vs. annualized risk
  2. Portfolio value evolution V_t over time (V_1 = $100k)
"""

import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv

from data import download_returns
from solver import build_kkt_matrix, solve
from metrics import (
    annualized_return, annualized_risk,
    naive_weights, naive_return_risk,
    TRADING_DAYS,
)

RHOS = [0.0004, 0.0008, 0.0016, 0.0032]
V1   = 100_000   # initial portfolio value ($100k)


def plot_frontier(R: np.ndarray, M_inv: np.ndarray, save: bool = False) -> None:
    """Plot the return-risk efficient frontier vs. 1/n benchmark."""
    risks_opt, returns_opt = [], []

    for rho in RHOS:
        w = solve(R, rho, M_inv)
        returns_opt.append(annualized_return(rho))
        risks_opt.append(annualized_risk(R, w))

    ret_n, risk_n = naive_return_risk(R)

    plt.figure(figsize=(5, 5), dpi=150)
    plt.plot(risks_opt, returns_opt, marker='o', label='Optimal portfolio')
    plt.scatter(risk_n, ret_n, color='red', zorder=5, label=r'$\frac{1}{n}$-rule')
    plt.xlabel(r'annualized risk ($\sqrt{250}\,\mathrm{std}(r)$)')
    plt.ylabel(r'annualized return ($250\rho$)')
    plt.legend()
    plt.tight_layout()
    if save:
        plt.savefig('frontier.png', dpi=150)
    plt.show()


def plot_portfolio_value(R: np.ndarray, M_inv: np.ndarray, save: bool = False) -> None:
    """Plot portfolio value V_t over time for each target return and 1/n."""
    T, n = R.shape

    plt.figure(figsize=(5, 5), dpi=150)

    for rho in RHOS:
        w = solve(R, rho, M_inv)
        r = R @ w                           # per-period returns, shape (T, 1)
        V = V1 * np.cumprod(1 + r)         # cumulative portfolio value
        label = f'${TRADING_DAYS * rho * 100:.0f}\\%$'
        plt.plot(np.arange(1, T + 1), V, label=label)

    w_naive = naive_weights(n)
    r_naive  = R @ w_naive
    V_naive  = V1 * np.cumprod(1 + r_naive)
    plt.plot(np.arange(1, T + 1), V_naive, 'k--', label=r'$\frac{1}{n}$-rule')

    plt.xlabel('day')
    plt.ylabel(r'portfolio value $V_t$ (\$100k)')
    plt.legend()
    plt.tight_layout()
    if save:
        plt.savefig('portfolio_value.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    R, _ = download_returns()
    M_inv = inv(build_kkt_matrix(R))
    plot_frontier(R, M_inv, save=True)
    plot_portfolio_value(R, M_inv, save=True)
