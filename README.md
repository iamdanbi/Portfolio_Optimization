# Portfolio Optimization via Convex Programming

Mean-variance portfolio optimization formulated as equality-constrained least squares, following Markowitz (1953). Implemented as part of KAIST EE523 Convex Optimization (Spring 2025).

## Problem

Given a return matrix $R \in \mathbb{R}^{T \times n}$ and a target per-period return $\rho$, find allocation weights $w \in \mathbb{R}^n$ that minimize return variance:

$$\min_w \|Rw - \rho \mathbf{1}_T\|^2 \quad \text{s.t.} \quad \begin{bmatrix} \mathbf{1}_T^\top R \\ \mathbf{1}_n^\top \end{bmatrix} w = \begin{bmatrix} T\rho \\ 1 \end{bmatrix}$$

The closed-form solution is obtained via the KKT equation — no iterative solver needed.

## Data

- **Assets:** Magnificent 7 — AAPL, AMZN, GOOGL, META, MSFT, NVDA, TSLA
- **Period:** 2020-05-05 → 2025-05-05 (daily closing prices via `yfinance`)
- **T ≈ 1258** trading days, **n = 7** assets

## Results

The optimized portfolio is compared against the naïve equal-weight (1/n) benchmark across four annualized target returns: 10%, 20%, 40%, 80%.

| Target return | Annualized risk | Leverage |
|---|---|---|
| 10% | ~0.25 | ~1.0 |
| 20% | ~0.25 | ~1.x |
| 40% | ~0.30 | ~x.x |
| 80% | ~0.55 | ~x.x |

*(Run the notebook to fill in exact values.)*

## Structure

```
portfolio-optimization/
├── README.md
├── requirements.txt
├── data.py          # download & prepare return matrix R
├── solver.py        # KKT closed-form solver
├── metrics.py       # annualized return, risk, leverage
├── plot.py          # efficient frontier + portfolio value plots
└── main.ipynb       # end-to-end notebook (runs everything)
```

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

## Reference

- Markowitz, H. (1953). Portfolio Selection. *Journal of Finance.*
- Boyd & Vandenberghe, *Convex Optimization*, Ch. 4 (equality-constrained LS).
