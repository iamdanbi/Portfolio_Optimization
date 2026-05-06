"""
data.py
Download closing price data for the Magnificent 7 via yfinance
and construct the per-period return matrix R.
"""

import numpy as np
import yfinance as yf

TICKERS = ['AAPL', 'AMZN', 'GOOGL', 'META', 'MSFT', 'NVDA', 'TSLA']
START   = '2020-05-05'
END     = '2025-05-05'


def download_returns(
    tickers: list[str] = TICKERS,
    start: str = START,
    end: str = END,
) -> tuple[np.ndarray, list[str]]:
    """
    Download daily closing prices and compute per-period (daily) returns.

    Returns
    -------
    R : np.ndarray, shape (T, n)
        Per-period return matrix.  R[t, i] = fractional return of asset i on day t.
    tickers : list[str]
        Ticker symbols corresponding to columns of R.
    """
    data = yf.download(tickers, start=start, end=end)['Close']
    returns = data.pct_change().dropna()

    print("Annualized returns (250 trading days/year):")
    print((returns.mean() * 250).round(4).to_string())

    R = returns.values  # shape (T, n)
    return R, list(returns.columns)


if __name__ == '__main__':
    R, tickers = download_returns()
    print(f"\nReturn matrix shape: {R.shape}  (T={R.shape[0]}, n={R.shape[1]})")
