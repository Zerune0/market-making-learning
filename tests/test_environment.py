import numpy as np
import pandas as pd


def test_numpy_reproducibility():
    a = np.random.default_rng(42).integers(0, 100, size=5)
    b = np.random.default_rng(42).integers(0, 100, size=5)
    assert np.array_equal(a, b)


def test_pandas_returns():
    prices = pd.Series([100.0, 110.0])
    assert np.isclose(prices.pct_change().iloc[-1], 0.1)
