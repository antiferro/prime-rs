from math import exp, sqrt, tau

import numpy as np
import scipy.integrate as integrate


def _main() -> None:
    a = np.random.randn(1_000_000)
    a = a / (1 + np.exp(-a))
    a = a ** 2
    a = a.mean()
    a = 1 / np.sqrt(a)
    print(a)
    # OK, ~1.679

    def f(a) -> float:
        a = exp(-a ** 2 / 2) / sqrt(tau)
        a = a / (1 + exp(-a))
        a = a ** 2
        return a

    a, _ = integrate.quad(f, -100.0, 100.0)
    a = 1 / sqrt(a)
    print(a)
    # No

    def f(x) -> float:
        a = exp(-x ** 2 / 2) / sqrt(tau)
        a = a / (1 + exp(-a))
        a = a * x ** 2
        return a

    a, _ = integrate.quad(f, -100.0, 100.0)
    a = 1 / sqrt(a)
    print(a)
    # No

    # ???


if __name__ == "__main__":
    _main()
