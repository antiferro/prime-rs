"""Plot of the cutoff function"""

import matplotlib.pyplot as plt
import numpy as np


def _main() -> None:
    for p in range(1, 9):
        d = np.linspace(0.0, 1.0, 256)
        u = (
            1
            - (p + 1) * (p + 2) / 2 * d**p
            + p * (p + 2) * d ** (p + 1)
            - p * (p + 1) / 2 * d ** (p + 2)
        )
        plt.plot(d, u, label=f"p = {p}")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    _main()
