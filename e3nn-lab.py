"""Play with e3nn!"""

# https://docs.e3nn.org/en/stable/api/o3/o3_wigner.html#e3nn.o3.wigner_3j
# https://molssi-ai.github.io/e3nn-course/notebooks/03a_tensor_products_theory.html

from math import factorial, sqrt

from e3nn.o3 import wigner_3j # Use latest e3nn (not 0.4.4) otherwise I'll get UnpicklingError.
import torch


def _main() -> None:
    for l3 in range(8):
        for l2 in range(8):
            for l1 in range(abs(l2 - l3), l2 + l3 + 1):
                c = wigner_3j(l1, l2, l3)

                assert c.shape == torch.Size([2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1])

                assert abs(torch.einsum("ijk,ijk->", c, c).item() - 1.0) < 1e-6

                assert torch.all((c - torch.einsum("jki->ijk", wigner_3j(l2, l3, l1))).abs() < 1e-6)
                assert torch.all((c - torch.einsum("kij->ijk", wigner_3j(l3, l1, l2))).abs() < 1e-6)
    
    # print(wigner_3j(0, 1, 2))  # AssertionError

    # print(wigner_3j(1, 1, 2))
    # print(wigner_3j(1, 2, 1))
    # wigner_3j(1, 1, 2)[1, a, b] <-> wigner_3j(1, 2, 1)[1, b, a]

    # abs(l2 - l3) <= l1 <= l2 + l3

    # print(wigner_3j(0, 0, 0))  # [[[1.]]]
    # print(wigner_3j(1, 0, 1))  # [[I_3x3 * 1/sqrt(3)]]
    # print(wigner_3j(2, 0, 2))  # [[I_5x5 * 1/sqrt(5)]]
    # print(wigner_3j(3, 0, 3))  # [[I_7x7 * 1/sqrt(7)]]

    # print(wigner_3j(0, 1, 1))  # [[I_3x3 * 1/sqrt(3)]]

    # print(wigner_3j(1, 1, 1))
    # [[ .  .  .
    #    .  . +A
    #    . -A  .],
    #    
    #  [ .  . -A
    #    .  .  .
    #   +A  .  .],
    #   
    #  [ .  A  .
    #   -A  .  .
    #    .  .  .]]
    # Where A = 1/sqrt(6).
    # It looks like outer product.

    # print(wigner_3j(2, 1, 1))
    # [[ .  . +A
    #    .  .  .
    #   +A  .  .],
    #
    #  [ . +A  .
    #   +A  .  .
    #    .  .  .],
    #
    #  [-B  .  .
    #    . 2B .
    #    .  . -B],
    #
    #  [ .  .  .
    #    .  . +A
    #    . +A  .],
    #
    #  [-A  .  .
    #    .  .  .
    #    .  . +A],
    # Where A = 1/sqrt(10) and B = 1/sqrt(30).

    # print(sqre(wigner_3j(3, 1, 3)))

    # my_wigner_3j(2, 1, 1)


def sqre(tensor):
    # Take square and then reciprocal!
    #
    # a -> 1/a^2 so if a = 1/sqrt(b) then a -> b
    # Sign will be lost by squaring so I add tensor.sign later.

    return 1 / (tensor * tensor) * (tensor.sign())


# def my_wigner_3j(l1, l2, l3):
def my_wigner_3j(j3, j1, j2):
    a = []
    for m1 in range(-j1, j1 + 1):
        for m2 in range(-j2, j2 + 1):
            for m3 in range(-j3, j3 + 1):
                element = get_element(j1, j2, j3, m1, m2, m3)
                a.append(element)

    a = torch.tensor(a)
    a = a.reshape(2 * j3 + 1, 2 * j1 + 1, 2 * j2 + 1)

    print(a)
    print(wigner_3j(j3, j1, j2))


def get_element(l1, l2, l3, m1, m2, m3):
    # Based on the formula on
    # https://en.wikipedia.org/wiki/3-j_symbol

    if m1 + m2 + m3 != 0:
        return 0

    a = (-1) ** (l1 - l2 - m3)
    a *= sqrt(
        fact(l1 + l2 - l3)
        * fact(l1 - l2 + l3)
        * fact(-l1 + l2 + l3)
        / fact(l1 + l2 + l3 + 1)
    )
    a *= sqrt(
        fact(l1 - m1)
        * fact(l1 + m1)
        * fact(l2 - m2)
        * fact(l2 + m2)
        * fact(l3 - m3)
        * fact(l3 + m3)
    )

    low_k = max(0, l2 - l3 - m1, l1 - l3 + m2)  # K
    high_k = min(l1 + l2 - l3, l1 - m1, l2 + m2)  # N

    b = 0
    for k in range(low_k, high_k + 1):
        c = (-1) ** k
        c /= (
            fact(k)
            * fact(l1 + l2 - l3 - k)
            * fact(l1 - m1 - k)
            * fact(l2 + m2 - k)
            * fact(l3 - l2 + m1 + k)
            * fact(l3 - l1 - m2 + k)
        )
        b += c
    a *= b

    return a


'''
def get_element(a, b, c, alpha, beta, gamma):
    # https://mathworld.wolfram.com/Wigner3j-Symbol.html

    x = (-1) ** (a - b - gamma)
    x *= sqrt(
        fact(a + b - c)
        * fact(a - b + c)
        * fact(-a + b + c)
        / fact(a + b + c + 1)
    )
    x *= sqrt(
        fact(a + alpha)
        * fact(a - alpha)
        * fact(b + beta)
        * fact(b - beta)
        * fact(c + gamma)
        * fact(c - gamma)
    )

    y = 0
    t = 0
    while True:
        try:
            z = (-1) ** t
            z /= (
                fact(t)
                * fact(c - b + t + alpha)
                * fact(c - a + t - beta)
                * fact(a + b - c - t)
                * fact(a - t - alpha)
                * fact(b - t + beta)
            )
            y += z
        except ZeroDivisionError:
            break
        t += 1
    x *= y

    return x
'''


def fact(n):
    if n < 0:
        return 0
    return factorial(n)


if __name__ == "__main__":
    _main()

# There is:
# https://github.com/Ryo-wtnb11/fusion-symbols
