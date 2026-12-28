"""Play with e3nn!"""

# https://docs.e3nn.org/en/stable/api/o3/o3_wigner.html#e3nn.o3.wigner_3j
# https://molssi-ai.github.io/e3nn-course/notebooks/03a_tensor_products_theory.html

from e3nn.o3 import wigner_3j # Use latest e3nn (not 0.4.4) otherwise I'll get UnpicklingError.


def _main() -> None:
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

    print(sqre(wigner_3j(3, 1, 3)))


def sqre(tensor):
    # Take square and then reciprocal!
    #
    # a -> 1/a^2 so if a = 1/sqrt(b) then a -> b
    # Sign will be lost by squaring so I add tensor.sign later.

    return 1 / (tensor * tensor) * (tensor.sign())


if __name__ == "__main__":
    _main()
