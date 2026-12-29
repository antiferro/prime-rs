import torch
from mace.tools.cg import U_matrix_real
from mace.calculators import mace_mp


def _main():
    calc = mace_mp(model="medium", default_dtype="float64")
    model = calc.models[0]


    # run print(self.coupling_irreps) in mace/modules/symmetric_contraction.py
    # -> 1x0e+1x1o+1x2e+1x3o

    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[0].U_matrix_1,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "0e", 1)[1],
    )
    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[0].U_matrix_2,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "0e", 2)[1],
    )
    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[0].U_matrix_3,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "0e", 3)[1],
    )
    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[1].U_matrix_1,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "1o", 1)[1],
    )
    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[1].U_matrix_2,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "1o", 2)[1],
    )
    _assert_simeq(
        model.products[0].symmetric_contractions.contractions[1].U_matrix_3,
        U_matrix_real("1x0e+1x1o+1x2e+1x3o", "1o", 3)[1],
    )


def _assert_simeq(a, b):
    assert torch.all((a - b).abs() < 1e-6)


if __name__ == "__main__":
    _main()
