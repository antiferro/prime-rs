"""MACE model converter

Convert MACE models in the PyTorch Pickle format to the Safetensors format.

The released MACE models are Python Pickle checkpints (`.model`).
To use the model in the engine written in Rust, it needs to be
converted to the Safetensors (`.safetensors`) format.
"""

from argparse import ArgumentParser
from pathlib import Path
from warnings import catch_warnings

from safetensors.torch import save_file

with catch_warnings(action="ignore"):
    from mace.calculators import mace_mp


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "model",
        help=(
            "The Path to the model to convert: "
            "This converter accepts "
            "what mace-torch’s function `mace.calculators.mace_mp` accepts "
            "for argument `model`, such as “small”."
        ),
    )
    parser.add_argument("output", type=Path, help="The path to write .safetensor to")
    args = parser.parse_args()

    with catch_warnings(action="ignore"):
        calc = mace_mp(model=args.model, default_dtype="float64")

    model = calc.models[0]

    '''
    print("parameters")
    for name, tensor in sorted(model.named_parameters()):
        zero_count = sum(a == 0 for a in tensor.flatten())
        try:
            zero_prop = zero_count / tensor.numel()
        except ZeroDivisionError:
            zero_prop = float("nan")
        print(f"{name:64}{tensor.shape!r:32}{tensor.is_contiguous()!r:8}{zero_count:8} {zero_prop:.3}")

    print("buffers")
    for name, tensor in sorted(model.named_buffers()):
        zero_count = sum(a == 0 for a in tensor.flatten())
        try:
            zero_prop = zero_count / tensor.numel()
        except ZeroDivisionError:
            zero_prop = float("nan")
        print(f"{name:64}{tensor.shape!r:32}{tensor.is_contiguous()!r:8}{zero_count:8} {zero_prop:.3}")

    small_calc = mace_mp(model="small", default_dtype="float64")
    small_model = small_calc.models[0]

    print("parameters diff")
    for name in sorted(
        set(dict(model.named_parameters()).keys())
        - set(dict(small_model.named_parameters()).keys())
    ):
        print(name)

    print("buffers diff")
    for name in sorted(
        set(dict(model.named_buffers()).keys())
        - set(dict(small_model.named_buffers()).keys())
    ):
        print(name)
    '''

    '''
    tensor = dict(model.named_buffers())["products.0.symmetric_contractions.contractions.0.U_matrix_3"]
    for i in range(16):
        for j in range(16):
            for k in range(16):
                print(
                    f"{i:2} {j:2} {k:2} "+ "".join(
                        "\x1b[7m \x1b[27m" if tensor[i, j, k, l] else " " for l in range(23)
                    )
                )
                # Highly sparse!
    '''

    '''
    tensor = dict(model.named_buffers())["products.0.symmetric_contractions.contractions.0.U_matrix_2"]
    for i in range(16):
        for j in range(16):
            print(
                f"{i:2} {j:2} "+ "".join(
                    "\x1b[7m \x1b[27m" if tensor[i, j, k] else " " for k in range(4)
                )
            )
    '''

    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    tensors = {
        key: tensor for (key, tensor) in tensors.items() if tensor.is_contiguous()
    }
    save_file(tensors, args.output)

    print(f"Model converted successfully and saved to {args.output}.")


if __name__ == "__main__":
    _main()
