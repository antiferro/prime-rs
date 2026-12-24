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
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    tensors = {
        key: tensor for (key, tensor) in tensors.items() if tensor.is_contiguous()
    }
    save_file(tensors, args.output)

    print(f"Model converted successfully and saved to {args.output}.")


if __name__ == "__main__":
    _main()
