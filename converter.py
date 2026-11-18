"""PyTorch Pickle to Safetensors Converter for the MACE Models"""

from argparse import ArgumentParser
from pathlib import Path

import mace.modules

import safetensors.torch
import torch


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument("in_path", type=Path, help="input .model file")
    parser.add_argument("out_path", type=Path, help="output .safetensors file")
    args = parser.parse_args()

    '''
    safe_globals = [
        mace.modules.models,
        mace.modules.blocks,
        e3nn.o3._linear.Linear,
    ]
    with torch.serialization.safe_globals(safe_globals):
        model = torch.load(args.model_path, map_location="cpu", weights_only=True)
    '''

    # TODO: Warning! for future me!
    # The line below (weights_only=False) is
    # generally considered "dangerous"
    # since it unpickles the python code
    # embedded into the .model file
    # that means, if a person with malcious intent
    # distributed the file and I load it,
    # Python will execute arbitrary code!
    # However, I trust the authors of MACE-MP-0a-small model
    # which I'm using for testing this converter code,
    # so I'm leaving weights_only to False.
    # The recommended solution
    # according to the error message of pytorch is
    # to use weights_only=True
    # and use torch.serialization.safe_globals.
    # That's TODO for future me!
    model = torch.load(args.in_path, map_location="cpu", weights_only=False)

    print(model)

    # I need the element number (Z) table.

    print(f"\x1b[31m{model.atomic_numbers}\x1b[39m")

    # Then I'll convert it to safetensors!

    # TODO: Should I load scalars like r_max as tenferro or f64?
    tensors = {
        "atomic_numbers": model.atomic_numbers,
        "r_max": model.r_max,
    }
    safetensors.torch.save_file(tensors, args.out_path)


if __name__ == "__main__":
    _main()
