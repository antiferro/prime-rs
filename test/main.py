"""Generate test oracles"""

# Testing
#
# In this Python script:
# - Load foundation models with mace-torch.
# - Save it as .safetensors as converter.py does.
# - Fetch molecules from ase.
# - Evaluate it with mace-torch.
# - Save it as .xyz.
#
# In my Rust code:
# - Load .safetensors and .xyz.
# - Evaluate the same configuration.
# - Compare the result with the oracles.
#   If they match within an epsilon, cogratulations!

from argparse import ArgumentParser
from pathlib import Path

from ase.collections import g2
from ase.io import write
from mace.calculators import mace_mp

import safetensors.torch


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()

    calc = mace_mp(model=args.model, default_dtype="float64")
    # Use this method instead of
    # listing all safe-globals.
    model = calc.models[0]

    tensors = dict(model.named_parameters()) | dict(model.named_buffers())

    safetensors.torch.save_file(tensors, "do-not-commit-to-git.safetensors")

    images = list(g2)
    for atoms in images:
        atoms.calc = mace_mp(model="small", default_dtype="float64")
        atoms.get_total_energy()

    write("do-not-commit-to-git.xyz", images=images, format="extxyz")


_main()
