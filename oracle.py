"""Test oracle generator

Genarete test oracles to test my inference engine.

The generated files are saved to directory `oracle`.
This scripts generates:

- A MACE model converted to the Safetensors format
- An XYZ file of molecules from the G2 dataset evaluated by mace-torch,
  the reference implementation
"""

from copy import deepcopy
from pathlib import Path

from ase.collections import g2
from ase.io import write
from mace.calculators import mace_mp
from safetensors.torch import save_file


def _main() -> None:
    path = Path("oracle")
    path.mkdir(exist_ok=True)

    calc = mace_mp(model="small", default_dtype="float64")

    model = calc.models[0]
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    save_file(tensors, path.joinpath("mp-small.safetensors"))

    images = list(g2)
    for atoms in images:
        atoms.calc = deepcopy(calc)
        atoms.get_total_energy()
    write(path.joinpath("mp-small.xyz"), images=images, format="extxyz")


if __name__ == "__main__":
    _main()
