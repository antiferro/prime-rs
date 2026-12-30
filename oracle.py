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

from ase.build import bulk
from ase.collections import g2
from ase.io import write
from mace.calculators import mace_mp
from safetensors.torch import save_file

_path = Path("oracle")


def _main() -> None:
    _path.mkdir(exist_ok=True)

    _generate_oracle_mp("small")
    _generate_oracle_mp("medium")
    _generate_oracle_mp("large")


def _generate_oracle_mp(name: str) -> None:
    calc = mace_mp(model=name, default_dtype="float64")

    model = calc.models[0]
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    tensors = {key: tensor.contiguous() for (key, tensor) in tensors.items()}
    save_file(tensors, _path.joinpath(f"mp-{name}.safetensors"))

    images = [bulk("Cu"), bulk("Be")] + list(g2)
    for atoms in images:
        atoms.calc = deepcopy(calc)
        atoms.get_total_energy()
    write(_path.joinpath(f"mp-{name}.xyz"), images=images, format="extxyz")


if __name__ == "__main__":
    _main()
