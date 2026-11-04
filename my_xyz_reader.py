"""My XYZ File Reader

XYZ is a file format that stores the geometry of an molecule.

I did not use generative AI for this file.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, field
from io import TextIOWrapper
from pathlib import Path
from typing import Self

import matplotlib.pyplot as plt

to_color = {
    "H": "silver",
    "C": "black",
    "O": "red",
}


class _EndOfFile(Exception):
    pass


def _readline_or_eof(file: TextIOWrapper) -> str:
    line = file.readline()
    if line == "":
        raise _EndOfFile
    return line


@dataclass
class Atom:
    """Atom"""

    element: str
    x: float  # ångstroms
    y: float  # ångstroms
    z: float  # ångstroms

    @classmethod
    def from_line(cls, line: str) -> Self:
        """Construct an instance from a line in an XYZ file."""

        element, x_str, y_str, z_str = line.split()
        x = float(x_str)
        y = float(y_str)
        z = float(z_str)
        return cls(element, x, y, z)


@dataclass
class Molecule:
    """Molecule"""

    comment: str
    atoms: list[Atom] = field(default_factory=list)

    @classmethod
    def from_file(cls, file: TextIOWrapper) -> Self:
        """Construct an instance from an XYZ file."""

        num_atoms = int(_readline_or_eof(file))
        comment = _readline_or_eof(file).strip("\n")
        atoms = [Atom.from_line(_readline_or_eof(file)) for _ in range(num_atoms)]
        return cls(comment, atoms)

    def plot(self) -> None:
        """Plot the molecule."""

        x = [atom.x for atom in self.atoms]
        y = [atom.y for atom in self.atoms]
        z = [atom.z for atom in self.atoms]
        c = [to_color.get(atom.element, "magenta") for atom in self.atoms]

        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.scatter(x, y, z, c=c, s=500)
        ax.axis("equal")
        plt.show()


def read_xyz(xyz_path: Path) -> list[Molecule]:
    """Read an XYZ file."""

    molecules: list[Molecule] = []
    with open(xyz_path) as file:
        while True:
            try:
                molecules.append(Molecule.from_file(file))
            except _EndOfFile:
                break
    return molecules


def _main() -> None:
    parser = ArgumentParser()
    parser.add_argument("xyz_path", type=Path)
    args = parser.parse_args()

    molecules = read_xyz(args.xyz_path)
    for molecule in molecules:
        print(molecule.comment)
        molecule.plot()


if __name__ == "__main__":
    _main()
