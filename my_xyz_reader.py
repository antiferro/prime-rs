"""My XYZ File Reader

XYZ is a file format that stores the geometry of an molecule.

I did not use generative AI for this file.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import matplotlib.pyplot as plt

to_color = {
    "H": "gray",
    "O": "red",
}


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
    def from_xyz(cls, xyz_file: Path) -> Self:
        """Construct an instance from an XYZ file."""

        with open(xyz_file) as file:
            num_atoms = int(file.readline())
            comment = file.readline().strip("\n")
            atoms = [Atom.from_line(file.readline()) for _ in range(num_atoms)]
        return cls(comment, atoms)

    def plot(self) -> None:
        """Plot the molecule."""

        x = [atom.x for atom in self.atoms]
        y = [atom.y for atom in self.atoms]
        z = [atom.z for atom in self.atoms]
        c = [to_color[atom.element] for atom in self.atoms]

        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.scatter(x, y, z, c=c)
        plt.show()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("xyz_file", type=Path)
    args = parser.parse_args()

    molecule = Molecule.from_xyz(args.xyz_file)
    print(molecule)
    molecule.plot()
