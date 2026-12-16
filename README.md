MACE inference from scratch --- Can I build it?

### Links

- <https://github.com/ACEsuit/mace>
- "the 'Deep Dive' notebook" <https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU> (<https://github.com/imagdau/Tutorials>)
- “the paper”: <https://proceedings.neurips.cc/paper_files/paper/2022/file/4a36c3c51af11ed9f34615b81edb5bbc-Paper-Conference.pdf> (arXiv version https://arxiv.org/abs/2206.07697)
- <https://github.com/e3nn/e3nn>

### Models?

The official MACE implementation (PyTorch version) downloads a model from the MACE-MP repository.

https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model

I downloaded the file and it was a Zip file with `.model` filename extension.
I uncompressed the `.model` file and there were: `data`, `data.pkl`, and `version`.
`version` is a file just with text "3".
`data.pkl` is presumably a PyTorch Pickle. Do I have to convert model files?
`data` is a directory containing a collection of binary files named 0 to 68. The size ranges from 0 bytes to ~2 MB. What are they for?

> MACE-MP-0 small (3,847,696 params)
> https://github.com/ACEsuit/mace-foundations/releases#release-mace_mp_0

### Inputs?

An inference starts with an input.
The input of MACE is a molecule, a crystal, or any atomic system, probably.

With the ASE package, I can:

```
from ase import build

atoms = build.molecule('H2O')
```

There is no `ase.build` in Rust. Then?

> ```
> single_molecule = ase.io.read('data/solvent_rotated.xyz', index='0')
> ```
>
> <https://colab.research.google.com/drive/1AlfjQETV_jZ0JQnV5M3FGwAM2SGCl2aU>

XYZ file?

<https://en.wikipedia.org/wiki/XYZ_file_format>

> There is no formal standard and several variations exist
> <https://en.wikipedia.org/wiki/XYZ_file_format>

At least it's a text file, I can write a parser from scratch!

<https://github.com/imagdau/Tutorials/blob/main/data/solvent_rotated.xyz>

Water?

https://github.com/nutjunkie/IQmol/blob/master/share/fragments/Molecules/Water.xyz
