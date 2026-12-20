use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Lines, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Atom {
    pub element: String,
    pub x: f64, // ångstroms
    pub y: f64, // ångstroms
    pub z: f64, // ångstroms
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Molecule {
    pub comment: String,
    pub atoms: Vec<Atom>,
}

#[derive(Clone, Debug)]
struct EofError;

pub fn read_xyz_file<T: AsRef<Path>>(path: &T) -> Vec<Molecule> {
    let file = File::open(path).unwrap();
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let mut molecules = Vec::new();
    while let Ok(molecule) = read_molecule(&mut lines) {
        molecules.push(molecule);
    }
    molecules
}

fn read_molecule(lines: &mut Lines<BufReader<File>>) -> Result<Molecule, EofError> {
    let num_atoms = lines.next().ok_or(EofError)?.unwrap().parse().unwrap();
    let comment = lines.next().unwrap().unwrap();

    let mut atoms = Vec::new();
    for _ in 0..num_atoms {
        let line = lines.next().unwrap().unwrap();
        let mut split = line.split_whitespace();

        let element = split.next().unwrap().to_string();
        let x = split.next().unwrap().parse().unwrap();
        let y = split.next().unwrap().parse().unwrap();
        let z = split.next().unwrap().parse().unwrap();

        let atom = Atom { element, x, y, z };
        atoms.push(atom);
    }

    let molecule = Molecule { comment, atoms };
    Ok(molecule)
}

// ----

// I referred this documentation for the Extended XYZ format:
// https://www.ovito.org/docs/current/reference/file_formats/input/xyz.html#extended-xyz-format

pub enum Value {
    Real(f64),
    String(String), // Arrays are stored as `String`.
}

// Column-major atom data
// `num_atoms` and `Vec::len` implicitly suggest The numbers of rows.
pub enum Property<'a> {
    Real(&'a Vec<f64>),
    String(&'a Vec<String>),
}

pub struct Molecule_<'a> {
    pub num_atoms: usize,
    pub key_value_pairs: BTreeMap<String, Value>,
    pub atom_properties: BTreeMap<String, Property<'a>>,
}
impl<'a> Molecule_<'a> {
    pub fn write_to_file(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let mut file = File::open(path).unwrap();
        self.write_to_buf(&mut file);
        Ok(())
    }

    fn write_to_buf<T: Write>(&self, buf: &mut T) -> Result<(), Box<dyn Error>> {
        for property in self.atom_properties.values() {
            match property {
                Property::Real(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
                Property::String(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
            }
        }
        todo!();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Mock file
    struct Mock {
        buf: Vec<u8>,
    }
    impl Mock {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn assert(&self, expected: &str) {
            assert_eq!(self.buf, expected.as_bytes());
        }
    }
    impl Write for Mock {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.buf.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn test() {
        // Mockup water molecule
        // The values are fictional!
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let mace_forces = vec![1.0, 0.5, 0.0, 0.0, -1.0, 0.0, -1.0, 0.5, 0.0];
        let molecule = Molecule_ {
            num_atoms: 3,
            key_value_pairs: BTreeMap::from([
                (String::from("MACE_energy"), Value::Real(-10.0)),
                (String::from("pbc"), Value::String(String::from("F F F"))),
            ]),
            atom_properties: BTreeMap::from([
                (String::from("species"), Property::String(&species)),
                (String::from("pos"), Property::Real(&pos)),
                (String::from("MACE_forces"), Property::Real(&mace_forces)),
            ]),
        };

        let mut mock = Mock::new();
        molecule.write_to_buf(&mut mock).unwrap();
        mock.assert(
            "\
            3\n\
            Properties=species:S:1:pos:R:3:MACE_forces:R:3 MACE_energy=-10.000000000000000 pbc=\"F F F\"\n\
            H       -0.80000000      -0.60000000       0.00000000       1.00000000       0.50000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000       0.00000000      -1.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000      -1.00000000       0.50000000       0.00000000\n\
            "
            // 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678
        );
    }
}
