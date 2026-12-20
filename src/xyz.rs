use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Lines};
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

pub enum Value {
    String(String),
    Real(f64),
}

// Column major atom data
pub enum Property<'a> {
    S(&'a Vec<String>), // String
    R(&'a Vec<f64>),    // Real
}

// I just noticed tenferro is v0.15! :D
// TensorRandom! Fantastic, it'd be nice for my tenferro diffusion implementation.

pub struct Molecule_<'a> {
    pub num_atoms: usize,
    pub metadata: HashMap<String, Value>,
    pub atomdata: HashMap<String, Property<'a>>,
}

impl<'a> Molecule_<'a> {
    pub fn write_to_file(&self, _path: &Path) {
        todo!();
    }

    fn is_valid(&self) -> bool {
        todo!();
    }
}
