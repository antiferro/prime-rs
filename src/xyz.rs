use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug)]
pub struct Atom {
    element: String,
    x: f64,
    y: f64,
    z: f64,
}

#[derive(Debug)]
pub struct Molecule {
    comment: String,
    atoms: Vec<Atom>,
}

pub fn read_xyz_file<T: AsRef<Path>>(path: &T) -> Result<Vec<Molecule>, Box<dyn Error>> {
    let mut molecules = Vec::<Molecule>::new();

    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let num_atoms: usize = lines.next().unwrap()?.parse().unwrap();
    let comment: String = lines.next().unwrap()?;

    let mut atoms = Vec::new();
    for _ in 0..num_atoms {
        let line = lines.next().unwrap()?;
        let mut split = line.split_whitespace();

        let element = split.next().unwrap().to_string();
        let x: f64 = split.next().unwrap().parse().unwrap();
        let y: f64 = split.next().unwrap().parse().unwrap();
        let z: f64 = split.next().unwrap().parse().unwrap();

        let atom = Atom { element, x, y, z };
        atoms.push(atom);
    }

    let molecule = Molecule { comment, atoms };

    molecules.push(molecule);

    println!("{molecules:?}");

    Ok(molecules)
}
