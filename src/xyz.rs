use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Lines};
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

#[derive(Debug)]
struct EofError;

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

    // unwrap, unwrap, unwrap, ...
}

pub fn read_xyz_file<T: AsRef<Path>>(path: &T) -> Result<Vec<Molecule>, Box<dyn Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let mut molecules = Vec::new();

    loop {
        let molecule = match read_molecule(&mut lines) {
            Ok(molecule) => molecule,
            Err(error) => {
                break;
            }
        };

        molecules.push(molecule);
    }

    Ok(molecules)
}
