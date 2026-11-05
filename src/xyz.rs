use std::error::Error;
use std::path::Path;

pub struct Molecule {}

pub fn read_xyz_file(path: &Path) -> Result<Vec<Molecule>, Box<dyn Error>> {
    println!("{path:?}");

    let molecules = Vec::<Molecule>::new();

    Ok(molecules)
}
