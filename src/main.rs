mod xyz;

use std::error::Error;
use std::path::Path;

use crate::xyz::read_xyz_file;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let _molecules = read_xyz_file(path);

    Ok(())
}
