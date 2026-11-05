mod xyz;

use std::error::Error;
use std::path::Path;

use crate::xyz::read_xyz_file;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let _molecules = read_xyz_file(&args[1]);

    Ok(())
}
