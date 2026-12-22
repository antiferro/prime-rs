mod mace;
mod model;
mod xyz;

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::process::exit;

use antiferro_safetensors::load_safetensors_permuted;
use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::Tensor;

use mace::evaluate;
use model::Model;
use xyz::{Molecule, read_xyz_file, write_xyz_file};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() != 4 {
        eprintln!("MACE inference engine built on tenferro");
        eprintln!();
        eprintln!("Usage: cargo run --release -- <MODEL> <INPUT> <OUTPUT>");
        eprintln!();
        eprintln!("  <MODEL>");
        eprintln!("    Path to the MACE model file in the Safetensors format");
        eprintln!("    Please use converter.py to convert .model to .safetensors.");
        eprintln!();
        eprintln!("  <INPUT>");
        eprintln!("    Path to the input XYZ file");
        eprintln!("    This engine reads the molecule configurations from it.");
        eprintln!();
        eprintln!("  <OUTPUT>");
        eprintln!("    Path to the output XYZ file");
        eprintln!("    This engine writes the evaluation result to it.");
        exit(1);
    }

    let model_path = Path::new(&args[1]);
    let input_path = Path::new(&args[2]);
    let output_path = Path::new(&args[3]);

    let mut tensors = load_safetensors_permuted(model_path).unwrap_or_else(|err| {
        eprintln!(
            "Sorry, an error occured while reading from {}.",
            model_path.to_string_lossy()
        );
        eprintln!("{err:?}");
        exit(1);
    });

    let mut molecules = read_xyz_file(input_path).unwrap_or_else(|err| {
        eprintln!(
            "Sorry, an error occured while reading from {}.",
            input_path.to_string_lossy()
        );
        eprintln!("{err:?}");
        exit(1);
    });

    run(&mut molecules, &mut tensors).unwrap_or_else(|err| {
        eprintln!("Sorry, an error occured during evaluation.");
        eprintln!("{err:?}");
        exit(1);
    });

    write_xyz_file(&molecules, output_path).unwrap_or_else(|err| {
        eprintln!(
            "Sorry, an error occured while writing to {}.",
            output_path.to_string_lossy()
        );
        eprintln!("{err:?}");
        exit(1);
    });
}

fn run(
    molecules: &mut [Molecule],
    tensors: &mut HashMap<String, Tensor>,
) -> Result<(), Box<dyn Error>> {
    let runtime = EagerRuntime::new()?;
    let model = Model::new(tensors, &runtime)?;
    let mut engine = CpuEngine::serial();
    for molecule in molecules.iter_mut() {
        evaluate(&mut *molecule, &runtime, &model, &mut engine)?;
    }
    Ok(())
}
