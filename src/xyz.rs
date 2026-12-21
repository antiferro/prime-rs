use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Lines, Read, Write};
use std::path::Path;

use regex::regex;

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

#[derive(Clone, PartialEq, Debug)]
pub enum Value {
    Real(f64),
    String(String), // Arrays are stored as `String`.
}

// Written in .xyz in row-major manner (left-to-right columns then top-to-bottom lines).
// `num_atoms` and `Vec::len` implicitly suggest the numbers of columns.
// Integer and logical are not supported.
#[derive(PartialEq, Debug, Clone)]
pub enum Property {
    Real(Vec<f64>),
    String(Vec<String>),
}

#[derive(PartialEq, Debug)]
pub struct Molecule_ {
    pub num_atoms: usize,
    pub key_value_pairs: Vec<(String, Value)>,
    pub atom_properties: Vec<(String, Property)>,
}
impl Molecule_ {
    pub fn from_file(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut file = File::open(path)?;
        Self::from_buf(&mut file)
    }

    fn from_buf<T: Read>(buf: &mut T) -> Result<Self, Box<dyn Error>> {
        let reader = BufReader::new(buf);
        let mut lines = reader.lines();

        let num_atoms: usize = lines.next().unwrap().unwrap().trim().parse().unwrap();

        // const matches = line.matchAll(
        //   /("(?:[^"\\]|\\.)*"|[^ ="[\]{}\\]*)=("(?:[^"\\]|\\.)*"|[^ ="[\]{}\\]*)/g,
        // );

        let e = lines.next().unwrap().unwrap();
        // rust needs `[` inside `[]` to be escaped. Javascript does not.

        let mut key_value_pairs_ = Vec::new();
        let mut a: Option<Vec<(String, usize, Property)>> = None;

        if regex!(r#"^(?:\s*(?:"(?:[^"\\]|\\.)*"|[^ ="\[\]{}\\]*)=(?:"(?:[^"\\]|\\.)*"|[^ ="\[\]{}\\]*)\s*)*$"#).is_match(&e) {
            // extexyz

            let d =
                regex!(r#"("(?:[^"\\]|\\.)*"|[^ ="\[\]{}\\]*)=("(?:[^"\\]|\\.)*"|[^ ="\[\]{}\\]*)\s*"#)
                    .captures_iter(&e);

            // for (const match of matches) {
            //   const key = match[1];
            //   let value = match[2];
            //
            //   if (value.startsWith('"')) {
            //     value = value.slice(1, -1); // Remove the double quote delimiters.
            //     value = value.replaceAll(/\\(.)/g, "$1"); // De-escape characters.
            //   }
            //
            //   metadata[key] = value;
            // }

            let mut key_value_pairs = Vec::new();
            for m in d {
                let key = String::from(m.get(1).unwrap().as_str());
                let mut value = String::from(m.get(2).unwrap().as_str());

                if value.starts_with('"') {
                    let g = &value[1..(value.len() - 1)]; // Remove the double quote delimiters.
                    value = String::from(regex!(r"\\(.)").replace_all(g, "$1")); // De-escape characters.
                }

                key_value_pairs.push((key, Value::String(value)));
            }

            for (key, value) in &key_value_pairs {
                if key == &String::from("Properties") {
                    let mut properties = Vec::new();

                    let Value::String(q) = value else { panic!() };

                    let splits: Vec<_> = q.split(':').collect();

                    /*
                    const properties = [];
                    let i = 0;
                    while (i < splits.length) {
                      const name = splits[i++];
                      const type = splits[i++];
                      const numColumns = Number(splits[i++]);

                      if (!(Number.isInteger(numColumns) && numColumns >= 0)) {
                        throw new XyzReaderError("invalid numColumns");
                      }

                      const property = { name, type, numColumns };
                      properties.push(property);
                    }
                    return properties;
                    */

                    let mut i = 0;
                    while (i < splits.len()) {
                        let name = String::from(splits[i]);
                        i += 1;
                        let typez = splits[i];
                        i += 1;
                        let num_columns: usize = splits[i].parse().unwrap();
                        i += 1;

                        let mut property = match typez {
                            "R" => Property::Real(Vec::new()),
                            "S" => Property::String(Vec::new()),
                            _ => panic!(),
                        };
                        properties.push((name, num_columns, property));
                    }

                    a = Some(properties);
                } else {
                    key_value_pairs_.push((key.clone(), value.clone()));
                }
            }
        } else {
            // xyz
            key_value_pairs_.push(
                (String::from("comment"), Value::String(String::from(e))),
            );
            a = None;
        }

        // println!("\x1b[92m{d:?}\x1b[39m");

        let a_default = vec![
            (String::from("species"), 1, Property::String(Vec::new())),
            (String::from("pos"), 3usize, Property::Real(Vec::new())),
        ];
        let mut a = a.unwrap_or(a_default);

        for _ in 0..num_atoms {
            let line = lines.next().unwrap().unwrap();
            let line = line.trim();
            let mut split = line.split_whitespace();

            for (_, n, b) in a.iter_mut() {
                let n = *n;
                match b {
                    Property::String(c) => {
                        for _ in 0..n {
                            let species = split.next().unwrap().to_string();
                            c.push(species);
                        }
                    }
                    Property::Real(c) => {
                        for _ in 0..n {
                            let val = split.next().unwrap().parse().unwrap();
                            c.push(val);
                        }
                    }
                }
            }

            /*
            let species = split.next().unwrap().to_string();
            let pos_x = split.next().unwrap().parse().unwrap();
            let pos_y = split.next().unwrap().parse().unwrap();
            let pos_z = split.next().unwrap().parse().unwrap();

            if let Some((_, b)) = a.get_mut(0) {
                let Property::String(c) = b else { todo!() };
                c.push(species);
            };

            if let Some((_, b)) = a.get_mut(1) {
                let Property::Real(c) = b else { todo!() };
                c.push(pos_x);
                c.push(pos_y);
                c.push(pos_z);
            };
            */
        }

        let atom_properties = a.iter().map(|(s, _, b)| (s.clone(), b.clone())).collect();

        Ok(Self {
            num_atoms,
            key_value_pairs: key_value_pairs_,
            atom_properties,
        })
    }

    pub fn to_file(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let mut file = File::create(path)?;
        self.to_buf(&mut file)?;
        Ok(())
    }

    fn to_buf<T: Write>(&self, buf: &mut T) -> Result<(), Box<dyn Error>> {
        for (_, property) in &self.atom_properties {
            match property {
                Property::Real(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
                Property::String(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
            }
        }

        writeln!(buf, "{}", self.num_atoms)?;

        let comment_line = {
            let properties = {
                let mut items = Vec::new();

                for (key, property) in self.atom_properties.iter() {
                    items.push(key.clone());

                    match property {
                        Property::Real(colmaj) => {
                            items.push(String::from("R"));

                            let num_columns = colmaj.len() / self.num_atoms;
                            items.push(format!("{}", num_columns));
                        }
                        Property::String(colmaj) => {
                            items.push(String::from("S"));

                            let num_columns = colmaj.len() / self.num_atoms;
                            items.push(format!("{}", num_columns));
                        }
                    }
                }

                items.join(":")
            };

            let mut key_value_pairs = vec![(String::from("Properties"), Value::String(properties))];
            key_value_pairs.extend(self.key_value_pairs.clone());

            let mut comment_line_items = Vec::new();
            for (key, value) in key_value_pairs {
                match value {
                    Value::String(string_value) => {
                        let escaped_value = if string_value.chars().any(|a| {
                            a.is_whitespace()
                                || ['=', '"', ',', '[', ']', '{', '}', '\\'].contains(&a)
                        }) {
                            let backslashed_value: String = string_value
                                .chars()
                                .map(|a| match a {
                                    '\\' => String::from("\\\\"),
                                    '\"' => String::from("\\\""),
                                    a => String::from(a),
                                })
                                .collect();
                            format!("\"{backslashed_value}\"")
                        } else {
                            string_value.clone()
                        };
                        comment_line_items.push(format!("{key}={escaped_value}"));
                    }
                    Value::Real(real_value) => {
                        comment_line_items.push(format!("{key}={real_value:.15}"));
                    }
                }
            }
            comment_line_items.join(" ")
        };
        writeln!(buf, "{}", comment_line)?;

        for i in 0..self.num_atoms {
            let line = {
                let mut items = Vec::new();

                for (_, property) in &self.atom_properties {
                    match property {
                        Property::String(colmaj) => {
                            let num_columns = colmaj.len() / self.num_atoms;
                            for j in 0..num_columns {
                                items.push(format!("{:2}", colmaj[num_columns * i + j]));
                            }
                        }
                        Property::Real(colmaj) => {
                            let num_columns = colmaj.len() / self.num_atoms;
                            for j in 0..num_columns {
                                items.push(format!("{:16.8}", colmaj[num_columns * i + j]));
                            }
                        }
                    }
                }

                items.join(" ")
            };
            writeln!(buf, "{line}")?;
        }
        Ok(())
    }

    pub fn get_atom_property(&self, target_key: &str) -> Option<&Property> {
        for (key, property) in self.atom_properties.iter() {
            if key == target_key {
                return Some(property);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::VecDeque;
    use std::io;

    // Mock file for reading
    struct ReadMock {
        buf: VecDeque<u8>,
    }
    impl ReadMock {
        fn new(file_content: &str) -> Self {
            Self {
                buf: file_content.bytes().collect(),
            }
        }
    }
    impl Read for ReadMock {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut len = 0;
            for i in 0..buf.len() {
                let byte = match self.buf.pop_front() {
                    None => break,
                    Some(byte) => byte,
                };
                buf[i] = byte;
                len += 1;
            }
            Ok(len)
        }
    }

    // Mock file for writing
    struct WriteMock {
        buf: Vec<u8>,
    }
    impl WriteMock {
        fn new() -> Self {
            Self { buf: Vec::new() }
        }

        fn assert(&self, expected_file_content: &str) {
            assert_eq!(str::from_utf8(&self.buf).unwrap(), expected_file_content);
        }
    }
    impl Write for WriteMock {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.buf.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn get_water_molecule() -> Molecule_ {
        // The values are fictional.
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        Molecule_ {
            num_atoms: 3,
            key_value_pairs: vec![(String::from("pbc"), Value::String(String::from("F F F")))],
            atom_properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
            ],
        }
    }

    fn get_water_molecule_for_non_extended_xyz() -> Molecule_ {
        // The values are fictional.
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        Molecule_ {
            num_atoms: 3,
            key_value_pairs: vec![(
                String::from("comment"),
                Value::String(String::from("Original comment")),
            )],
            atom_properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
            ],
        }
    }

    fn get_water_molecule_with_swapped_properties() -> Molecule_ {
        // The values are fictional.
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        Molecule_ {
            num_atoms: 3,
            key_value_pairs: vec![(String::from("pbc"), Value::String(String::from("F F F")))],
            atom_properties: vec![
                (String::from("pos"), Property::Real(pos)),
                (String::from("species"), Property::String(species)),
            ],
        }
    }

    fn get_water_molecule_with_mace_results() -> Molecule_ {
        // The values are fictional.
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let mace_forces = vec![1.0, 0.5, 0.0, 0.0, -1.0, 0.0, -1.0, 0.5, 0.0];
        Molecule_ {
            num_atoms: 3,
            key_value_pairs: vec![
                (String::from("MACE_energy"), Value::Real(-10.0)),
                (String::from("pbc"), Value::String(String::from("F F F"))),
            ],
            atom_properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
                (String::from("MACE_forces"), Property::Real(mace_forces)),
            ],
        }
    }

    #[test]
    fn test_from_buf_with_extended_xyz() {
        let mut mock = ReadMock::new(
            "\
            3\n\
            Properties=species:S:1:pos:R:3 pbc=\"F F F\"\n\
            H       -0.80000000      -0.60000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        assert_eq!(
            Molecule_::from_buf(&mut mock).unwrap(),
            get_water_molecule()
        );
    }

    #[test]
    fn test_from_buf_with_non_extended_xyz() {
        let mut mock = ReadMock::new(
            "\
            3\n\
            Original comment\n\
            H       -0.80000000      -0.60000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        assert_eq!(
            Molecule_::from_buf(&mut mock).unwrap(),
            get_water_molecule_for_non_extended_xyz()
        );
    }

    #[test]
    fn test_from_buf_with_whitespace_variations() {
        // Each line is enclosed by space characters ('\x20' == ' ').
        let mut mock = ReadMock::new(
            "\
            \x203\n \
            \x20Properties=species:S:1:pos:R:3 pbc=\"F F F\" \n\
            \x20H -0.80000000 -0.60000000  0.00000000\n \
            \x20O  0.00000000  0.00000000  0.00000000\n \
            \x20H  0.80000000 -0.60000000  0.00000000\n \
            ",
        );
        assert_eq!(
            Molecule_::from_buf(&mut mock).unwrap(),
            get_water_molecule()
        );
    }

    #[test]
    fn test_from_buf_with_real_format_variations() {
        // Scientific notation, number of digits, and sign
        let mut mock = ReadMock::new(
            "\
            3\n\
            Properties=species:S:1:pos:R:3 pbc=\"F F F\"\n\
            H       -8.00000e-1      -6.00000e-1       0.000000e0\n\
            O        0                0.0              0.00000000\n\
            H       +0.80000000      -0.60000000      +0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        assert_eq!(
            Molecule_::from_buf(&mut mock).unwrap(),
            get_water_molecule()
        );
    }

    #[test]
    fn test_from_buf_with_swapped_properties() {
        let mut mock = ReadMock::new(
            "\
            3\n\
            Properties=pos:R:3:species:S:1 pbc=\"F F F\"\n\
                 -0.80000000      -0.60000000       0.00000000 H \n\
                  0.00000000       0.00000000       0.00000000 O \n\
                  0.80000000      -0.60000000       0.00000000 H \n\
            ",
        );
        //  1234567.12345678 1234567.12345678 1234567.12345678 Xx
        assert_eq!(
            Molecule_::from_buf(&mut mock).unwrap(),
            get_water_molecule_with_swapped_properties()
        );
    }

    #[test]
    fn test_to_buf() {
        let mut mock = WriteMock::new();
        get_water_molecule_with_mace_results()
            .to_buf(&mut mock)
            .unwrap();
        mock.assert(
            "\
            3\n\
            Properties=species:S:1:pos:R:3:MACE_forces:R:3 MACE_energy=-10.000000000000000 pbc=\"F F F\"\n\
            H       -0.80000000      -0.60000000       0.00000000       1.00000000       0.50000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000       0.00000000      -1.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000      -1.00000000       0.50000000       0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678
    }
}
