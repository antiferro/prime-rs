use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use regex::regex;

pub fn read_xyz_file(path: &Path) -> Result<Vec<Molecule>, Box<dyn Error>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut molecules = Vec::new();
    loop {
        match Molecule::from_buf(&mut reader)? {
            None => break,
            Some(molecule) => molecules.push(molecule),
        }
    }
    Ok(molecules)
}

pub fn write_xyz_file(molecules: &Vec<Molecule>, path: &Path) -> Result<(), Box<dyn Error>> {
    let mut file = File::create(path)?;
    for molecule in molecules {
        molecule.to_buf(&mut file)?;
    }
    Ok(())
}

// I referred this documentation for the Extended XYZ format:
// https://www.ovito.org/docs/current/reference/file_formats/input/xyz.html#extended-xyz-format

// .xyz stores properties in the left-to-right columns then top-to-bottom lines manner.
// `num_atoms` and `Vec::len` implicitly suggest the numbers of columns.
// Integer (I) and logical (L) are not supported here.
#[derive(Clone, Debug, PartialEq)]
pub enum Property {
    Real(Vec<f64>),      // R
    String(Vec<String>), // S
}

// Technically, content in an .xyz doesn’t have to be molecules.
// .xyz can contain crystals or any atom configurations.
#[derive(Clone, Debug, PartialEq)]
pub struct Molecule {
    pub num_atoms: usize,
    pub key_value_pairs: Vec<(String, String)>,
    pub properties: Vec<(String, Property)>,
}
impl Molecule {
    fn from_buf<T: Read>(reader: &mut BufReader<T>) -> Result<Option<Self>, Box<dyn Error>> {
        let mut lines = reader.lines();

        let num_atoms_line = match lines.next() {
            None => return Ok(None),
            Some(line) => line?,
        };
        let num_atoms: usize = num_atoms_line.trim().parse()?;

        let comment_line = lines.next().ok_or("unexpected end of file")??;
        let is_extended_xyz = regex!(
            r#"(?x)
            ^
            (?:
                \s*
                (?:                   # Key
                    "(?:[^"\\]|\\.)*" # Quoted string
                |
                    [^\ ="\[\]{}\\]*  # Unquoted string
                )
                =
                (?:                   # Value
                    "(?:[^"\\]|\\.)*" # Quoted string
                |
                    [^\ ="\[\]{}\\]*  # Quoted string
                )
                \s*
            )*
            $
            "#
        )
        .is_match(&comment_line);

        let (key_value_pairs, properties_spec) = if is_extended_xyz {
            let pair_matches = regex!(
                r#"(?x)
                (?<key>               # Key
                    "(?:[^"\\]|\\.)*" # Quoted string
                |
                    [^\ ="\[\]{}\\]*  # Unquoted string
                )
                =
                (?<value>             # Value
                    "(?:[^"\\]|\\.)*" # Quoted string
                |
                    [^\ ="\[\]{}\\]*  # Quoted string
                )
                "#
            )
            .captures_iter(&comment_line);

            let mut key_value_pairs = Vec::new();
            let mut properties_spec = None;
            for pair_match in pair_matches {
                let mut key = String::from(&pair_match["key"]);
                let mut value = String::from(&pair_match["value"]);

                if key.starts_with('"') {
                    let a = &key[1..(key.len() - 1)]; // Remove the double quote delimiters.
                    key = String::from(regex!(r"\\(.)").replace_all(a, "$1")); // De-escape characters.
                }
                if value.starts_with('"') {
                    let a = &value[1..(value.len() - 1)]; // Remove the double quote delimiters.
                    value = String::from(regex!(r"\\(.)").replace_all(a, "$1")); // De-escape characters.
                }

                if key == "Properties" {
                    let mut splits = value.split(':');

                    let mut a = Vec::new();
                    loop {
                        let name = String::from(match splits.next() {
                            None => break,
                            Some(name) => name,
                        });
                        let format = splits.next().ok_or("invalid Properties")?;
                        let num_columns: usize =
                            splits.next().ok_or("invalid Properties")?.parse()?;

                        let property = match format {
                            "R" => Property::Real(Vec::new()),
                            "S" => Property::String(Vec::new()),
                            _ => panic!(),
                        };
                        a.push((name, property, num_columns));
                    }
                    properties_spec = Some(a);
                } else {
                    key_value_pairs.push((key, value));
                }
            }
            (key_value_pairs, properties_spec)
        } else {
            (vec![(String::from("comment"), comment_line)], None)
        };

        let mut properties_spec = properties_spec.unwrap_or(vec![
            (String::from("species"), Property::String(Vec::new()), 1),
            (String::from("pos"), Property::Real(Vec::new()), 3),
        ]);

        for _ in 0..num_atoms {
            let line = lines.next().ok_or("unexpected end of file")??;
            let mut split = line.split_whitespace();

            for (_, property, num_columns) in properties_spec.iter_mut() {
                match property {
                    Property::Real(colmaj) => {
                        for _ in 0..*num_columns {
                            let val = split.next().ok_or("invalid atom data")?.parse()?;
                            colmaj.push(val);
                        }
                    }
                    Property::String(colmaj) => {
                        for _ in 0..*num_columns {
                            let species = String::from(split.next().ok_or("invalid atom data")?);
                            colmaj.push(species);
                        }
                    }
                }
            }
        }

        let properties = properties_spec
            .iter()
            .map(|(name, property, _)| (name.clone(), property.clone()))
            .collect();

        Ok(Some(Self {
            num_atoms,
            key_value_pairs,
            properties,
        }))
    }

    fn to_buf<T: Write>(&self, buf: &mut T) -> Result<(), Box<dyn Error>> {
        for (_, property) in &self.properties {
            match property {
                Property::Real(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
                Property::String(colmaj) => assert_eq!(colmaj.len() % self.num_atoms, 0),
            }
        }

        writeln!(buf, "{}", self.num_atoms)?;

        let comment_line = {
            let properties = {
                let mut items = Vec::new();

                for (key, property) in self.properties.iter() {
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

            let mut key_value_pairs = vec![(String::from("Properties"), properties)];
            key_value_pairs.extend(self.key_value_pairs.clone());

            let mut comment_line_items = Vec::new();
            for (key, value) in key_value_pairs {
                let escaped_value = if value.chars().any(|a| {
                    a.is_whitespace() || ['=', '"', ',', '[', ']', '{', '}', '\\'].contains(&a)
                }) {
                    let backslashed_value: String = value
                        .chars()
                        .map(|a| match a {
                            '\\' => String::from("\\\\"),
                            '\"' => String::from("\\\""),
                            a => String::from(a),
                        })
                        .collect();
                    format!("\"{backslashed_value}\"")
                } else {
                    value.clone()
                };
                comment_line_items.push(format!("{key}={escaped_value}"));
            }
            comment_line_items.join(" ")
        };
        writeln!(buf, "{}", comment_line)?;

        for i in 0..self.num_atoms {
            let line = {
                let mut items = Vec::new();

                for (_, property) in &self.properties {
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

    #[allow(dead_code)] // Used only by the test.
    pub fn get_value(&self, target_key: &str) -> Option<&String> {
        for (key, value) in self.key_value_pairs.iter() {
            if key == target_key {
                return Some(value);
            }
        }
        None
    }

    pub fn get_property(&self, target_key: &str) -> Option<&Property> {
        for (key, property) in self.properties.iter() {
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

    // The values are fictional.
    fn get_water_molecule() -> Molecule {
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        Molecule {
            num_atoms: 3,
            key_value_pairs: vec![(String::from("pbc"), String::from("F F F"))],
            properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
            ],
        }
    }
    fn get_water_molecule_for_non_extended_xyz() -> Molecule {
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        Molecule {
            num_atoms: 3,
            key_value_pairs: vec![(String::from("comment"), String::from("Original comment"))],
            properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
            ],
        }
    }
    fn get_water_molecule_with_swapped_properties() -> Molecule {
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        Molecule {
            num_atoms: 3,
            key_value_pairs: vec![(String::from("pbc"), String::from("F F F"))],
            properties: vec![
                (String::from("pos"), Property::Real(pos)),
                (String::from("species"), Property::String(species)),
            ],
        }
    }
    fn get_water_molecule_with_mace_results() -> Molecule {
        let species = vec![String::from("H"), String::from("O"), String::from("H")];
        let pos = vec![-0.8, -0.6, 0.0, 0.0, 0.0, 0.0, 0.8, -0.6, 0.0];
        let mace_forces = vec![1.0, 0.5, 0.0, 0.0, -1.0, 0.0, -1.0, 0.5, 0.0];
        Molecule {
            num_atoms: 3,
            key_value_pairs: vec![
                (String::from("MACE_energy"), String::from("-10.0")),
                (String::from("pbc"), String::from("F F F")),
            ],
            properties: vec![
                (String::from("species"), Property::String(species)),
                (String::from("pos"), Property::Real(pos)),
                (String::from("MACE_forces"), Property::Real(mace_forces)),
            ],
        }
    }

    #[test]
    fn test_from_buf_with_extended_xyz() {
        let mock = ReadMock::new(
            "\
            3\n\
            Properties=species:S:1:pos:R:3 pbc=\"F F F\"\n\
            H       -0.80000000      -0.60000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        let mut reader = BufReader::new(mock);
        assert_eq!(
            Molecule::from_buf(&mut reader).unwrap().unwrap(),
            get_water_molecule(),
        );
    }

    #[test]
    fn test_from_buf_with_non_extended_xyz() {
        let mock = ReadMock::new(
            "\
            3\n\
            Original comment\n\
            H       -0.80000000      -0.60000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        let mut reader = BufReader::new(mock);
        assert_eq!(
            Molecule::from_buf(&mut reader).unwrap().unwrap(),
            get_water_molecule_for_non_extended_xyz(),
        );
    }

    #[test]
    fn test_from_buf_with_whitespace_variations() {
        // Each line is enclosed by space characters ('\x20' == ' ').
        let mock = ReadMock::new(
            "\
            \x203\n \
            \x20Properties=species:S:1:pos:R:3 pbc=\"F F F\" \n\
            \x20H -0.80000000 -0.60000000  0.00000000\n \
            \x20O  0.00000000  0.00000000  0.00000000\n \
            \x20H  0.80000000 -0.60000000  0.00000000\n \
            ",
        );
        let mut reader = BufReader::new(mock);
        assert_eq!(
            Molecule::from_buf(&mut reader).unwrap().unwrap(),
            get_water_molecule(),
        );
    }

    #[test]
    fn test_from_buf_with_real_format_variations() {
        // Scientific notation, number of digits, and sign
        let mock = ReadMock::new(
            "\
            3\n\
            Properties=species:S:1:pos:R:3 pbc=\"F F F\"\n\
            H       -8.00000e-1      -6.00000e-1       0.000000e0\n\
            O        0                0.0              0.00000000\n\
            H       +0.80000000      -0.60000000      +0.00000000\n\
            ",
        );
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678
        let mut reader = BufReader::new(mock);
        assert_eq!(
            Molecule::from_buf(&mut reader).unwrap().unwrap(),
            get_water_molecule(),
        );
    }

    #[test]
    fn test_from_buf_with_swapped_properties() {
        let mock = ReadMock::new(
            "\
            3\n\
            Properties=pos:R:3:species:S:1 pbc=\"F F F\"\n\
                 -0.80000000      -0.60000000       0.00000000 H \n\
                  0.00000000       0.00000000       0.00000000 O \n\
                  0.80000000      -0.60000000       0.00000000 H \n\
            ",
        );
        //  1234567.12345678 1234567.12345678 1234567.12345678 Xx
        let mut reader = BufReader::new(mock);
        assert_eq!(
            Molecule::from_buf(&mut reader).unwrap().unwrap(),
            get_water_molecule_with_swapped_properties(),
        );
    }

    #[test]
    fn test_to_buf() {
        let mut mock = WriteMock::new();
        get_water_molecule_with_mace_results()
            .to_buf(&mut mock)
            .unwrap();
        let expected_file_content = b"\
            3\n\
            Properties=species:S:1:pos:R:3:MACE_forces:R:3 MACE_energy=-10.0 pbc=\"F F F\"\n\
            H       -0.80000000      -0.60000000       0.00000000       1.00000000       0.50000000       0.00000000\n\
            O        0.00000000       0.00000000       0.00000000       0.00000000      -1.00000000       0.00000000\n\
            H        0.80000000      -0.60000000       0.00000000      -1.00000000       0.50000000       0.00000000\n\
            ";
        //  Xx 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678 1234567.12345678
        assert_eq!(mock.buf, expected_file_content);
    }
}
