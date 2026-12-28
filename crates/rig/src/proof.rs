//! Shows that our own runtime does exactly what CUDA does.
//!
//! The same work runs twice, once through CUDA and once through our runtime. A
//! [`Recorder`] writes down the machine code of every kernel and every number
//! that comes back from the card. The two recordings must be identical.
//!
//! Each run is a separate process. So a crash of one does not disturb the
//! other, and it is certain that CUDA was not loaded while our runtime worked.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use compiler::ptx::Function;
use device::model::CompiledModel;
use device::{Argument, Device, ptxas};
use engine::session::LanguageModel;

/// What to do during the recording.
pub struct Work<'a> {
    /// How many random programs to run.
    pub programs: u64,
    /// The folder of a model to run after that.
    pub model: Option<&'a Path>,
}

/// How many tokens to generate with the model.
const TOKENS: usize = 32;

/// Records the work on two devices, and compares.
pub fn run(devices: [&str; 2], work: &Work) -> Result<()> {
    let folder = std::env::temp_dir().join(format!("proof-{}", std::process::id()));
    std::fs::create_dir(&folder)?;
    let result = run_in(&folder, devices, work);
    std::fs::remove_dir_all(&folder)?;
    result
}

fn run_in(folder: &Path, devices: [&str; 2], work: &Work) -> Result<()> {
    let mut recordings = Vec::new();
    for (index, device) in devices.into_iter().enumerate() {
        println!("running on {device}");
        let file = folder.join(index.to_string());
        let mut command = Command::new(std::env::current_exe()?);
        command
            .arg("record")
            .args(["--device", device])
            .arg("--file")
            .arg(&file);
        command.args(["--count", &work.programs.to_string()]);
        if let Some(model) = work.model {
            command.arg("--model").arg(model);
        }
        ensure!(command.status()?.success(), "the run on {device} failed");
        recordings.push(File::open(file)?);
    }
    let [first, second] = recordings.try_into().expect("there are two devices");
    let total = compare(devices, first, second)?;
    println!(
        "identical: {} programs' machine code, and {} results with {} numbers, bit for bit",
        total.programs, total.results, total.numbers
    );
    Ok(())
}

/// Does the work on one device, in a process of its own.
pub fn record(name: &str, file: &Path, work: &Work) -> Result<()> {
    let recorder = |file: File| -> Result<Box<dyn Device>> {
        Ok(Box::new(Recorder {
            device: device::open(name)?,
            file: BufWriter::new(file),
        }))
    };
    let mut device = recorder(File::create(file)?)?;
    for seed in 0..work.programs {
        device = crate::fuzz::check(seed, device)?;
    }
    if let Some(folder) = work.model {
        generate(CompiledModel::load(folder, device, 2 * TOKENS, false)?)?;
    }
    if name == "runtime" {
        let loaded = std::fs::read_to_string("/proc/self/maps")?;
        ensure!(!loaded.contains("libcuda"), "CUDA got loaded somehow");
    }
    Ok(())
}

/// Lets the model continue a text, always with the most likely token.
fn generate(mut model: CompiledModel) -> Result<()> {
    let mut token = 1;
    for position in 0..TOKENS {
        model.run(token, position)?;
        let logits = model.logits()?;
        let best = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        token = best.context("the model has no tokens")?.0 as u32;
    }
    Ok(())
}

/// A device that writes down all it says.
///
/// A recording is a list of entries. Each has a letter that says what it is,
/// the size of its contents, and the contents.
struct Recorder {
    device: Box<dyn Device>,
    file: BufWriter<File>,
}

const CODE: u8 = b'c';
const RESULT: u8 = b'r';

impl Recorder {
    fn write_entry(&mut self, kind: u8, contents: &[u8]) -> Result<()> {
        self.file.write_all(&[kind])?;
        self.file
            .write_all(&(contents.len() as u64).to_le_bytes())?;
        self.file.write_all(contents)?;
        // The last entry must not get lost if the program crashes after it.
        Ok(self.file.flush()?)
    }
}

impl Device for Recorder {
    fn load(&mut self, functions: &[Function]) -> Result<()> {
        // The device makes the same machine code from this once more.
        let mut kernels = runtime::cubin::parse(&ptxas::assemble(functions)?)?;
        kernels.sort_by(|a, b| a.name.cmp(&b.name));
        let code: Vec<u8> = kernels.into_iter().flat_map(|kernel| kernel.code).collect();
        self.write_entry(CODE, &code)?;
        self.device.load(functions)
    }

    fn allocate(&mut self, bytes: usize) -> Result<u64> {
        self.device.allocate(bytes)
    }

    fn write(&mut self, address: u64, data: &[f32]) -> Result<()> {
        self.device.write(address, data)
    }

    fn read(&mut self, address: u64, data: &mut [f32]) -> Result<()> {
        self.device.read(address, data)?;
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|number| number.to_le_bytes())
            .collect();
        self.write_entry(RESULT, &bytes)
    }

    fn launch(&mut self, function: usize, arguments: &[Argument], threads: u32) -> Result<()> {
        self.device.launch(function, arguments, threads)
    }

    fn reset(&mut self) -> Result<()> {
        self.device.reset()
    }
}

#[derive(Debug, Default, PartialEq)]
struct Total {
    programs: usize,
    results: usize,
    numbers: usize,
}

/// Compares two recordings, one entry at a time.
fn compare(names: [&str; 2], mut first: impl Read, mut second: impl Read) -> Result<Total> {
    let mut total = Total::default();
    loop {
        let (a, b) = match (read_entry(&mut first)?, read_entry(&mut second)?) {
            (None, None) => break,
            (Some(a), Some(b)) => (a, b),
            _ => bail!("one device did more than the other"),
        };
        ensure!(
            a.0 == b.0 && a.1.len() == b.1.len(),
            "the devices did different things"
        );
        if a.0 == CODE {
            total.programs += 1;
            ensure!(
                a.1 == b.1,
                "ptxas made different machine code for program {}",
                total.programs
            );
            continue;
        }
        total.results += 1;
        total.numbers += a.1.len() / size_of::<f32>();
        if let Some(at) = a.1.iter().zip(&b.1).position(|(a, b)| a != b) {
            let start = at - at % size_of::<f32>();
            let number = |bytes: &[u8]| -> Result<u32> {
                Ok(u32::from_le_bytes(bytes[start..][..4].try_into()?))
            };
            bail!(
                "program {}, result {}, number {}: {} says {:#010x} and {} says {:#010x}",
                total.programs,
                total.results,
                start / size_of::<f32>(),
                names[0],
                number(&a.1)?,
                names[1],
                number(&b.1)?,
            );
        }
    }
    ensure!(total.results > 0, "nothing was compared");
    Ok(total)
}

fn read_entry(from: &mut impl Read) -> Result<Option<(u8, Vec<u8>)>> {
    let mut kind = [0];
    if from.read(&mut kind)? == 0 {
        return Ok(None);
    }
    let mut size = [0; 8];
    from.read_exact(&mut size)?;
    let mut contents = vec![0; u64::from_le_bytes(size) as usize];
    from.read_exact(&mut contents)
        .context("a recording ends too early")?;
    Ok(Some((kind[0], contents)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(kind: u8, contents: &[u8]) -> Vec<u8> {
        [
            &[kind],
            &(contents.len() as u64).to_le_bytes()[..],
            contents,
        ]
        .concat()
    }

    #[test]
    fn notices_every_difference() {
        let names = ["a", "b"];
        let code = entry(CODE, b"code");
        let result = entry(RESULT, &[0; 8]);
        let good = [code.clone(), result.clone()].concat();
        let total = compare(names, &good[..], &good[..]).unwrap();
        assert_eq!(
            total,
            Total {
                programs: 1,
                results: 1,
                numbers: 2
            }
        );

        let mut wrong = entry(RESULT, &[0; 8]);
        *wrong.last_mut().unwrap() = 1;
        for bad in [
            [code.clone(), wrong].concat(),
            [entry(CODE, b"cede"), result.clone()].concat(),
            [&good[..], &result].concat(),
            code.clone(),
            good[..good.len() - 1].to_vec(),
        ] {
            assert!(compare(names, &good[..], &bad[..]).is_err());
        }
        assert!(
            compare(names, &code[..], &code[..]).is_err(),
            "nothing was compared"
        );
    }
}
