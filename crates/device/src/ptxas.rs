//! Turns PTX into the card's machine code, with NVIDIA's tool `ptxas`.
//!
//! CUDA has a copy of it built in. Without CUDA, we call the separate program.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use anyhow::{Context, Result, ensure};
use compiler::ptx::{self, Function};

/// Gives the contents of the file `ptxas` makes from these programs. NVIDIA
/// calls such a file a cubin.
pub fn assemble(functions: &[Function]) -> Result<Vec<u8>> {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let name = format!(
        "ptxas-{}-{}",
        std::process::id(),
        COUNT.fetch_add(1, Relaxed)
    );
    let folder = std::env::temp_dir().join(name);
    std::fs::create_dir(&folder)?;
    let cubin = assemble_in(&folder, functions);
    std::fs::remove_dir_all(&folder)?;
    cubin
}

fn assemble_in(folder: &Path, functions: &[Function]) -> Result<Vec<u8>> {
    let (input, output) = (folder.join("kernels.ptx"), folder.join("kernels.cubin"));
    std::fs::write(&input, ptx::module(functions))?;
    let program = std::env::var_os("PTXAS").map_or_else(|| "ptxas".into(), PathBuf::from);
    let mut command = Command::new(&program);
    command
        .args(["-m64", "--gpu-name", "sm_89", "-o"])
        .args([&output, &input]);
    let result = command.output().with_context(|| {
        format!(
            "cannot run {}. It is part of NVIDIA's CUDA toolkit. If it is installed, set PTXAS \
             to where it is",
            program.display()
        )
    })?;
    ensure!(
        result.status.success(),
        "ptxas does not accept this PTX:\n{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(std::fs::read(output)?)
}
