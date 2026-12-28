//! Runs kernels on an NVIDIA card, through the CUDA driver library.
//!
//! `libcuda.so.1` comes with NVIDIA's driver, so there is nothing to install
//! and nothing to link: it is looked up when the program runs. The driver also
//! contains a copy of `ptxas`, which turns our PTX into machine code.
//!
//! NVIDIA's "CUDA Driver API" manual describes every function used here.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;

use anyhow::{Context, Result, bail, ensure};
use compiler::ptx::{self, BLOCK, Function};
use libloading::Library;

use crate::{Argument, Device, ptxas};

/// Handles that CUDA gives out. What they point to is its own business.
type Handle = *mut c_void;

pub struct Cuda {
    library: Library,
    /// Whether to run `ptxas` ourselves, instead of leaving that to CUDA.
    use_ptxas: bool,
    module: Option<Handle>,
    functions: Vec<Handle>,
    allocations: Vec<u64>,
}

/// Calls a CUDA function by name, and turns its error code into an error.
macro_rules! call {
    ($cuda:expr, $name:ident($($value:expr => $ty:ty),* $(,)?)) => {{
        let name = stringify!($name);
        // SAFETY: the types are those in NVIDIA's cuda.h, and each caller below
        // passes pointers that are valid for the duration of the call.
        let code = unsafe {
            let function = $cuda
                .get::<unsafe extern "C" fn($($ty),*) -> c_int>(name)
                .with_context(|| format!("this driver has no {name}"))?;
            function($($value),*)
        };
        check(&$cuda, code).with_context(|| format!("{name} failed"))
    }};
}

impl Cuda {
    /// Connects to the first NVIDIA card.
    pub fn open(use_ptxas: bool) -> Result<Self> {
        // SAFETY: loading NVIDIA's driver library runs only its own start-up code.
        let library = unsafe { Library::new("libcuda.so.1") }
            .context("no NVIDIA driver found (libcuda.so.1)")?;

        let (mut device, mut context): (c_int, Handle) = (0, null_mut());
        call!(library, cuInit(0 => c_uint))?;
        call!(library, cuDeviceGet(&mut device => *mut c_int, 0 => c_int))?;
        call!(library, cuDevicePrimaryCtxRetain(&mut context => *mut Handle, device => c_int))?;
        call!(library, cuCtxSetCurrent(context => Handle))?;

        let mut name = [0u8; 128];
        call!(library, cuDeviceGetName(
            name.as_mut_ptr().cast() => *mut c_char,
            name.len() as c_int => c_int,
            device => c_int,
        ))?;
        let name = CStr::from_bytes_until_nul(&name)?.to_string_lossy();
        eprintln!("[using {name} through CUDA]");
        Ok(Self {
            library,
            use_ptxas,
            module: None,
            functions: Vec::new(),
            allocations: Vec::new(),
        })
    }

    fn unload(&mut self) -> Result<()> {
        self.functions.clear();
        if let Some(module) = self.module.take() {
            call!(self.library, cuModuleUnload(module => Handle))?;
        }
        Ok(())
    }
}

impl Device for Cuda {
    fn load(&mut self, functions: &[Function]) -> Result<()> {
        // Options for the driver's PTX compiler, from cuda.h: where to write
        // error messages, and how much room there is.
        const ERROR_LOG_BUFFER: c_int = 5;
        const ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

        self.unload()?;
        if functions.is_empty() {
            return Ok(());
        }
        // CUDA accepts both, and notices by itself which one it got.
        let code = if self.use_ptxas {
            ptxas::assemble(functions)?
        } else {
            CString::new(ptx::module(functions))?.into_bytes_with_nul()
        };
        let mut log = vec![0u8; 16 * 1024];
        let mut options = [ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE_BYTES];
        // The size is passed as if it were a pointer. That is how CUDA wants it.
        let mut values: [Handle; 2] = [log.as_mut_ptr().cast(), log.len() as Handle];
        let mut module: Handle = null_mut();
        let loaded = call!(self.library, cuModuleLoadDataEx(
            &mut module => *mut Handle,
            code.as_ptr().cast() => *const c_void,
            options.len() as c_uint => c_uint,
            options.as_mut_ptr() => *mut c_int,
            values.as_mut_ptr() => *mut Handle,
        ));
        if let Err(error) = loaded {
            let log = CStr::from_bytes_until_nul(&log).unwrap_or_default();
            bail!("{error:#}\n{}", log.to_string_lossy());
        }
        self.module = Some(module);

        for function in functions {
            let name = CString::new(function.name.as_str())?;
            let mut handle: Handle = null_mut();
            call!(self.library, cuModuleGetFunction(
                &mut handle => *mut Handle,
                module => Handle,
                name.as_ptr() => *const c_char,
            ))?;
            self.functions.push(handle);
        }
        Ok(())
    }

    fn allocate(&mut self, bytes: usize) -> Result<u64> {
        let mut address = 0;
        call!(self.library, cuMemAlloc_v2(&mut address => *mut u64, bytes => usize))
            .with_context(|| format!("asking the card for {} MB", bytes / 1_000_000))?;
        self.allocations.push(address);
        Ok(address)
    }

    fn write(&mut self, address: u64, data: &[f32]) -> Result<()> {
        call!(self.library, cuMemcpyHtoD_v2(
            address => u64,
            data.as_ptr().cast() => *const c_void,
            size_of_val(data) => usize,
        ))
    }

    fn read(&mut self, address: u64, data: &mut [f32]) -> Result<()> {
        // Kernels only report a crash once somebody waits for them.
        call!(self.library, cuCtxSynchronize()).context("a kernel crashed")?;
        call!(self.library, cuMemcpyDtoH_v2(
            data.as_mut_ptr().cast() => *mut c_void,
            address => u64,
            size_of_val(data) => usize,
        ))
    }

    fn launch(&mut self, function: usize, arguments: &[Argument], threads: u32) -> Result<()> {
        ensure!(threads > 0, "a launch needs at least one thread");
        // CUDA wants a list of pointers, one to each argument. It copies the
        // arguments before it returns.
        let mut pointers: Vec<Handle> = arguments
            .iter()
            .map(|argument| match argument {
                Argument::Address(address) => (&raw const *address).cast_mut().cast(),
                Argument::Int(value) => (&raw const *value).cast_mut().cast(),
            })
            .collect();
        call!(self.library, cuLaunchKernel(
            self.functions[function] => Handle,
            // How many blocks, in three dimensions of which we use one.
            threads.div_ceil(BLOCK) => c_uint, 1 => c_uint, 1 => c_uint,
            // How many threads in each block.
            BLOCK => c_uint, 1 => c_uint, 1 => c_uint,
            0 => c_uint,
            null_mut() => Handle,
            pointers.as_mut_ptr() => *mut Handle,
            null_mut() => *mut Handle,
        ))
    }

    fn reset(&mut self) -> Result<()> {
        // Do not free memory that a kernel is still using.
        call!(self.library, cuCtxSynchronize())?;
        self.unload()?;
        for address in std::mem::take(&mut self.allocations) {
            call!(self.library, cuMemFree_v2(address => u64))?;
        }
        Ok(())
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // After a crash this fails too, and the driver cleans up on exit.
        let _ = self.reset();
    }
}

/// Turns CUDA's error code into its explanation. 0 means that all went well.
fn check(library: &Library, code: c_int) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let mut text: *const c_char = std::ptr::null();
    // SAFETY: the types are those in cuda.h. On success, `text` points to a
    // message that is part of the library and so stays valid.
    unsafe {
        let explain = library
            .get::<unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int>("cuGetErrorString")?;
        if explain(code, &mut text) == 0 && !text.is_null() {
            bail!(
                "CUDA error {code}: {}",
                CStr::from_ptr(text).to_string_lossy()
            );
        }
    }
    bail!("CUDA error {code}")
}
