//! Sends requests to NVIDIA's kernel driver.

use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::driver_abi::*;

/// The version of the user's driver, such as 580.95.
///
/// A program that uses CUDA does not need to care, because CUDA comes with the
/// driver and always matches it. We have to: some structs are not the same in
/// every version. We know those of all versions in [`Version::KNOWN`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
}

impl Version {
    /// The first and the last series of versions this was checked against.
    pub const KNOWN: (u32, u32) = (550, 621);

    pub fn parse(text: &str) -> Result<Self> {
        let mut numbers = text.trim().split('.').map(str::parse);
        match (numbers.next(), numbers.next()) {
            (Some(Ok(major)), Some(Ok(minor))) => Ok(Self { major, minor }),
            _ => bail!("cannot make sense of driver version {text:?}"),
        }
    }

    fn check(self) -> Result<()> {
        // The first test releases of 550 were different.
        let oldest = Self {
            major: Self::KNOWN.0,
            minor: 54,
        };
        ensure!(
            self >= oldest && self.major <= Self::KNOWN.1,
            "driver {}.{} is not one this runtime knows. It knows {}.{} up to {}. To add a newer \
             one, run tests/headers.rs with that version of NVIDIA's files",
            self.major,
            self.minor,
            oldest.major,
            oldest.minor,
            Self::KNOWN.1,
        );
        Ok(())
    }
}

/// The connection to the kernel driver. Closing it frees everything that was
/// made through it, also if the program crashes.
pub struct Driver {
    pub version: Version,
    /// The resource manager, which owns the card.
    pub manager: File,
    /// The memory driver.
    memory: File,
    /// Only has to stay open.
    _memory_extra: File,
    /// Our connection's own handle.
    pub client: u32,
}

impl Driver {
    pub fn open() -> Result<Self> {
        let version = fs::read_to_string("/sys/module/nvidia/version").context(
            "NVIDIA's kernel driver is not loaded. This needs Linux running directly on the \
             computer; under Windows (WSL) there is no such driver",
        )?;
        let version = Version::parse(&version)?;
        version.check()?;

        let manager = open("/dev/nvidiactl")?;
        let memory = open("/dev/nvidia-uvm")
            .context("the memory driver is missing; `sudo nvidia-modprobe -u -c 0` starts it")?;
        let memory_extra = open("/dev/nvidia-uvm")?;

        let mut root = Create {
            class: NV01_ROOT_CLIENT,
            ..Create::zeroed()
        };
        send(&manager, NV_ESC_RM_ALLOC, &mut root)?;
        check(root.status).context("connecting to the driver")?;

        let driver = Self {
            version,
            manager,
            memory,
            _memory_extra: memory_extra,
            client: root.object,
        };
        driver.memory_request(UVM_INITIALIZE, &mut Initialize::zeroed())?;
        // This ties the memory driver to our process. Not all systems support
        // it. CUDA does not mind if it fails, so neither do we.
        let mut extra = InitializeMemory {
            file: driver.memory.as_raw_fd(),
            status: 0,
        };
        let _ = ioctl(&driver._memory_extra, UVM_MM_INITIALIZE.into(), &mut extra);
        Ok(driver)
    }

    /// Creates an object below `parent`, and gives its handle.
    pub fn create<T: Parameters>(
        &self,
        parent: u32,
        class: u32,
        parameters: &mut T,
    ) -> Result<u32> {
        self.create_at(parent, class, (&raw mut *parameters) as u64)
    }

    /// The same, for classes that need no further information.
    pub fn create_plain(&self, parent: u32, class: u32) -> Result<u32> {
        self.create_at(parent, class, 0)
    }

    fn create_at(&self, parent: u32, class: u32, parameters: u64) -> Result<u32> {
        let mut request = Create {
            client: self.client,
            parent,
            class,
            parameters,
            ..Create::zeroed()
        };
        send(&self.manager, NV_ESC_RM_ALLOC, &mut request)?;
        check(request.status).with_context(|| format!("creating an object of class {class:#x}"))?;
        Ok(request.object)
    }

    /// Removes an object and everything below it.
    pub fn free(&self, parent: u32, object: u32) -> Result<()> {
        let mut request = Free {
            client: self.client,
            parent,
            object,
            status: 0,
        };
        send(&self.manager, NV_ESC_RM_FREE, &mut request)?;
        check(request.status).context("freeing an object")
    }

    /// Sends a command to an object. The answer is written into `parameters`.
    pub fn control<T: Parameters>(
        &self,
        object: u32,
        command: u32,
        parameters: &mut T,
    ) -> Result<()> {
        let mut request = Control {
            client: self.client,
            object,
            command,
            parameters: (&raw mut *parameters) as u64,
            parameters_size: size_of::<T>() as u32,
            ..Control::zeroed()
        };
        send(&self.manager, NV_ESC_RM_CONTROL, &mut request)?;
        check(request.status).with_context(|| format!("command {command:#x}"))
    }

    /// Sends a request to the memory driver. In all of its structs, `status` is
    /// the last field.
    pub fn memory_request<T: MemoryParameters>(
        &self,
        number: u32,
        parameters: &mut T,
    ) -> Result<()> {
        ioctl(&self.memory, number.into(), parameters)
            .and_then(|()| check(parameters.status()))
            .with_context(|| format!("request {number:#x} to the memory driver"))
    }
}

/// A struct for the memory driver.
pub trait MemoryParameters: Parameters {
    fn status(&self) -> u32;
}

macro_rules! memory_parameters {
    ($($name:ident $(<const $added:ident>)?),* $(,)?) => {$(
        impl $(<const $added: usize>)? MemoryParameters for $name $(<$added>)? {
            fn status(&self) -> u32 {
                self.status
            }
        }
    )*};
}

memory_parameters!(
    Initialize,
    RegisterCard,
    RegisterAddressSpace,
    RegisterQueue,
    ReserveAddresses,
    MapMemory,
    FreeAddresses<const ADDED>,
);

pub fn open(path: impl AsRef<Path>) -> Result<File> {
    let path = path.as_ref();
    let file = OpenOptions::new().read(true).write(true).open(path);
    file.with_context(|| format!("opening {}", path.display()))
}

/// Sends a request to the resource manager. The request's number contains the
/// size of its struct, so the driver notices if we disagree about that.
pub fn send<T: Parameters>(file: &File, number: u32, parameters: &mut T) -> Result<()> {
    const READ_AND_WRITE: u64 = 3;
    let size = size_of::<T>() as u64;
    let request = READ_AND_WRITE << 30 | size << 16 | u64::from(b'F') << 8 | u64::from(number);
    ioctl(file, request, parameters).with_context(|| format!("request {number:#x} to the driver"))
}

fn ioctl<T: Parameters>(file: &File, request: u64, parameters: &mut T) -> Result<()> {
    loop {
        // SAFETY: `parameters` is a struct of the kind this request reads and
        // writes; tests/headers.rs checks that they match.
        let result = unsafe { libc::ioctl(file.as_raw_fd(), request, &raw mut *parameters) };
        if result == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        // A signal arrived while the driver was busy. Nothing happened yet.
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error.into());
        }
    }
}

/// Turns the driver's status into an error. 0 means that all went well.
pub fn check(status: u32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let known = ERRORS.iter().find(|(_, number)| *number == status);
    let name = known.map_or("see nvstatuscodes.h", |(name, _)| name);
    bail!("the driver answered with error {status:#x} ({name})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_unknown_versions() {
        let known = |text| Version::parse(text).unwrap().check().is_ok();
        assert!(known("550.54.14\n") && known("580.95.05") && known("621.73.07"));
        assert!(!known("550.40.07") && !known("535.309.01") && !known("622.10"));
        assert!(Version::parse("unknown").is_err());
    }
}
