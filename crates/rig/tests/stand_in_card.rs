//! Runs our runtime against a stand-in for NVIDIA's driver and card.
//!
//! This program has its own version of the functions `open` and `ioctl`. When
//! the runtime opens one of the driver's files, it gets a fake one, and its
//! requests end up here. The stand-in keeps track of objects and memory like
//! the driver, and answers. A second thread plays the card. It waits for the
//! doorbell, reads the queue, follows the commands, and runs the kernels in the
//! simulator, on the memory that the runtime set up.
//!
//! It is strict: whatever looks wrong is an error. But it only knows what we
//! know. If we misunderstood how the card works, it did too. Only a real card
//! can show that.
//!
//! ```sh
//! PTXAS=/path/to/ptxas cargo test -p rig --test stand_in_card -- --ignored
//! ```

use std::collections::{BTreeMap, HashMap, btree_map::Entry};
use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use compiler::ptx::{Function, Parameter};
use device::own_runtime::OwnRuntime;
use device::simulator::Simulator;
use device::{Argument, Device, ptxas, small_kernels};
use runtime::bits::Field;
use runtime::card_abi::*;
use runtime::cubin::KernelCode;
use runtime::driver_abi::*;

type Result<T = ()> = std::result::Result<T, String>;

macro_rules! demand {
    ($test:expr, $($message:tt)*) => {
        if !$test {
            return Err(format!($($message)*));
        }
    };
}

// ---------------------------------------------------------------- the driver

static DRIVER: Mutex<Option<Driver>> = Mutex::new(None);

fn driver() -> MutexGuard<'static, Option<Driver>> {
    DRIVER.lock().unwrap_or_else(|error| error.into_inner())
}

struct Driver {
    major: u32,
    text: &'static str,
    /// What the fake files are.
    files: HashMap<c_int, String>,
    objects: HashMap<u32, Object>,
    memory_driver_ready: bool,
    card_registered: bool,
    address_space: Option<u32>,
    /// What the card finds at which address.
    ranges: BTreeMap<u64, Range>,
    /// The addresses RM was told about, by memory object.
    manager_ranges: HashMap<u32, u64>,
    queue: Option<Queue>,
    card: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
    /// Machine code, and what it should do.
    programs: Vec<(KernelCode, Function)>,
    fault: Option<(u64, bool)>,
    launches: usize,
    complaints: Vec<String>,
}

#[derive(Clone, Copy)]
struct Object {
    parent: u32,
    class: u32,
    /// For memory: where this process can reach it, its size, and its file.
    pointer: *mut u8,
    bytes: u64,
    file: c_int,
}

// SAFETY: the pointers lead to memory that is mapped until the program ends.
unsafe impl Send for Object {}

struct Range {
    bytes: u64,
    memory: Option<u32>,
}

struct Queue {
    handle: u32,
    ring: u64,
    entries: u64,
    state: *mut u8,
    group: u32,
    registered: bool,
    started: bool,
    read: u64,
    /// The values of all methods, by subchannel and method.
    methods: HashMap<(u32, u32), u32>,
    broken: bool,
}

// SAFETY: as above.
unsafe impl Send for Queue {}

const TOKEN: u32 = 0x0123_4567;
const UUID: Uuid = *b"stand-in GPU 007";
const PAGE: u64 = 4096;

fn new_file(bytes: u64) -> c_int {
    // SAFETY: plain system calls with valid arguments.
    unsafe {
        let file = libc::memfd_create(c"stand-in".as_ptr(), 0);
        assert!(file >= 0 && libc::ftruncate(file, bytes as i64) == 0);
        file
    }
}

fn map(file: c_int, bytes: u64) -> *mut u8 {
    let access = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: this maps a new piece of memory.
    let pointer = unsafe {
        libc::mmap(
            null_mut(),
            bytes as usize,
            access,
            libc::MAP_SHARED,
            file,
            0,
        )
    };
    assert_ne!(pointer, libc::MAP_FAILED);
    pointer.cast()
}

/// Takes the place of the usual function for all code in this program.
#[unsafe(no_mangle)]
extern "C" fn open64(path: *const c_char, flags: c_int, mode: c_int) -> c_int {
    // SAFETY: the caller passes a proper path.
    let name = unsafe { CStr::from_ptr(path) }
        .to_string_lossy()
        .into_owned();
    let fake = ["/dev/nvidia", "/sys/module/nvidia/", "/proc/driver/nvidia/"];
    if fake.iter().any(|start| name.starts_with(start)) {
        let mut driver = driver();
        let driver = driver.as_mut().expect("no stand-in is running");
        let text = match name.as_str() {
            "/sys/module/nvidia/version" => driver.text.to_owned(),
            "/proc/driver/nvidia/gpus/0000:2d:00.0/information" => {
                "Model: \t\t Stand-in RTX 4070\nIRQ: 1\n".to_owned()
            }
            "/dev/nvidiactl" | "/dev/nvidia-uvm" | "/dev/nvidia3" => String::new(),
            _ => panic!("the runtime opened {name}"),
        };
        let file = new_file(0);
        // SAFETY: the text is valid for reading.
        let written = unsafe { libc::pwrite(file, text.as_ptr().cast(), text.len(), 0) };
        assert_eq!(written, text.len() as isize);
        driver.files.insert(file, name);
        return file;
    }
    // SAFETY: the same request, passed on.
    unsafe { libc::syscall(libc::SYS_openat, libc::AT_FDCWD, path, flags, mode) as c_int }
}

/// Takes the place of the usual function for all code in this program.
#[unsafe(no_mangle)]
extern "C" fn ioctl(file: c_int, request: c_ulong, data: *mut c_void) -> c_int {
    let mut driver = driver();
    if let Some(driver) = driver.as_mut()
        && let Some(name) = driver.files.get(&file).cloned()
    {
        let result = match name.as_str() {
            "/dev/nvidia-uvm" => driver.memory_request(request as u32, data),
            _ => driver.manager_request(&name, request, data),
        };
        let Err(complaint) = result else { return 0 };
        eprintln!("the stand-in complains: {complaint}");
        driver.complaints.push(complaint);
        // SAFETY: this is where the last error's number is kept.
        unsafe { *libc::__errno_location() = libc::EINVAL };
        return -1;
    }
    drop(driver);
    // SAFETY: the same request, passed on.
    unsafe { libc::syscall(libc::SYS_ioctl, file, request, data) as c_int }
}

/// Sees `data` as a struct. The runtime promised that it is one.
fn as_struct<'a, T: Parameters>(data: *mut c_void) -> &'a mut T {
    // SAFETY: the requests' sizes are checked where the driver checks them.
    unsafe { &mut *data.cast::<T>() }
}

fn read<T: Copy>(data: *const c_void, offset: usize) -> T {
    // SAFETY: only used inside the struct that `data` points to.
    unsafe { data.byte_add(offset).cast::<T>().read_unaligned() }
}

impl Driver {
    fn manager_request(&mut self, name: &str, request: c_ulong, data: *mut c_void) -> Result {
        let (number, size) = (request as u32 & 0xff, (request >> 16 & 0x3fff) as usize);
        demand!(
            request >> 30 == 3 && request >> 8 & 0xff == 0x46,
            "strange request {request:#x}"
        );
        let map_size = if self.major >= 580 { 64 } else { 56 };
        let expected = match number {
            NV_ESC_RM_ALLOC => 32,
            NV_ESC_RM_FREE => 16,
            NV_ESC_RM_CONTROL => 32,
            NV_ESC_RM_ALLOC_MEMORY => 56,
            NV_ESC_RM_MAP_MEMORY => 56,
            NV_ESC_RM_MAP_MEMORY_DMA => map_size,
            NV_ESC_CARD_INFO => size / 72 * 72,
            NV_ESC_REGISTER_FD => 4,
            _ => return Err(format!("unknown request {number:#x}")),
        };
        demand!(
            size == expected,
            "request {number:#x} has {size} bytes, not {expected}"
        );
        let card_file = matches!(number, NV_ESC_REGISTER_FD | NV_ESC_RM_ALLOC_MEMORY);
        let right_file = if card_file {
            "/dev/nvidia3"
        } else {
            "/dev/nvidiactl"
        };
        demand!(name == right_file, "request {number:#x} went to {name}");

        match number {
            NV_ESC_RM_ALLOC => self.create(as_struct(data)),
            NV_ESC_RM_FREE => {
                let free: &mut Free = as_struct(data);
                demand!(
                    self.object(free.object)?.parent == free.parent,
                    "{:#x} is not a child of {:#x}",
                    free.object,
                    free.parent
                );
                let used = self
                    .ranges
                    .values()
                    .any(|range| range.memory == Some(free.object));
                self.objects.remove(&free.object);
                // The memory driver keeps a range, but it leads nowhere now.
                self.manager_ranges.remove(&free.object);
                if used {
                    for range in self.ranges.values_mut() {
                        if range.memory == Some(free.object) {
                            range.memory = None;
                        }
                    }
                }
                Ok(())
            }
            NV_ESC_RM_CONTROL => self.control(as_struct(data)),
            NV_ESC_RM_ALLOC_MEMORY => {
                let share: &mut ShareMemory = as_struct(data);
                demand!(
                    share.class == NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
                    "wrong class"
                );
                demand!(
                    self.object(share.parent)?.class == NV01_DEVICE_0,
                    "wrong parent"
                );
                demand!(
                    !self.objects.contains_key(&share.object),
                    "the handle is taken"
                );
                let bytes = share.limit + 1;
                demand!(
                    share.address.is_multiple_of(PAGE) && bytes.is_multiple_of(PAGE),
                    "not whole pages"
                );
                // Touch all of it, to be sure that it is really there.
                for page in (0..bytes).step_by(PAGE as usize) {
                    // SAFETY: if this is wrong, the test crashes, as it should.
                    unsafe { ((share.address + page) as *const u8).read_volatile() };
                }
                let object = Object {
                    parent: share.parent,
                    class: share.class,
                    pointer: share.address as *mut u8,
                    bytes,
                    file: -1,
                };
                self.objects.insert(share.object, object);
                Ok(())
            }
            NV_ESC_RM_MAP_MEMORY => {
                let map: &mut MapForCpu = as_struct(data);
                let object = self.object(map.memory)?;
                demand!(object.file >= 0, "the CPU cannot see this object");
                demand!(
                    map.length <= object.bytes,
                    "the object is smaller than that"
                );
                let name = self.files.get(&map.file).map(String::as_str);
                demand!(name == Some("/dev/nvidia3"), "wrong file: {name:?}");
                // Now, mapping that file maps this memory.
                // SAFETY: both files are open.
                demand!(
                    unsafe { libc::dup2(object.file, map.file) } == map.file,
                    "dup2"
                );
                Ok(())
            }
            NV_ESC_RM_MAP_MEMORY_DMA => {
                let (memory, length): (u32, u64) = (read(data, 12), read(data, 24));
                let address: u64 = read(data, if self.major >= 580 { 48 } else { 40 });
                let addresses: u32 = read(data, 8);
                demand!(
                    self.object(addresses)?.class == NV01_MEMORY_VIRTUAL,
                    "wrong addresses"
                );
                demand!(self.object(memory)?.bytes == length, "wrong size");
                self.manager_ranges.insert(memory, address);
                Ok(())
            }
            NV_ESC_CARD_INFO => {
                let info: &mut CardInfo = as_struct(data);
                (info.valid, info.bus, info.id, info.minor) = (1, 0x2d, 0x2d00, 3);
                Ok(())
            }
            NV_ESC_REGISTER_FD => {
                let name = self.files.get(&as_struct::<RegisterFile>(data).control);
                demand!(
                    name.is_some_and(|name| name == "/dev/nvidiactl"),
                    "wrong file"
                );
                Ok(())
            }
            _ => unreachable!(),
        }
    }

    fn object(&self, handle: u32) -> Result<Object> {
        let object = self.objects.get(&handle).copied();
        object.ok_or_else(|| format!("there is no object {handle:#x}"))
    }

    fn create(&mut self, create: &mut Create) -> Result {
        let parameters = create.parameters as *mut c_void;
        let needs = match create.class {
            NV01_ROOT_CLIENT => None,
            NV01_DEVICE_0 => Some(NV01_ROOT_CLIENT),
            NV20_SUBDEVICE_0
            | NV01_MEMORY_LOCAL_USER
            | NV01_MEMORY_SYSTEM
            | NV01_MEMORY_VIRTUAL
            | FERMI_VASPACE_A
            | KEPLER_CHANNEL_GROUP_A
            | GT200_DEBUGGER => Some(NV01_DEVICE_0),
            TURING_USERMODE_A => Some(NV20_SUBDEVICE_0),
            FERMI_CONTEXT_SHARE_A | AMPERE_CHANNEL_GPFIFO_A => Some(KEPLER_CHANNEL_GROUP_A),
            ADA_COMPUTE_A => Some(AMPERE_CHANNEL_GPFIFO_A),
            class => return Err(format!("unknown class {class:#x}")),
        };
        if let Some(needs) = needs {
            let parent = self.object(create.parent)?.class;
            demand!(
                parent == needs,
                "{:#x} cannot be below {parent:#x}",
                create.class
            );
        }
        // Handles differ from run to run, so nobody relies on a certain one.
        let handle = 0xcafe_0000 + self.major * 1000 + self.objects.len() as u32;
        let handle = (handle..)
            .find(|handle| !self.objects.contains_key(handle))
            .unwrap();
        let mut object = Object {
            parent: create.parent,
            class: create.class,
            pointer: null_mut(),
            bytes: 0,
            file: -1,
        };
        match create.class {
            NV01_MEMORY_LOCAL_USER | NV01_MEMORY_SYSTEM => {
                let memory: &mut NewMemory = as_struct(parameters);
                let whole = memory.size > 0 && memory.size.is_multiple_of(memory.alignment);
                demand!(whole && memory.limit == memory.size - 1, "strange size");
                object.bytes = memory.size;
                object.file = new_file(memory.size);
                object.pointer = map(object.file, memory.size);
                // New memory is not empty. As a number, this is NaN, so using it
                // before writing to it will show.
                // SAFETY: the memory was just mapped with this size.
                unsafe { object.pointer.write_bytes(0xff, memory.size as usize) };
            }
            TURING_USERMODE_A => {
                object.bytes = 0x1_0000;
                object.file = new_file(object.bytes);
                object.pointer = map(object.file, object.bytes);
            }
            FERMI_CONTEXT_SHARE_A => {
                let share: &mut NewContextShare = as_struct(parameters);
                demand!(
                    self.object(share.address_space)?.class == FERMI_VASPACE_A,
                    "wrong address space"
                );
            }
            AMPERE_CHANNEL_GPFIFO_A => self.create_queue(handle, create.parent, parameters)?,
            GT200_DEBUGGER => {
                let debugger: &mut NewDebugger = as_struct(parameters);
                demand!(
                    self.object(debugger.compute)?.class == ADA_COMPUTE_A,
                    "wrong object"
                );
            }
            _ => {}
        }
        self.objects.insert(handle, object);
        create.object = handle;
        Ok(())
    }

    fn create_queue(&mut self, handle: u32, group: u32, parameters: *mut c_void) -> Result {
        // 610 has one more number in the middle.
        let (memory_at, offset_at) = if self.major >= 610 {
            (36, 72)
        } else {
            (32, 64)
        };
        let error: u32 = read(parameters, 0);
        demand!(
            self.object(error)?.class == NV01_MEMORY_SYSTEM,
            "no place for errors"
        );
        let share: u32 = read(parameters, 24);
        demand!(
            self.object(share)?.class == FERMI_CONTEXT_SHARE_A,
            "no context share"
        );
        let (ring, entries): (u64, u32) = (read(parameters, 8), read(parameters, 16));
        demand!(entries.is_power_of_two(), "{entries} entries");
        self.translate(ring, u64::from(entries) * 8)?;
        let memory = self.object(read(parameters, memory_at))?;
        let offset: u64 = read(parameters, offset_at);
        demand!(
            offset.is_multiple_of(0x200) && offset + 0x200 <= memory.bytes,
            "wrong offset"
        );
        // SAFETY: the offset was checked.
        let state = unsafe { memory.pointer.add(offset as usize) };
        // The driver prepares this part. The rest of the memory stays as it is.
        // SAFETY: as above.
        unsafe { state.write_bytes(0, 0x200) };
        self.queue = Some(Queue {
            handle,
            ring,
            entries: entries.into(),
            state,
            group,
            registered: false,
            started: false,
            read: 0,
            methods: HashMap::new(),
            broken: false,
        });
        Ok(())
    }

    fn control(&mut self, control: &mut Control) -> Result {
        let data = control.parameters as *mut c_void;
        let class = self.object(control.object)?.class;
        let schedule_size = if self.major >= 575 { 3 } else { 2 };
        let (needs, size) = match control.command {
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 => (NV01_ROOT_CLIENT, 32),
            NV0080_CTRL_CMD_GPU_GET_CLASSLIST => (NV01_DEVICE_0, 16),
            NV2080_CTRL_CMD_GPU_GET_GID_INFO => (NV20_SUBDEVICE_0, 268),
            NV2080_CTRL_CMD_GR_GET_INFO => (NV20_SUBDEVICE_0, 32),
            NVA06C_CTRL_CMD_GPFIFO_SCHEDULE => (KEPLER_CHANNEL_GROUP_A, schedule_size),
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN => (AMPERE_CHANNEL_GPFIFO_A, 4),
            NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES
            | NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO => {
                (GT200_DEBUGGER, control.parameters_size)
            }
            command => return Err(format!("unknown command {command:#x}")),
        };
        demand!(
            class == needs,
            "command {:#x} for {class:#x}",
            control.command
        );
        demand!(
            control.parameters_size == size,
            "command {:#x} has {} bytes, not {size}",
            control.command,
            control.parameters_size
        );
        match control.command {
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 => {
                demand!(as_struct::<CardId>(data).id == 0x2d00, "wrong card");
            }
            NV0080_CTRL_CMD_GPU_GET_CLASSLIST => {
                let list: &mut ClassList = as_struct(data);
                let classes = [ADA_COMPUTE_A, AMPERE_CHANNEL_GPFIFO_A, TURING_USERMODE_A];
                if list.list != 0 {
                    demand!(list.count == 3, "wrong count");
                    // SAFETY: the runtime made room for `count` numbers.
                    unsafe { (list.list as *mut [u32; 3]).write(classes) };
                }
                list.count = 3;
            }
            NV2080_CTRL_CMD_GPU_GET_GID_INFO => {
                as_struct::<CardUuid>(data).data[..16].copy_from_slice(&UUID);
            }
            NV2080_CTRL_CMD_GR_GET_INFO => {
                let info: &mut ComputeInfo = as_struct(data);
                for index in 0..info.count as usize {
                    // SAFETY: the runtime promised that there are `count` facts.
                    let fact = unsafe { &mut *(info.list as *mut ComputeFact).add(index) };
                    fact.data = match fact.index {
                        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS => 7,
                        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC => 6,
                        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC => 2,
                        NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM => 48,
                        index => return Err(format!("unknown fact {index:#x}")),
                    };
                }
            }
            NVA06C_CTRL_CMD_GPFIFO_SCHEDULE => {
                let queue = self.queue.as_mut().ok_or("there is no queue")?;
                demand!(
                    queue.group == control.object && read::<u8>(data, 0) == 1,
                    "wrong queue"
                );
                queue.started = true;
            }
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN => {
                as_struct::<QueueToken>(data).token = TOKEN;
            }
            NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES => {
                let errors: &mut ProcessorErrors = as_struct(data);
                let queue = self.queue.as_ref().map(|queue| queue.handle);
                demand!(queue == Some(errors.queue), "wrong queue");
                errors.bad_address_valid = self.fault.is_some().into();
            }
            NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO => {
                let bad: &mut BadAddresses = as_struct(data);
                if let Some((address, writing)) = self.fault {
                    bad.count = 1;
                    bad.list[0].address = address;
                    bad.list[0].access = writing.into();
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    // -------------------------------------------------------- memory requests

    fn memory_request(&mut self, number: u32, data: *mut c_void) -> Result {
        demand!(
            self.memory_driver_ready || matches!(number, UVM_INITIALIZE | UVM_MM_INITIALIZE),
            "request {number} came before the first one"
        );
        match number {
            UVM_INITIALIZE => self.memory_driver_ready = true,
            // Not all systems support this, and the runtime should not mind.
            UVM_MM_INITIALIZE => as_struct::<InitializeMemory>(data).status = NV_ERR_NOT_SUPPORTED,
            UVM_REGISTER_GPU => {
                demand!(as_struct::<RegisterCard>(data).card == UUID, "unknown card");
                self.card_registered = true;
            }
            UVM_REGISTER_GPU_VASPACE => {
                let register: &mut RegisterAddressSpace = as_struct(data);
                demand!(
                    self.card_registered && register.card == UUID,
                    "unknown card"
                );
                let class = self.object(register.address_space)?.class;
                demand!(class == FERMI_VASPACE_A, "this is not an address space");
                self.address_space = Some(register.address_space);
            }
            UVM_REGISTER_CHANNEL => {
                let register: &mut RegisterQueue = as_struct(data);
                demand!(
                    self.address_space.is_some(),
                    "there is no address space yet"
                );
                self.reserve(register.base, register.length)?;
                let queue = self.queue.as_mut().ok_or("there is no queue")?;
                demand!(queue.handle == register.queue, "wrong queue");
                queue.registered = true;
            }
            UVM_CREATE_EXTERNAL_RANGE => {
                let range: &mut ReserveAddresses = as_struct(data);
                self.reserve(range.base, range.length)?;
            }
            UVM_MAP_EXTERNAL_ALLOCATION => {
                let map: &mut MapMemory = as_struct(data);
                demand!(
                    self.address_space.is_some(),
                    "there is no address space yet"
                );
                demand!(
                    map.cards_count == 1 && map.cards[0].card == UUID,
                    "unknown card"
                );
                demand!(
                    map.cards[0].access == 1,
                    "kernels cannot read and write this"
                );
                demand!(self.object(map.memory)?.bytes == map.length, "wrong size");
                demand!(
                    self.manager_ranges.get(&map.memory) == Some(&map.base),
                    "RM was told another address"
                );
                let range = self
                    .ranges
                    .get_mut(&map.base)
                    .ok_or("nobody reserved this")?;
                demand!(
                    range.bytes == map.length && range.memory.is_none(),
                    "wrong range"
                );
                range.memory = Some(map.memory);
            }
            UVM_FREE => {
                let base: u64 = read(data, 0);
                let range = self.ranges.remove(&base).ok_or("there is nothing here")?;
                if self.major < 590 {
                    demand!(read::<u64>(data, 8) == range.bytes, "wrong size");
                }
            }
            _ => return Err(format!("unknown request {number}")),
        }
        Ok(())
    }

    fn reserve(&mut self, base: u64, bytes: u64) -> Result {
        demand!(
            base.is_multiple_of(PAGE) && bytes.is_multiple_of(PAGE),
            "not whole pages"
        );
        let before = self.ranges.range(..base + bytes).next_back();
        demand!(
            before.is_none_or(|(start, range)| start + range.bytes <= base),
            "something is at {base:#x} already"
        );
        self.ranges.insert(
            base,
            Range {
                bytes,
                memory: None,
            },
        );
        Ok(())
    }

    // --------------------------------------------------------------- the card

    /// Finds the memory at an address, as the card would: gives where that
    /// piece of memory starts, and the memory.
    fn find(&self, address: u64) -> Option<(u64, Object)> {
        let (start, range) = self.ranges.range(..=address).next_back()?;
        let object = self.objects.get(&range.memory?)?;
        (address < start + range.bytes).then_some((*start, *object))
    }

    /// Where this process can reach what the card has at `address`.
    fn translate(&self, address: u64, bytes: u64) -> Result<*mut u8> {
        let place = self
            .find(address)
            .filter(|(start, o)| address - start + bytes <= o.bytes);
        let (start, object) = place.ok_or_else(|| format!("the card finds no {address:#x}"))?;
        // SAFETY: it is inside the object, as was just checked.
        Ok(unsafe { object.pointer.add((address - start) as usize) })
    }

    fn word(&self, address: u64) -> Result<u32> {
        // SAFETY: `translate` checks that there is a word.
        Ok(unsafe { self.translate(address, 4)?.cast::<u32>().read_volatile() })
    }

    /// Does everything in the queue.
    fn work(&mut self) -> Result {
        loop {
            let queue = self.queue.as_mut().ok_or("there is no queue")?;
            demand!(
                queue.registered && queue.started,
                "the queue is not running"
            );
            // SAFETY: the driver checked this address when it made the queue.
            let put = unsafe { queue.state.add(0x8c).cast::<u32>().read_volatile() };
            demand!(
                u64::from(put) < queue.entries,
                "the ring has no entry {put}"
            );
            if queue.broken || queue.read == u64::from(put) {
                return Ok(());
            }
            let at = queue.ring + 8 * queue.read;
            queue.read = (queue.read + 1) % queue.entries;
            let (low, high) = (self.word(at)?, self.word(at + 4)?);
            demand!(low & 3 == 0 && high >> 31 == 0, "strange entry");
            let address = u64::from(high & 0xff) << 32 | u64::from(low);
            let count = high >> 10 & 0x1f_ffff;
            self.commands(address, count.into())?;
        }
    }

    fn commands(&mut self, start: u64, count: u64) -> Result {
        let mut at = 0;
        while at < count {
            let header = self.word(start + 4 * at)?;
            demand!(header >> 29 == 1, "strange command {header:#x}");
            let (method, part) = ((header & 0xfff) * 4, header >> 13 & 7);
            let values = u64::from(header >> 16 & 0x1fff);
            demand!(at + 1 + values <= count, "a command goes on after the end");
            for index in 0..values {
                let value = self.word(start + 4 * (at + 1 + index))?;
                self.method(part, method + 4 * index as u32, value)?;
                if self.queue.as_ref().is_some_and(|queue| queue.broken) {
                    return Ok(());
                }
            }
            at += 1 + values;
        }
        Ok(())
    }

    fn method(&mut self, part: u32, method: u32, value: u32) -> Result {
        let queue = self.queue.as_mut().ok_or("there is no queue")?;
        // The first methods belong to the queue itself.
        let part = if (4..0x100).contains(&method) {
            0
        } else {
            part
        };
        queue.methods.insert((part, method), value);
        let get = |method: u32| -> Result<u32> {
            let value = queue.methods.get(&(part, method)).copied();
            value.ok_or_else(|| format!("method {method:#x} was never set"))
        };
        match (part, method) {
            (COMPUTE, 0) => demand!(value == ADA_COMPUTE_A, "wrong class"),
            (COMPUTE, 0x2c0) => {
                demand!(value == 9 && get(0)? == ADA_COMPUTE_A, "strange launch");
                let windows = [get(0x2a0)?, get(0x7b0)?];
                demand!(windows == [0x7294, 0x7293], "strange windows");
                let local = u64::from(get(0x790)?) << 32 | u64::from(get(0x794)?);
                let per_pair = u64::from(get(0x2e4)?) << 32 | u64::from(get(0x2e8)?);
                self.translate(local, per_pair * 42)?;
                let description = u64::from(self.queue_method(0x2b4)?) << 8;
                self.launch(description)?;
            }
            // Store a number, once everything before is done.
            (0, 0x6c) => {
                demand!(value == 1 | 1 << 20 | 1 << 24, "strange request {value:#x}");
                let address = u64::from(get(0x60)?) << 32 | u64::from(get(0x5c)?);
                let number = u64::from(get(0x68)?) << 32 | u64::from(get(0x64)?);
                let place = self.translate(address, 8)?;
                // SAFETY: `translate` checks that there is room. The order makes
                // sure that whoever sees this number sees all results.
                unsafe { &*place.cast::<std::sync::atomic::AtomicU64>() }.store(number, SeqCst);
            }
            (COMPUTE, 0x2a0..=0x2a4 | 0x7b0..=0x7b4 | 0x790..=0x794 | 0x2e4..=0x2ec | 0x2b4)
            | (0, 0x5c..=0x68) => {}
            _ => return Err(format!("unknown method {method:#x} of part {part}")),
        }
        Ok(())
    }

    fn queue_method(&self, method: u32) -> Result<u32> {
        let queue = self.queue.as_ref().ok_or("there is no queue")?;
        let value = queue.methods.get(&(COMPUTE, method)).copied();
        value.ok_or_else(|| format!("method {method:#x} was never set"))
    }

    /// Runs a kernel on the memory that is at the addresses it was given.
    fn launch(&mut self, description: u64) -> Result {
        use qmd::*;
        let words = (0..64).map(|word| self.word(description + 4 * word));
        let words: Vec<u32> = words.collect::<Result<_>>()?;
        let get = |field: Field| -> u64 {
            let bits = (field.low..=field.high).rev();
            bits.fold(0, |all, bit| {
                all << 1 | u64::from(words[bit as usize / 32] >> (bit % 32) & 1)
            })
        };
        let address = |lower, upper| get(upper) << 32 | get(lower);
        demand!(
            get(QMD_MAJOR_VERSION) == 3 && get(SASS_VERSION) == 0x89,
            "wrong version"
        );
        demand!(get(CONSTANT_BUFFER_VALID) == 1, "there are no constants");
        demand!(
            get(CONSTANT_BUFFER_INVALIDATE) == 1,
            "the constants may be old ones"
        );
        demand!(
            get(CWD_MEMBAR_TYPE) == CWD_MEMBAR_TYPE_L1_SYSMEMBAR,
            "nobody sees the results"
        );
        demand!(
            get(CTA_RASTER_HEIGHT) == 1 && get(CTA_RASTER_DEPTH) == 1,
            "wrong shape"
        );
        let blocks = get(CTA_RASTER_WIDTH);
        demand!(
            get(CTA_THREAD_DIMENSION0) == 128 && blocks > 0,
            "wrong number of threads"
        );

        let code = address(PROGRAM_ADDRESS_LOWER, PROGRAM_ADDRESS_UPPER);
        demand!(
            code.is_multiple_of(128),
            "the code is not at a multiple of 128"
        );
        let early = address(
            PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED,
            PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED,
        );
        demand!(early << 8 == code, "wrong code is fetched ahead");
        let mut function = None;
        for (kernel, candidate) in &self.programs {
            let bytes = &kernel.code;
            if let Ok(pointer) = self.translate(code, bytes.len() as u64) {
                // SAFETY: `translate` checked that this much is there.
                let there = unsafe { std::slice::from_raw_parts(pointer, bytes.len()) };
                if there == bytes {
                    let registers = get(REGISTER_COUNT_V);
                    demand!(
                        registers == u64::from(kernel.registers),
                        "{registers} registers"
                    );
                    function = Some(candidate.clone());
                }
            }
        }
        let function = function.ok_or("nobody knows this machine code")?;

        let constants = address(CONSTANT_BUFFER_ADDR_LOWER, CONSTANT_BUFFER_ADDR_UPPER);
        demand!(
            get(CONSTANT_BUFFER_SIZE_SHIFTED4) * 16 >= 0x160 + 44,
            "too few constants"
        );
        demand!(
            self.word(constants)? == 128,
            "the kernel sees a wrong block size"
        );
        demand!(
            u64::from(self.word(constants + 12)?) == blocks,
            "and a wrong number of blocks"
        );
        // Here, the lower half comes first.
        let windows = [0x18, 0x1c, 0x20, 0x24].map(|offset| self.word(constants + offset));
        demand!(
            windows == [Ok(0), Ok(0x7294), Ok(0), Ok(0x7293)],
            "the kernel sees wrong windows: {windows:x?}"
        );

        // One allocation in the simulator for each piece of memory in use.
        let mut simulator = Simulator::default();
        let mut pieces: BTreeMap<u64, (u64, Object)> = BTreeMap::new();
        let mut arguments = Vec::new();
        let mut offset = constants + 0x160;
        let mut threads = 0;
        for parameter in function.parameters() {
            if !matches!(parameter, Parameter::Buffer(_)) {
                threads = self.word(offset)?;
                arguments.push(Argument::Int(threads));
                offset += 4;
                continue;
            }
            let low = self.word(offset)?;
            let address = u64::from(self.word(offset + 4)?) << 32 | u64::from(low);
            offset += 8;
            let Some((start, object)) = self.find(address) else {
                self.fault = Some((address, false));
                self.queue.as_mut().ok_or("there is no queue")?.broken = true;
                return Ok(());
            };
            if let Entry::Vacant(piece) = pieces.entry(start) {
                let place = simulator.allocate(object.bytes as usize).map_err(text)?;
                simulator.write(place, numbers(&object)).map_err(text)?;
                piece.insert((place, object));
            }
            arguments.push(Argument::Address(pieces[&start].0 + (address - start)));
        }
        demand!(
            u64::from(threads.div_ceil(128)) == blocks,
            "wrong number of blocks"
        );

        simulator.load(&[function]).map_err(text)?;
        simulator.launch(0, &arguments, threads).map_err(text)?;
        for (place, object) in pieces.values() {
            simulator.read(*place, numbers(object)).map_err(text)?;
        }
        self.launches += 1;
        Ok(())
    }
}

fn text(error: impl std::fmt::Debug) -> String {
    format!("{error:?}")
}

/// All of an object's memory, as numbers.
#[allow(clippy::mut_from_ref)]
fn numbers(object: &Object) -> &mut [f32] {
    // SAFETY: the object has this much memory, and while the card works, the
    // runtime must not touch the same part.
    unsafe {
        std::slice::from_raw_parts_mut(
            object.pointer.cast(),
            object.bytes as usize / size_of::<f32>(),
        )
    }
}

/// The card: waits for the doorbell, then works.
fn card(stop: &AtomicBool) {
    let mut doorbell = None;
    while !stop.load(SeqCst) {
        let Some(bell) = doorbell else {
            let driver = driver();
            let objects = driver.iter().flat_map(|driver| driver.objects.values());
            let page = objects
                .into_iter()
                .find(|object| object.class == TURING_USERMODE_A);
            // SAFETY: the doorbell is inside its page, which stays mapped.
            doorbell = page.map(|page| unsafe { &*page.pointer.add(0x90).cast::<AtomicU32>() });
            drop(driver);
            std::thread::yield_now();
            continue;
        };
        if bell.swap(0, SeqCst) != TOKEN {
            std::thread::yield_now();
            continue;
        }
        if let Some(driver) = driver().as_mut()
            && let Err(complaint) = driver.work()
        {
            eprintln!("the stand-in's card complains: {complaint}");
            driver.complaints.push(complaint);
            driver.queue.as_mut().unwrap().broken = true;
        }
    }
}

// ----------------------------------------------------------------- the tests

/// There is only one driver, so only one test can use it at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Runs something with a stand-in for this driver version. Gives the number of
/// kernels that were launched.
fn with_driver(version: &'static str, test: impl FnOnce()) -> usize {
    let _turn = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let stop = Arc::new(AtomicBool::new(false));
    let thread = std::thread::spawn({
        let stop = stop.clone();
        move || card(&stop)
    });
    *driver() = Some(Driver {
        major: version[..3].parse().unwrap(),
        text: version,
        files: HashMap::new(),
        objects: HashMap::new(),
        memory_driver_ready: false,
        card_registered: false,
        address_space: None,
        ranges: BTreeMap::new(),
        manager_ranges: HashMap::new(),
        queue: None,
        card: Some((stop, thread)),
        programs: Vec::new(),
        fault: None,
        launches: 0,
        complaints: Vec::new(),
    });
    learn(&[small_kernels::copy()]);
    learn(&[small_kernels::add_one()]);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(test));

    let mut driver = driver().take().unwrap();
    let (stop, thread) = driver.card.take().unwrap();
    stop.store(true, SeqCst);
    thread.join().unwrap();
    assert_eq!(driver.complaints, [] as [String; 0], "driver {version}");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    driver.launches
}

/// Tells the stand-in what some machine code does.
fn learn(functions: &[Function]) {
    let kernels = runtime::cubin::parse(&ptxas::assemble(functions).unwrap()).unwrap();
    let mut driver = driver();
    let driver = driver.as_mut().unwrap();
    for kernel in kernels {
        let mut functions = functions.iter();
        let function = functions.find(|function| function.name == kernel.name);
        driver.programs.push((kernel, function.unwrap().clone()));
    }
}

/// One version from each stretch between two changes of a struct we use.
const VERSIONS: [&str; 9] = [
    "550.54.14",
    "570.211.01",
    "575.64.05",
    "580.95.05",
    "590.48.01",
    "595.84",
    "610.57.04",
    "615.78.08",
    "621.73.07",
];

#[test]
#[ignore = "needs ptxas"]
fn all_steps_pass_with_every_kind_of_driver() {
    for version in VERSIONS {
        let launches = with_driver(version, || {
            let mut device = OwnRuntime::open(&mut |_| {}).unwrap();
            rig::steps::check(&mut device).unwrap();
        });
        assert!(launches > 5000, "only {launches} launches");
    }
}

#[test]
#[ignore = "needs ptxas"]
fn a_crash_is_explained() {
    with_driver("580.95.05", || {
        let mut device = OwnRuntime::open(&mut |_| {}).unwrap();
        device.load(&[small_kernels::add_one()]).unwrap();
        let buffer = device.allocate(4096).unwrap();
        let bad = Argument::Address(buffer + (1 << 20));
        let arguments = [bad, Argument::Int(0), Argument::Int(0), Argument::Int(1)];
        device.launch(0, &arguments, 1).unwrap();
        let report = device.read(buffer, &mut [0.0]).unwrap_err().to_string();
        assert!(report.starts_with("add_one crashed"), "{report}");
        let place = format!(
            "{} bytes past the end of the 4096 at {buffer:#x}",
            (1 << 20) - 4096
        );
        assert!(report.contains(&place), "{report}");
        // The queue is broken now. That must be an error, not a wrong result.
        assert!(device.read(buffer, &mut [0.0]).is_err());
    });
}

/// Our runtime, but it tells the stand-in about each program first.
struct Spy(OwnRuntime);

impl Device for Spy {
    fn load(&mut self, functions: &[Function]) -> anyhow::Result<()> {
        learn(functions);
        self.0.load(functions)
    }
    fn allocate(&mut self, bytes: usize) -> anyhow::Result<u64> {
        self.0.allocate(bytes)
    }
    fn write(&mut self, address: u64, data: &[f32]) -> anyhow::Result<()> {
        self.0.write(address, data)
    }
    fn read(&mut self, address: u64, data: &mut [f32]) -> anyhow::Result<()> {
        self.0.read(address, data)
    }
    fn launch(
        &mut self,
        function: usize,
        arguments: &[Argument],
        threads: u32,
    ) -> anyhow::Result<()> {
        self.0.launch(function, arguments, threads)
    }
    fn reset(&mut self) -> anyhow::Result<()> {
        self.0.reset()
    }
}

#[test]
#[ignore = "needs ptxas"]
fn random_programs_give_the_right_results() {
    with_driver("580.95.05", || {
        let mut device: Box<dyn Device> = Box::new(Spy(OwnRuntime::open(&mut |_| {}).unwrap()));
        for seed in 0..100 {
            device = rig::fuzz::check(seed, device).unwrap();
        }
    });
}
