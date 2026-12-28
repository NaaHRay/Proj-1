//! Opens the card, and hands out its memory.

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use anyhow::{Context, Result, bail, ensure};

use crate::driver::{self, Driver, check, send};
use crate::driver_abi::*;

const PAGE: u64 = 4 << 10;
const BIG_PAGE: u64 = 2 << 20;

/// The next free address for memory that the CPU can see too. The card's queue
/// only understands addresses below 2^40, and these stay well below that.
static NEXT_SHARED: AtomicU64 = AtomicU64::new(0x10_0000_0000);
const END_OF_SHARED: u64 = 0x20_0000_0000;
/// The next free address for memory that only the card sees.
static NEXT_CARD: AtomicU64 = AtomicU64::new(END_OF_SHARED);
/// Addresses from here on are for the windows in [`crate::queue`].
const END_OF_CARD: u64 = 0x7200_0000_0000;

/// Takes addresses that were never used before.
///
/// They are not used again after the memory is freed. There are more than
/// enough, and it means that the card cannot confuse old memory with new.
/// Between two pieces is a gap, so running off the end of one is an error and
/// not a silent mistake.
fn new_addresses(next: &AtomicU64, end: u64, bytes: u64) -> Result<u64> {
    let step = bytes.next_multiple_of(BIG_PAGE) + BIG_PAGE;
    let address = next.fetch_add(step, Relaxed);
    ensure!(address + step <= end, "this program used up all addresses");
    Ok(address)
}

/// A piece of memory. The card uses the same address for it as the CPU.
#[derive(Debug)]
pub struct Memory {
    pub address: u64,
    pub bytes: usize,
    handle: u32,
    seen_by_cpu: bool,
}

impl Memory {
    /// The memory as the CPU sees it.
    ///
    /// The card may change it at any time, which Rust knows nothing about. Only
    /// touch parts that no running kernel uses.
    pub fn pointer(&self) -> *mut u8 {
        assert!(self.seen_by_cpu, "only the card can see this memory");
        self.address as *mut u8
    }

    /// The number the driver knows it by.
    pub fn handle(&self) -> u32 {
        self.handle
    }
}

/// How large the card's compute part is.
#[derive(Clone, Copy, Debug)]
pub struct Size {
    /// The most pairs of processors this kind of card can have. Some may be
    /// switched off.
    pub processor_pairs: u32,
    pub processors_per_pair: u32,
    /// How many groups of 32 threads a processor works on at the same time.
    pub groups_per_processor: u32,
}

pub struct Card {
    pub driver: Driver,
    pub name: String,
    pub size: Size,
    pub uuid: Uuid,
    /// The 0 of /dev/nvidia0.
    minor: u32,
    file: File,
    /// Files behind memory the CPU can see. They only have to stay open.
    mapped: Vec<File>,
    pub device: u32,
    subdevice: u32,
    /// The addresses the card's kernels use.
    pub address_space: u32,
    /// RM keeps a second list of addresses, for itself.
    virtual_memory: u32,
}

impl Card {
    /// Finds the first card this runtime supports. `report` hears about each
    /// step before it happens, so if something freezes, you know what it was.
    pub fn open(report: &mut dyn FnMut(&str)) -> Result<Self> {
        report("connecting to NVIDIA's kernel driver");
        let driver = Driver::open()?;
        report(&format!(
            "looking for a card (driver {}.{})",
            driver.version.major, driver.version.minor
        ));
        let mut found = Vec::new();
        for info in list_cards(&driver)? {
            let name = name(&info);
            let file = open_card(&driver, info.minor)?;
            let device = create_device(&driver, info.id)?;
            let classes = classes(&driver, device)?;
            if classes.contains(&ADA_COMPUTE_A) {
                for (class, what) in [
                    (AMPERE_CHANNEL_GPFIFO_A, "queue"),
                    (TURING_USERMODE_A, "doorbell"),
                ] {
                    ensure!(
                        classes.contains(&class),
                        "{name} has an unknown kind of {what}"
                    );
                }
                report(&format!("opening {name}"));
                return Self::set_up(driver, name, info.minor, file, device);
            }
            driver.free(driver.client, device)?;
            found.push(name);
        }
        bail!("no card of the RTX 40 generation found, only {found:?}")
    }

    fn set_up(driver: Driver, name: String, minor: u32, file: File, device: u32) -> Result<Self> {
        let subdevice = driver.create(device, NV20_SUBDEVICE_0, &mut NewSubdevice::zeroed())?;
        let virtual_memory = driver.create(
            device,
            NV01_MEMORY_VIRTUAL,
            &mut NewVirtualMemory {
                limit: (1 << 49) - 1,
                ..NewVirtualMemory::zeroed()
            },
        )?;
        let size = read_size(&driver, subdevice)?;

        // "Externally owned" means that the memory driver is in charge of what
        // is where, instead of RM.
        let address_space = driver.create(
            device,
            FERMI_VASPACE_A,
            &mut NewAddressSpace {
                flags: NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED
                    | NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING,
                base: 0x1000,
                size: 0x1_ffff_fb00_0000,
                ..NewAddressSpace::zeroed()
            },
        )?;

        let mut answer = CardUuid {
            flags: NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY,
            length: size_of::<Uuid>() as u32,
            ..CardUuid::zeroed()
        };
        driver.control(subdevice, NV2080_CTRL_CMD_GPU_GET_GID_INFO, &mut answer)?;
        let uuid = *answer.data.first_chunk().expect("256 is more than 16");

        // Introduce the card and its addresses to the memory driver.
        driver.memory_request(
            UVM_REGISTER_GPU,
            &mut RegisterCard {
                card: uuid,
                control: -1,
                ..RegisterCard::zeroed()
            },
        )?;
        driver.memory_request(
            UVM_REGISTER_GPU_VASPACE,
            &mut RegisterAddressSpace {
                card: uuid,
                control: driver.manager.as_raw_fd(),
                client: driver.client,
                address_space,
                status: 0,
            },
        )?;
        Ok(Self {
            driver,
            name,
            size,
            uuid,
            minor,
            file,
            mapped: Vec::new(),
            device,
            subdevice,
            address_space,
            virtual_memory,
        })
    }

    /// Sets aside memory on the card. Only the card can see it.
    pub fn allocate(&self, bytes: usize) -> Result<Memory> {
        let bytes = (bytes as u64).max(1);
        // Big pages are faster for the card to look up, but waste more.
        let page = if bytes >= 4 * BIG_PAGE {
            BIG_PAGE
        } else {
            PAGE
        };
        let bytes = bytes.next_multiple_of(page);
        let handle = self
            .create_memory(bytes, page, NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS)
            .with_context(|| format!("asking the card for {} MB", bytes / 1_000_000))?;
        let address = new_addresses(&NEXT_CARD, END_OF_CARD, bytes)?;
        self.finish_memory(address, bytes, handle, false)
    }

    /// Sets aside memory on the card for the queue. The CPU can see it as well,
    /// but only write to it quickly, not read.
    pub fn allocate_for_queue(&mut self, bytes: usize) -> Result<Memory> {
        let bytes = (bytes as u64).next_multiple_of(PAGE);
        let handle = self.create_memory(bytes, PAGE, NVOS32_ATTR_PHYSICALITY_CONTIGUOUS)?;
        let address = new_addresses(&NEXT_SHARED, END_OF_SHARED, bytes)?;
        self.map_for_cpu(handle, bytes, Some(address))?;
        self.finish_memory(address, bytes, handle, true)
    }

    /// Sets aside some of the computer's memory that the card can use too.
    pub fn allocate_shared(&self, bytes: usize) -> Result<Memory> {
        let bytes = (bytes as u64).max(1).next_multiple_of(PAGE);
        let address = new_addresses(&NEXT_SHARED, END_OF_SHARED, bytes)?;
        // SAFETY: this asks for new memory at an address nobody uses, and fails
        // if somebody does.
        let mapped = unsafe {
            libc::mmap(
                address as *mut c_void,
                bytes as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        ensure!(
            mapped as u64 == address,
            "cannot get memory at address {address:#x}: {}",
            io::Error::last_os_error()
        );

        /// For this one request, we choose the handle. Any number will do.
        static NEXT_HANDLE: AtomicU64 = AtomicU64::new(0x1000);
        let mut request = ShareMemory {
            client: self.driver.client,
            parent: self.device,
            object: NEXT_HANDLE.fetch_add(1, Relaxed) as u32,
            class: NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
            flags: NVOS02_FLAGS_PHYSICALITY.of(NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS)
                | NVOS02_FLAGS_COHERENCY.of(NVOS02_FLAGS_COHERENCY_CACHED)
                | NVOS02_FLAGS_MAPPING.of(NVOS02_FLAGS_MAPPING_NO_MAP),
            address,
            limit: bytes - 1,
            file: -1,
            ..ShareMemory::zeroed()
        };
        send(&self.file, NV_ESC_RM_ALLOC_MEMORY, &mut request)?;
        check(request.status).context("sharing memory with the card")?;
        self.finish_memory(address, bytes, request.object, true)
    }

    /// Creates memory for RM itself, and gives its handle.
    pub fn allocate_for_driver(&self, bytes: u64) -> Result<u32> {
        let mut request = NewMemory {
            owner: self.driver.client,
            kind: NVOS32_TYPE_NOTIFIER,
            flags: ALLOCATION_FLAGS,
            attributes: NVOS32_ATTR_PHYSICALITY.of(NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS)
                | NVOS32_ATTR_LOCATION.of(NVOS32_ATTR_LOCATION_PCI),
            attributes2: NVOS32_ATTR2_ZBC.of(NVOS32_ATTR2_ZBC_PREFER_NO_ZBC)
                | NVOS32_ATTR2_GPU_CACHEABLE.of(NVOS32_ATTR2_GPU_CACHEABLE_NO),
            format: MEMORY_FORMAT,
            size: bytes,
            alignment: PAGE,
            limit: bytes - 1,
            ..NewMemory::zeroed()
        };
        self.driver
            .create(self.device, NV01_MEMORY_SYSTEM, &mut request)
    }

    /// The page with the doorbell.
    pub fn map_doorbell(&mut self) -> Result<*mut u32> {
        const BYTES: u64 = 0x1_0000;
        let handle = self
            .driver
            .create_plain(self.subdevice, TURING_USERMODE_A)?;
        let page = self.map_for_cpu(handle, BYTES, None)?;
        // SAFETY: the doorbell is inside the page that was just mapped.
        Ok(unsafe { page.byte_add(NVC361_NOTIFY_CHANNEL_PENDING as usize).cast() })
    }

    /// Gives memory back. The card must be done with it.
    pub fn free(&self, memory: Memory) -> Result<()> {
        self.driver.free(self.device, memory.handle)?;
        // Newer drivers know how long each range is.
        if self.driver.version.major >= 590 {
            self.free_addresses(memory.address, [])?;
        } else {
            self.free_addresses(memory.address, [memory.bytes as u64])?;
        }
        if memory.seen_by_cpu {
            // SAFETY: `memory` was the only way to reach this, and it is gone
            // after this function.
            unsafe { libc::munmap(memory.address as *mut c_void, memory.bytes) };
        }
        Ok(())
    }

    fn free_addresses<const ADDED: usize>(&self, base: u64, added: [u64; ADDED]) -> Result<()> {
        let mut request = FreeAddresses {
            base,
            added,
            status: 0,
        };
        self.driver.memory_request(UVM_FREE, &mut request)
    }

    /// Creates memory on the card, and gives its handle.
    fn create_memory(&self, bytes: u64, page: u64, layout: u32) -> Result<u32> {
        let (page_size, huge) = if page == BIG_PAGE {
            (NVOS32_ATTR_PAGE_SIZE_HUGE, NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB)
        } else {
            (
                NVOS32_ATTR_PAGE_SIZE_DEFAULT,
                NVOS32_ATTR2_PAGE_SIZE_HUGE_DEFAULT,
            )
        };
        let mut request = NewMemory {
            owner: self.driver.client,
            kind: NVOS32_TYPE_IMAGE,
            flags: ALLOCATION_FLAGS | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM,
            attributes: NVOS32_ATTR_PHYSICALITY.of(layout)
                | NVOS32_ATTR_LOCATION.of(NVOS32_ATTR_LOCATION_VIDMEM)
                | NVOS32_ATTR_PAGE_SIZE.of(page_size),
            attributes2: NVOS32_ATTR2_ZBC.of(NVOS32_ATTR2_ZBC_PREFER_NO_ZBC)
                | NVOS32_ATTR2_GPU_CACHEABLE.of(NVOS32_ATTR2_GPU_CACHEABLE_YES)
                | NVOS32_ATTR2_PAGE_SIZE_HUGE.of(huge),
            format: MEMORY_FORMAT,
            size: bytes,
            alignment: page,
            limit: bytes - 1,
            ..NewMemory::zeroed()
        };
        self.driver
            .create(self.device, NV01_MEMORY_LOCAL_USER, &mut request)
    }

    /// Makes an object's memory visible to the CPU, at `address` if given.
    fn map_for_cpu(
        &mut self,
        memory: u32,
        bytes: u64,
        address: Option<u64>,
    ) -> Result<*mut c_void> {
        // The driver prepares one mapping per open file, so each needs its own.
        let file = open_card(&self.driver, self.minor)?;
        let mut request = MapForCpu {
            client: self.driver.client,
            device: self.device,
            memory,
            length: bytes,
            file: file.as_raw_fd(),
            ..MapForCpu::zeroed()
        };
        send(&self.driver.manager, NV_ESC_RM_MAP_MEMORY, &mut request)?;
        check(request.status).context("making the card's memory visible to the CPU")?;

        let fixed = if address.is_some() {
            libc::MAP_FIXED_NOREPLACE
        } else {
            0
        };
        // SAFETY: this maps the file somewhere that is not in use yet.
        let mapped = unsafe {
            libc::mmap(
                address.map_or(null_mut(), |address| address as *mut c_void),
                bytes as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | fixed,
                file.as_raw_fd(),
                0,
            )
        };
        ensure!(
            mapped != libc::MAP_FAILED && address.is_none_or(|address| address == mapped as u64),
            "cannot see the card's memory from the CPU: {}",
            io::Error::last_os_error()
        );
        self.mapped.push(file);
        Ok(mapped)
    }

    /// Makes memory visible to the card at `address`.
    fn finish_memory(
        &self,
        address: u64,
        bytes: u64,
        handle: u32,
        seen_by_cpu: bool,
    ) -> Result<Memory> {
        self.driver.memory_request(
            UVM_CREATE_EXTERNAL_RANGE,
            &mut ReserveAddresses {
                base: address,
                length: bytes,
                status: 0,
            },
        )?;
        // Tell RM about the address too.
        if self.driver.version.major >= 580 {
            self.map_for_manager::<2>(address, bytes, handle)?;
        } else {
            self.map_for_manager::<0>(address, bytes, handle)?;
        }

        // This struct has room for 256 cards.
        let mut request = Box::new(MapMemory {
            base: address,
            length: bytes,
            cards_count: 1,
            control: self.driver.manager.as_raw_fd(),
            client: self.driver.client,
            memory: handle,
            ..MapMemory::zeroed()
        });
        request.cards[0].card = self.uuid;
        request.cards[0].access = UvmGpuMappingTypeReadWriteAtomic;
        self.driver
            .memory_request(UVM_MAP_EXTERNAL_ALLOCATION, &mut *request)?;
        Ok(Memory {
            address,
            bytes: bytes as usize,
            handle,
            seen_by_cpu,
        })
    }

    fn map_for_manager<const ADDED: usize>(
        &self,
        address: u64,
        bytes: u64,
        memory: u32,
    ) -> Result<()> {
        let mut request = MapForCard::<ADDED> {
            client: self.driver.client,
            device: self.device,
            addresses: self.virtual_memory,
            memory,
            length: bytes,
            flags: NVOS46_FLAGS_PAGE_SIZE.of(NVOS46_FLAGS_PAGE_SIZE_4KB)
                | NVOS46_FLAGS_CACHE_SNOOP.of(NVOS46_FLAGS_CACHE_SNOOP_ENABLE)
                | NVOS46_FLAGS_DMA_OFFSET_FIXED.of(NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE),
            address,
            ..MapForCard::zeroed()
        };
        send(&self.driver.manager, NV_ESC_RM_MAP_MEMORY_DMA, &mut request)?;
        check(request.status).context("giving memory an address")?;
        ensure!(
            request.address == address,
            "the driver chose another address"
        );
        Ok(())
    }

    /// Addresses for the memory driver to use for the queue itself.
    pub fn addresses_for_queue(&self, bytes: u64) -> Result<u64> {
        new_addresses(&NEXT_SHARED, END_OF_SHARED, bytes)
    }
}

/// What the two launchers this is based on ask for.
const ALLOCATION_FLAGS: u32 = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED
    | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED
    | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
    | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
/// The same goes for this. NVIDIA does not explain it.
const MEMORY_FORMAT: u32 = 6;

fn list_cards(driver: &Driver) -> Result<Vec<CardInfo>> {
    let mut list = CardList([CardInfo::zeroed(); 64]);
    send(&driver.manager, NV_ESC_CARD_INFO, &mut list)?;
    let mut cards = list.0.to_vec();
    cards.retain(|card| card.valid != 0);
    ensure!(!cards.is_empty(), "the driver knows of no card");
    Ok(cards)
}

#[repr(C)]
struct CardList([CardInfo; 64]);
// SAFETY: it is `repr(C)` and holds only numbers.
unsafe impl Parameters for CardList {}

/// The name on the box. The driver shows it in a text file.
fn name(card: &CardInfo) -> String {
    let path = format!(
        "/proc/driver/nvidia/gpus/{:04x}:{:02x}:{:02x}.{:x}/information",
        card.domain, card.bus, card.slot, card.function
    );
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let model = text.lines().find_map(|line| line.strip_prefix("Model:"));
    model.map_or_else(
        || "an unnamed card".to_owned(),
        |name| name.trim().to_owned(),
    )
}

/// Opens the card's own device file.
fn open_card(driver: &Driver, minor: u32) -> Result<File> {
    let file = driver::open(format!("/dev/nvidia{minor}"))?;
    let mut request = RegisterFile {
        control: driver.manager.as_raw_fd(),
    };
    send(&file, NV_ESC_REGISTER_FD, &mut request)?;
    Ok(file)
}

fn create_device(driver: &Driver, card: u32) -> Result<u32> {
    let mut id = CardId {
        id: card,
        ..CardId::zeroed()
    };
    driver.control(driver.client, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &mut id)?;
    let mut request = NewDevice {
        device: id.device,
        client_share: driver.client,
        address_space_mode: NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES,
        ..NewDevice::zeroed()
    };
    driver.create(driver.client, NV01_DEVICE_0, &mut request)
}

/// Everything this card can create objects of.
fn classes(driver: &Driver, device: u32) -> Result<Vec<u32>> {
    let mut request = ClassList::zeroed();
    driver.control(device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &mut request)?;
    let mut classes = vec![0u32; request.count as usize];
    request.list = classes.as_mut_ptr() as u64;
    driver.control(device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &mut request)?;
    Ok(classes)
}

fn read_size(driver: &Driver, subdevice: u32) -> Result<Size> {
    let mut facts = [
        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS,
        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC,
        NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC,
        NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM,
    ]
    .map(|index| ComputeFact { index, data: 0 });
    let mut request = ComputeInfo {
        count: facts.len() as u32,
        list: facts.as_mut_ptr() as u64,
        ..ComputeInfo::zeroed()
    };
    driver.control(subdevice, NV2080_CTRL_CMD_GR_GET_INFO, &mut request)?;
    let [clusters, pairs, processors, groups] = facts.map(|fact| fact.data);
    ensure!(
        [clusters, pairs, processors, groups]
            .iter()
            .all(|n| (1..=1024).contains(n)),
        "the card describes its size as {facts:?}",
        facts = facts.map(|fact| fact.data)
    );
    Ok(Size {
        processor_pairs: clusters * pairs,
        processors_per_pair: processors,
        groups_per_processor: groups,
    })
}
