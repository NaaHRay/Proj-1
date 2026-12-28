//! What NVIDIA's kernel driver expects: its request numbers and structs.
//!
//! There are two drivers behind three device files. `/dev/nvidiactl` and
//! `/dev/nvidia0` belong to the resource manager ("RM"), which owns the card.
//! `/dev/nvidia-uvm` belongs to the memory driver ("UVM"), which decides what
//! the card finds at which address.
//!
//! RM works with objects. Everything is an object: this program's connection,
//! the card, a piece of memory, a queue. You create one by naming its class and
//! its parent, and get back a number, its handle.
//!
//! Some structs gained fields over the years. `ADDED` says how many the user's
//! version has; see [`crate::driver::Version`].

use crate::bits::{fields, numbers};

numbers! { NUMBERS:
    // Requests to RM.
    NV_ESC_RM_ALLOC_MEMORY = 0x27;
    NV_ESC_RM_FREE = 0x29;
    NV_ESC_RM_CONTROL = 0x2a;
    NV_ESC_RM_ALLOC = 0x2b;
    NV_ESC_RM_MAP_MEMORY = 0x4e;
    NV_ESC_RM_MAP_MEMORY_DMA = 0x57;
    NV_ESC_CARD_INFO = 200;
    NV_ESC_REGISTER_FD = 201;

    // Requests to UVM.
    UVM_INITIALIZE = 0x3000_0001;
    UVM_REGISTER_GPU_VASPACE = 25;
    UVM_REGISTER_CHANNEL = 27;
    UVM_MAP_EXTERNAL_ALLOCATION = 33;
    UVM_FREE = 34;
    UVM_REGISTER_GPU = 37;
    UVM_CREATE_EXTERNAL_RANGE = 73;
    UVM_MM_INITIALIZE = 75;

    // Classes of RM objects. NVIDIA names a class after the first generation of
    // cards that had it, so a new card also uses classes with old names.
    /// This program's connection to RM. All other objects are below it.
    NV01_ROOT_CLIENT = 0x41;
    NV01_DEVICE_0 = 0x80;
    NV20_SUBDEVICE_0 = 0x2080;
    /// Memory on the card.
    NV01_MEMORY_LOCAL_USER = 0x40;
    /// The computer's own memory, chosen by RM.
    NV01_MEMORY_SYSTEM = 0x3e;
    /// The computer's own memory, chosen by us.
    NV01_MEMORY_SYSTEM_OS_DESCRIPTOR = 0x71;
    NV01_MEMORY_VIRTUAL = 0x70;
    /// A set of addresses, and what the card finds there.
    FERMI_VASPACE_A = 0x90f1;
    KEPLER_CHANNEL_GROUP_A = 0xa06c;
    FERMI_CONTEXT_SHARE_A = 0x9067;
    /// A queue. NVIDIA calls it a channel.
    AMPERE_CHANNEL_GPFIFO_A = 0xc56f;
    /// The page of memory with the doorbell.
    TURING_USERMODE_A = 0xc461;
    /// The part of the card that runs kernels, on cards of the 4070's
    /// generation. NVIDIA calls that generation Ada.
    ADA_COMPUTE_A = 0xc9c0;
    /// Tells why a kernel crashed.
    GT200_DEBUGGER = 0x83de;

    // Commands for RM objects.
    NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 = 0x205;
    NV0080_CTRL_CMD_GPU_GET_CLASSLIST = 0x80_0201;
    NV2080_CTRL_CMD_GPU_GET_GID_INFO = 0x2080_014a;
    NV2080_CTRL_CMD_GR_GET_INFO = 0x2080_1201;
    NVA06C_CTRL_CMD_GPFIFO_SCHEDULE = 0xa06c_0101;
    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 0xc36f_0108;
    NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES = 0x83de_030c;
    NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO = 0x83de_0328;

    // Values for the fields of the structs below.
    NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM = 0x0d;
    NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS = 0x14;
    NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC = 0x17;
    NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC = 0x20;
    NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY = 2;
    NV2080_ENGINE_TYPE_GRAPHICS = 1;
    NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES = 0;
    NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED = 0x08;
    NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING = 0x40;
    NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC = 1;
    #[allow(non_upper_case_globals)]
    UvmGpuMappingTypeReadWriteAtomic = 1;

    NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS = 1;
    NVOS02_FLAGS_COHERENCY_CACHED = 1;
    NVOS02_FLAGS_MAPPING_NO_MAP = 1;

    NVOS32_TYPE_IMAGE = 0;
    NVOS32_TYPE_NOTIFIER = 13;
    NVOS32_ATTR_PAGE_SIZE_DEFAULT = 0;
    NVOS32_ATTR_PAGE_SIZE_HUGE = 3;
    NVOS32_ATTR_LOCATION_VIDMEM = 0;
    NVOS32_ATTR_LOCATION_PCI = 1;
    NVOS32_ATTR_PHYSICALITY_CONTIGUOUS = 2;
    NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS = 3;
    NVOS32_ATTR2_ZBC_PREFER_NO_ZBC = 1;
    NVOS32_ATTR2_GPU_CACHEABLE_YES = 1;
    NVOS32_ATTR2_GPU_CACHEABLE_NO = 2;
    NVOS32_ATTR2_PAGE_SIZE_HUGE_DEFAULT = 0;
    NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB = 1;
    NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT = 0x1;
    NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE = 0x100;
    NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED = 0x4000;
    NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED = 0x8000;
    NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM = 0x1_0000;

    NVOS46_FLAGS_CACHE_SNOOP_ENABLE = 1;
    NVOS46_FLAGS_PAGE_SIZE_4KB = 1;
    NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE = 1;

    /// Where in the doorbell's page the doorbell is.
    NVC361_NOTIFY_CHANNEL_PENDING = 0x90;
}

fields! { FIELDS:
    NVOS02_FLAGS_PHYSICALITY = 7:4;
    NVOS02_FLAGS_COHERENCY = 15:12;
    NVOS02_FLAGS_MAPPING = 31:30;
    NVOS32_ATTR_PAGE_SIZE = 24:23;
    NVOS32_ATTR_LOCATION = 26:25;
    NVOS32_ATTR_PHYSICALITY = 28:27;
    NVOS32_ATTR2_ZBC = 1:0;
    NVOS32_ATTR2_GPU_CACHEABLE = 3:2;
    NVOS32_ATTR2_PAGE_SIZE_HUGE = 21:20;
    NVOS46_FLAGS_CACHE_SNOOP = 4:4;
    NVOS46_FLAGS_PAGE_SIZE = 11:8;
    NVOS46_FLAGS_DMA_OFFSET_FIXED = 15:15;
}

numbers! { ERRORS:
    NV_ERR_GPU_IS_LOST = 0x0f;
    NV_ERR_INSUFFICIENT_PERMISSIONS = 0x1b;
    NV_ERR_INSUFFICIENT_RESOURCES = 0x1a;
    NV_ERR_INVALID_ADDRESS = 0x1e;
    NV_ERR_INVALID_ARGUMENT = 0x1f;
    NV_ERR_INVALID_CLASS = 0x22;
    NV_ERR_INVALID_CLIENT = 0x23;
    NV_ERR_INVALID_FLAGS = 0x29;
    NV_ERR_INVALID_LIMIT = 0x2e;
    NV_ERR_INVALID_OBJECT_HANDLE = 0x33;
    NV_ERR_INVALID_PARAM_STRUCT = 0x3a;
    NV_ERR_INVALID_STATE = 0x40;
    NV_ERR_NO_MEMORY = 0x51;
    NV_ERR_NOT_SUPPORTED = 0x56;
    NV_ERR_OPERATING_SYSTEM = 0x59;
    NV_ERR_STATE_IN_USE = 0x63;
    NV_ERR_TIMEOUT = 0x65;
    NV_ERR_GENERIC = 0xffff;
}

/// A struct that can be sent to the driver.
///
/// # Safety
/// It must be `repr(C)`, and all zeros must be a valid value for it.
pub unsafe trait Parameters: Sized {
    /// The struct with every field 0. That means "nothing special" everywhere
    /// in NVIDIA's driver, so callers only fill in what they need.
    fn zeroed() -> Self {
        // SAFETY: the trait promises that this is a valid value.
        unsafe { std::mem::zeroed() }
    }
}

macro_rules! parameters {
    ($($(#[$doc:meta])* struct $name:ident $(<const $added:ident>)? {
        $($(#[$field_doc:meta])* $field:ident: $ty:ty,)*
    })*) => {$(
        $(#[$doc])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub struct $name $(<const $added: usize>)? {
            $($(#[$field_doc])* pub $field: $ty,)*
        }
        // SAFETY: it is `repr(C)` and holds only numbers.
        unsafe impl $(<const $added: usize>)? Parameters for $name $(<$added>)? {}
    )*};
}

/// Identifies one card among all cards ever made.
pub type Uuid = [u8; 16];

parameters! {
    // Requests to RM. NVIDIA numbers most of these structs.

    /// Creates an object. NVOS21_PARAMETERS
    struct Create {
        client: u32,
        parent: u32,
        /// 0 asks RM to choose a handle, and to write it here.
        object: u32,
        class: u32,
        /// The address of a struct that depends on the class, or 0.
        parameters: u64,
        parameters_size: u32,
        status: u32,
    }
    /// Removes an object and everything below it. NVOS00_PARAMETERS
    struct Free {
        client: u32,
        parent: u32,
        object: u32,
        status: u32,
    }
    /// Sends a command to an object. NVOS54_PARAMETERS
    struct Control {
        client: u32,
        object: u32,
        command: u32,
        flags: u32,
        /// The address of a struct that depends on the command.
        parameters: u64,
        parameters_size: u32,
        status: u32,
    }
    /// Lets the card use memory this program already has.
    /// nv_ioctl_nvos02_parameters_with_fd
    struct ShareMemory {
        client: u32,
        parent: u32,
        object: u32,
        class: u32,
        flags: u32,
        address: u64,
        /// The size minus 1.
        limit: u64,
        status: u32,
        padding: u32,
        file: i32,
    }
    /// Lets this program see an object's memory, by calling `mmap` on `file`
    /// afterwards. nv_ioctl_nvos33_parameters_with_fd
    struct MapForCpu {
        client: u32,
        device: u32,
        memory: u32,
        offset: u64,
        length: u64,
        address: u64,
        status: u32,
        flags: u32,
        file: i32,
    }
    /// Gives memory an address in RM's own list. NVOS46_PARAMETERS
    struct MapForCard<const ADDED> {
        client: u32,
        device: u32,
        addresses: u32,
        memory: u32,
        offset: u64,
        length: u64,
        flags: u32,
        /// Two more kinds of flags.
        added: [u32; ADDED],
        address: u64,
        status: u32,
    }
    /// One card in the computer. nv_ioctl_card_info_t
    struct CardInfo {
        valid: u8,
        domain: u32,
        bus: u8,
        slot: u8,
        function: u8,
        vendor: u16,
        device: u16,
        id: u32,
        interrupt_line: u16,
        registers_address: u64,
        registers_size: u64,
        memory_address: u64,
        memory_size: u64,
        /// The 0 of /dev/nvidia0.
        minor: u32,
        name: [u8; 10],
    }
    /// Ties an open /dev/nvidia0 to this program's connection.
    /// nv_ioctl_register_fd_t
    struct RegisterFile {
        control: i32,
    }

    // What goes with creating an object of each class.

    /// NV0080_ALLOC_PARAMETERS
    struct NewDevice {
        device: u32,
        client_share: u32,
        target_client: u32,
        target_device: u32,
        flags: u32,
        address_space_size: u64,
        address_space_start: u64,
        address_space_limit: u64,
        address_space_mode: u32,
    }
    /// NV2080_ALLOC_PARAMETERS
    struct NewSubdevice {
        subdevice: u32,
    }
    /// NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS
    struct NewVirtualMemory {
        offset: u64,
        limit: u64,
        address_space: u32,
    }
    /// NV_MEMORY_ALLOCATION_PARAMS
    struct NewMemory {
        owner: u32,
        kind: u32,
        flags: u32,
        width: u32,
        height: u32,
        pitch: i32,
        attributes: u32,
        attributes2: u32,
        format: u32,
        compression_coverage: u32,
        depth_coverage: u32,
        range_low: u64,
        range_high: u64,
        size: u64,
        alignment: u64,
        offset: u64,
        limit: u64,
        address: u64,
        compression_offset: u32,
        address_space: u32,
        internal_flags: u32,
        tag: u32,
        numa_node: i32,
    }
    /// NV_VASPACE_ALLOCATION_PARAMETERS
    struct NewAddressSpace {
        index: u32,
        flags: u32,
        size: u64,
        internal_start: u64,
        internal_limit: u64,
        big_page_size: u32,
        base: u64,
        /// Older drivers do not have this field, and do not look at it.
        process: u32,
    }
    /// NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS
    struct NewQueueGroup {
        error: u32,
        memory_error: u32,
        address_space: u32,
        engine: u32,
        is_virtual_machine_plugin: u8,
        /// Older drivers do not have these fields, and do not look at them.
        reserved: [u32; 3],
    }
    /// NV_CTXSHARE_ALLOCATION_PARAMETERS
    struct NewContextShare {
        address_space: u32,
        flags: u32,
        id: u32,
        /// Older drivers do not have this field, and do not look at it.
        reserved: u32,
    }
    /// NV_CHANNEL_ALLOC_PARAMS
    struct NewQueue<const ADDED> {
        error: u32,
        buffer: u32,
        /// The address of the ring of entries.
        ring: u64,
        entries: u32,
        flags: u32,
        context_share: u32,
        address_space: u32,
        /// Another way to name the address space.
        added: [u32; ADDED],
        /// Memory for the queue's own bookkeeping, one for each subdevice.
        state_memory: [u32; 8],
        state_offset: [u64; 8],
        engine: u32,
        /// Everything after that is for RM itself.
        reserved: [u32; 59],
    }
    /// NV83DE_ALLOC_PARAMETERS
    struct NewDebugger {
        obsolete: u32,
        client: u32,
        compute: u32,
    }

    // What goes with each command.

    /// NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS
    struct CardId {
        id: u32,
        flags: u32,
        device: u32,
        subdevice: u32,
        sli_status: u32,
        board: u32,
        instance: u32,
        numa_node: i32,
    }
    /// NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS
    struct ClassList {
        count: u32,
        /// Where to write the list, or 0 to only ask for its length.
        list: u64,
    }
    /// NV2080_CTRL_GPU_GET_GID_INFO_PARAMS
    struct CardUuid {
        index: u32,
        flags: u32,
        length: u32,
        data: [u8; 256],
    }
    /// NV2080_CTRL_GR_GET_INFO_PARAMS
    struct ComputeInfo {
        count: u32,
        /// The address of a list of [`ComputeFact`]s.
        list: u64,
        route: [u64; 2],
    }
    /// The question goes in `index`, the answer comes in `data`.
    /// NV2080_CTRL_GR_INFO
    struct ComputeFact {
        index: u32,
        data: u32,
    }
    /// Its three fields are "enable", "skip submit" and "skip enable". Older
    /// drivers have only two. NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS
    struct StartQueue<const ADDED> {
        enable: u8,
        added: [u8; ADDED],
    }
    /// NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS
    struct QueueToken {
        token: u32,
    }
    /// NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS
    struct ProcessorErrors {
        queue: u32,
        count: u32,
        errors: [ProcessorError; 100],
        obsolete: u32,
        bad_address_valid: u8,
        bad_address_info: u32,
        first: u32,
    }
    /// NV83DE_SM_ERROR_STATE_REGISTERS
    struct ProcessorError {
        global: u32,
        warp: u32,
        warp_pc_low: u32,
        global_mask: u32,
        warp_mask: u32,
        info: u32,
        address: u64,
        warp_pc: u64,
        cga: u32,
        cga_mask: u32,
    }
    /// NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS
    struct BadAddresses {
        list: [BadAddress; 4],
        count: u32,
    }
    /// NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_ENTRY
    struct BadAddress {
        address: u64,
        kind: u32,
        access: u32,
    }

    // Requests to UVM.

    /// UVM_INITIALIZE_PARAMS
    struct Initialize {
        flags: u64,
        status: u32,
    }
    /// UVM_MM_INITIALIZE_PARAMS
    struct InitializeMemory {
        file: i32,
        status: u32,
    }
    /// UVM_REGISTER_GPU_PARAMS
    struct RegisterCard {
        card: Uuid,
        numa_enabled: u8,
        numa_node: i32,
        control: i32,
        client: u32,
        partition: u32,
        status: u32,
    }
    /// UVM_REGISTER_GPU_VASPACE_PARAMS
    struct RegisterAddressSpace {
        card: Uuid,
        control: i32,
        client: u32,
        address_space: u32,
        status: u32,
    }
    /// UVM_REGISTER_CHANNEL_PARAMS
    struct RegisterQueue {
        card: Uuid,
        control: i32,
        client: u32,
        queue: u32,
        /// Addresses UVM may use for what the queue needs internally.
        base: u64,
        length: u64,
        status: u32,
    }
    /// Reserves addresses. UVM_CREATE_EXTERNAL_RANGE_PARAMS
    struct ReserveAddresses {
        base: u64,
        length: u64,
        status: u32,
    }
    /// Puts memory at reserved addresses. UVM_MAP_EXTERNAL_ALLOCATION_PARAMS
    struct MapMemory {
        base: u64,
        length: u64,
        offset: u64,
        cards: [MapAttributes; 256],
        cards_count: u64,
        control: i32,
        client: u32,
        memory: u32,
        status: u32,
    }
    /// UvmGpuMappingAttributes
    struct MapAttributes {
        card: Uuid,
        access: u32,
        caching: u32,
        format: u32,
        element_bits: u32,
        compression: u32,
    }
    /// Gives reserved addresses back. UVM_FREE_PARAMS
    struct FreeAddresses<const ADDED> {
        base: u64,
        /// The length, which newer drivers no longer ask for.
        added: [u64; ADDED],
        status: u32,
    }
}

/// Where in a queue's bookkeeping it says how many entries we have written.
/// `GPPut` in the struct `Nvc56fControl`.
pub const RING_PUT: usize = 0x8c;

/// The size of that bookkeeping.
pub const QUEUE_STATE_BYTES: usize = 0x200;
