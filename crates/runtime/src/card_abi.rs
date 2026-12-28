//! What the card itself expects: the commands in its queue, and the description
//! of a launch.
//!
//! A command sets one of the card's many settings, called methods. Setting some
//! of them also makes something happen. A method belongs to a part of the card,
//! which NVIDIA calls a class: `NVC56F` is the part that reads the queue, and
//! `NVC9C0` the part that runs kernels. Queue-reading methods work everywhere;
//! for the others, a "subchannel" number picks the part.

use crate::bits::{Field, fields, numbers};

numbers! { NUMBERS:
    /// Connects a class to a subchannel.
    NVC9C0_SET_OBJECT = 0x0000;
    /// "Window" addresses do not lead to normal memory. A block's shared memory
    /// and a thread's own memory appear there, in two windows.
    NVC9C0_SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x02a0;
    NVC9C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x07b0;
    /// Where threads can keep what does not fit in registers.
    NVC9C0_SET_SHADER_LOCAL_MEMORY_A = 0x0790;
    /// How much of that each pair of processors gets.
    NVC9C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A = 0x02e4;
    /// Launch: first the address of the description, divided by 256, ...
    NVC9C0_SEND_PCAS_A = 0x02b4;
    /// ... then what to do with it.
    NVC9C0_SEND_SIGNALING_PCAS2_B = 0x02c0;
    NVC9C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE = 9;

    /// Writes a number to memory, or waits for one. Takes five words: the
    /// address, the number, and what to do.
    NVC56F_SEM_ADDR_LO = 0x005c;
    NVC56F_SEM_EXECUTE_OPERATION_RELEASE = 1;
    NVC56F_SEM_EXECUTE_RELEASE_WFI_EN = 1;
    NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT = 1;

    /// The words after this one go to consecutive methods.
    NVC56F_DMA_INCR_OPCODE_VALUE = 1;
    NVC56F_GP_ENTRY1_LEVEL_SUBROUTINE = 1;
}

fields! { FIELDS:
    NVC56F_SEM_EXECUTE_OPERATION = 2:0;
    /// "WFI" is "wait for idle": first let everything before this finish.
    NVC56F_SEM_EXECUTE_RELEASE_WFI = 20:20;
    NVC56F_SEM_EXECUTE_PAYLOAD_SIZE = 24:24;

    // The word in front of a command. Methods are counted in words, not bytes.
    NVC56F_DMA_INCR_ADDRESS = 11:0;
    NVC56F_DMA_INCR_SUBCHANNEL = 15:13;
    NVC56F_DMA_INCR_COUNT = 28:16;
    NVC56F_DMA_INCR_OPCODE = 31:29;

    // The upper word of an entry in the queue. The lower word is the lower half
    // of the address of the commands.
    NVC56F_GP_ENTRY1_GET_HI = 7:0;
    NVC56F_GP_ENTRY1_LEVEL = 9:9;
    /// The number of command words.
    NVC56F_GP_ENTRY1_LENGTH = 30:10;
}

/// The subchannel that kernels are launched on. Programs usually pick 1.
pub const COMPUTE: u32 = 1;

/// One command: sets `method`, and the ones after it, to these values.
pub fn command(subchannel: u32, method: u32, values: &[u32]) -> Vec<u32> {
    let first = NVC56F_DMA_INCR_OPCODE.of(NVC56F_DMA_INCR_OPCODE_VALUE)
        | NVC56F_DMA_INCR_COUNT.of(values.len() as u32)
        | NVC56F_DMA_INCR_SUBCHANNEL.of(subchannel)
        | NVC56F_DMA_INCR_ADDRESS.of(method / 4);
    [&[first], values].concat()
}

/// The upper and the lower half of an address, the order most methods want.
pub fn halves(value: u64) -> [u32; 2] {
    [(value >> 32) as u32, value as u32]
}

/// The description of a launch: how many threads, which code, how many
/// registers. NVIDIA calls it a QMD, "queue meta data".
#[repr(C, align(256))]
#[derive(Clone, Debug)]
pub struct LaunchDescription(pub [u32; 64]);

impl LaunchDescription {
    pub const BYTES: usize = 256;

    pub fn empty() -> Self {
        Self([0; 64])
    }

    pub fn set(&mut self, field: Field, value: u64) {
        assert!(field.fits(value), "{value:#x} does not fit in {field:?}");
        for bit in field.low..=field.high {
            let one = value >> (bit - field.low) & 1 == 1;
            let (word, place) = (bit as usize / 32, bit % 32);
            if one {
                self.0[word] |= 1 << place;
            } else {
                self.0[word] &= !(1 << place);
            }
        }
    }

    /// Stores an address in two fields, for its lower and its upper part.
    pub fn set_address(&mut self, lower: Field, upper: Field, address: u64) {
        self.set(lower, address & 0xffff_ffff);
        self.set(upper, address >> 32);
    }
}

/// The parts of a launch description. NVIDIA's names for them start with
/// `NVC9C0_QMDV03_00_`.
#[allow(missing_docs)]
pub mod qmd {
    use crate::bits::{Field, fields};

    fields! { FIELDS:
        /// The version of this layout: 3.0.
        QMD_VERSION = 579:576;
        QMD_MAJOR_VERSION = 583:580;
        QMD_GROUP_ID = 133:128;

        // How many blocks of threads, in three dimensions.
        CTA_RASTER_WIDTH = 415:384;
        CTA_RASTER_HEIGHT = 431:416;
        CTA_RASTER_DEPTH = 463:448;
        // How many threads in a block, in three dimensions.
        CTA_THREAD_DIMENSION0 = 607:592;
        CTA_THREAD_DIMENSION1 = 623:608;
        CTA_THREAD_DIMENSION2 = 639:624;

        // The code.
        PROGRAM_ADDRESS_LOWER = 1567:1536;
        PROGRAM_ADDRESS_UPPER = 1584:1568;
        SASS_VERSION = 1663:1656;
        /// How many registers each thread uses.
        REGISTER_COUNT_V = 656:648;
        BARRIER_COUNT = 767:763;
        /// The code to fetch ahead of time, in pieces of 256 bytes.
        PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED = 287:256;
        PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED = 1640:1632;
        PROGRAM_PREFETCH_SIZE = 1649:1641;

        // Memory for a block, and for a thread, besides normal memory.
        SHARED_MEMORY_SIZE = 561:544;
        MIN_SM_CONFIG_SHARED_MEM_SIZE = 567:562;
        MAX_SM_CONFIG_SHARED_MEM_SIZE = 574:569;
        TARGET_SM_CONFIG_SHARED_MEM_SIZE = 662:657;
        SHADER_LOCAL_MEMORY_HIGH_SIZE = 1623:1600;

        // What to forget before starting, so that threads do not see old values.
        SM_GLOBAL_CACHING_ENABLE = 134:134;
        INVALIDATE_TEXTURE_HEADER_CACHE = 186:186;
        INVALIDATE_TEXTURE_SAMPLER_CACHE = 187:187;
        INVALIDATE_TEXTURE_DATA_CACHE = 188:188;
        INVALIDATE_SHADER_DATA_CACHE = 189:189;

        /// What to do at the end, so that others see the new values.
        CWD_MEMBAR_TYPE = 369:368;
        API_VISIBLE_CALL_LIMIT = 378:378;
        SAMPLER_INDEX = 382:382;
    }

    /// The value for [`CWD_MEMBAR_TYPE`] that makes results visible to
    /// everybody, including the CPU.
    pub const CWD_MEMBAR_TYPE_L1_SYSMEMBAR: u64 = 1;

    // A kernel can read up to eight tables of constants. We use number 0, which
    // holds the kernel's arguments. NVIDIA's names for these fields end in (0).
    pub const CONSTANT_BUFFER_VALID: Field = Field {
        high: 640,
        low: 640,
    };
    pub const CONSTANT_BUFFER_ADDR_LOWER: Field = Field {
        high: 1055,
        low: 1024,
    };
    pub const CONSTANT_BUFFER_ADDR_UPPER: Field = Field {
        high: 1072,
        low: 1056,
    };
    pub const CONSTANT_BUFFER_INVALIDATE: Field = Field {
        high: 1074,
        low: 1074,
    };
    /// In pieces of 16 bytes.
    pub const CONSTANT_BUFFER_SIZE_SHIFTED4: Field = Field {
        high: 1087,
        low: 1075,
    };
    pub const FIELDS_OF_TABLE_0: &[(&str, Field)] = &[
        ("CONSTANT_BUFFER_VALID(0)", CONSTANT_BUFFER_VALID),
        ("CONSTANT_BUFFER_ADDR_LOWER(0)", CONSTANT_BUFFER_ADDR_LOWER),
        ("CONSTANT_BUFFER_ADDR_UPPER(0)", CONSTANT_BUFFER_ADDR_UPPER),
        ("CONSTANT_BUFFER_INVALIDATE(0)", CONSTANT_BUFFER_INVALIDATE),
        (
            "CONSTANT_BUFFER_SIZE_SHIFTED4(0)",
            CONSTANT_BUFFER_SIZE_SHIFTED4,
        ),
    ];
}
