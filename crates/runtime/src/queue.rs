//! The card's queue, and the doorbell that says there is something in it.
//!
//! The queue is a ring of entries. Each entry points to a list of commands. To
//! submit one, we
//!
//! 1. write the commands somewhere in memory,
//! 2. write their address into the next entry of the ring,
//! 3. write down that the ring now has one more entry, and
//! 4. ring the doorbell.
//!
//! Every entry has a *slot*: a page of memory for its commands, and for what the
//! commands refer to. As the last command of each entry, the card writes the
//! entry's number to memory. So the number found there says how far the card has
//! come, and which slots can be used again.

use std::os::fd::AsRawFd;
use std::sync::atomic::{Ordering, fence};

use anyhow::{Context, Result};

use crate::card::{Card, Memory};
use crate::card_abi::*;
use crate::driver_abi::*;

/// How many entries the ring has. Must be a power of two.
const ENTRIES: u64 = 1024;

const SLOT_BYTES: usize = 4096;
/// A slot starts with the description of a launch.
const DESCRIPTION: usize = 0;
/// Then comes the kernel's table of constants, which includes its arguments.
const CONSTANTS: usize = LaunchDescription::BYTES;
pub const CONSTANTS_BYTES: usize = 2048;
/// Then come the commands.
const COMMANDS: usize = CONSTANTS + CONSTANTS_BYTES;
const COMMANDS_BYTES: usize = SLOT_BYTES - COMMANDS;

/// Where a kernel finds the memory of its block, and of its thread. Nothing else
/// may use these addresses. They are the ones tinygrad and Sounio chose.
pub const SHARED_WINDOW: u64 = 0x7294_0000_0000;
pub const LOCAL_WINDOW: u64 = 0x7293_0000_0000;

/// How much memory each thread gets for what does not fit in registers. Our
/// kernels need none, but the card needs some to start a thread.
pub const LOCAL_BYTES: u64 = 0x240;

pub struct Queue {
    ring: Memory,
    slots: Memory,
    /// Where the card writes the number of the last entry it finished.
    finished: Memory,
    _local: Memory,
    doorbell: *mut u32,
    /// What to write to the doorbell. It says which queue has new work.
    token: u32,
    /// How many entries were submitted so far.
    submitted: u64,

    /// Handles, for the crash report.
    pub handle: u32,
    pub compute: u32,
}

/// The card's memory for one entry of the ring.
#[derive(Clone, Copy)]
pub struct Slot {
    address: u64,
}

impl Slot {
    pub fn constants_address(self) -> u64 {
        self.address + CONSTANTS as u64
    }

    pub fn write_constants(self, constants: &[u8]) {
        assert!(constants.len() <= CONSTANTS_BYTES);
        // SAFETY: there is this much room, and the card is not using it.
        unsafe { copy(constants, self.address + CONSTANTS as u64) }
    }

    /// Stores the description, and gives its address.
    pub fn write_description(self, description: &LaunchDescription) -> u64 {
        // SAFETY: as above. The description is a list of plain numbers.
        unsafe { copy(as_bytes(&description.0), self.address + DESCRIPTION as u64) }
        self.address + DESCRIPTION as u64
    }
}

impl Queue {
    pub fn open(card: &mut Card, report: &mut dyn FnMut(&str)) -> Result<Self> {
        report("creating a queue");
        let state_offset = ENTRIES as usize * size_of::<u64>();
        let ring = card.allocate_for_queue(state_offset + QUEUE_STATE_BYTES)?;
        let slots = card.allocate_shared(ENTRIES as usize * SLOT_BYTES)?;
        let finished = card.allocate_shared(size_of::<u64>())?;

        // The driver wants queues in a group, even if there is only one, ...
        let group = card.driver.create(
            card.device,
            KEPLER_CHANNEL_GROUP_A,
            &mut NewQueueGroup {
                engine: NV2080_ENGINE_TYPE_GRAPHICS,
                ..NewQueueGroup::zeroed()
            },
        )?;
        // ... and this decides which addresses its kernels use.
        let context_share = card.driver.create(
            group,
            FERMI_CONTEXT_SHARE_A,
            &mut NewContextShare {
                address_space: card.address_space,
                flags: NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC,
                ..NewContextShare::zeroed()
            },
        )?;
        let handle = if card.driver.version.major >= 610 {
            create::<1>(card, group, context_share, &ring, state_offset)?
        } else {
            create::<0>(card, group, context_share, &ring, state_offset)?
        };
        let compute = card.driver.create_plain(handle, ADA_COMPUTE_A)?;

        let mut token = QueueToken { token: u32::MAX };
        card.driver.control(
            handle,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut token,
        )?;

        const QUEUE_ADDRESSES: u64 = 64 << 20;
        card.driver.memory_request(
            UVM_REGISTER_CHANNEL,
            &mut RegisterQueue {
                card: card.uuid,
                control: card.driver.manager.as_raw_fd(),
                client: card.driver.client,
                queue: handle,
                base: card.addresses_for_queue(QUEUE_ADDRESSES)?,
                length: QUEUE_ADDRESSES,
                status: 0,
            },
        )?;

        report("starting the queue");
        if card.driver.version.major >= 575 {
            start::<2>(card, group)?;
        } else {
            start::<1>(card, group)?;
        }

        let per_pair = local_bytes_per_pair(card);
        let local = card.allocate(per_pair as usize * card.size.processor_pairs as usize)?;
        let doorbell = card.map_doorbell()?;
        let mut queue = Self {
            ring,
            slots,
            finished,
            _local: local,
            doorbell,
            token: token.token,
            submitted: 0,
            handle,
            compute,
        };

        report("ringing the doorbell for the first time");
        // These settings stay as they are for all launches.
        let [per_pair_high, per_pair_low] = halves(per_pair);
        const ALL_PROCESSORS: u32 = 0xff;
        let set_up = [
            command(COMPUTE, NVC9C0_SET_OBJECT, &[ADA_COMPUTE_A]),
            command(
                COMPUTE,
                NVC9C0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
                &halves(SHARED_WINDOW),
            ),
            command(
                COMPUTE,
                NVC9C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
                &halves(LOCAL_WINDOW),
            ),
            command(
                COMPUTE,
                NVC9C0_SET_SHADER_LOCAL_MEMORY_A,
                &halves(queue._local.address),
            ),
            command(
                COMPUTE,
                NVC9C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
                &[per_pair_high, per_pair_low, ALL_PROCESSORS],
            ),
        ];
        queue.submit(&set_up.concat());
        Ok(queue)
    }

    /// How many entries were submitted so far. Also the last one's number.
    pub fn submitted(&self) -> u64 {
        self.submitted
    }

    /// The number of the last entry the card finished.
    pub fn finished(&self) -> u64 {
        // SAFETY: the memory is ours and is large enough. The card changes it,
        // so it has to be read anew each time.
        let number = unsafe { self.finished.pointer().cast::<u64>().read_volatile() };
        // Read the results only after this number.
        fence(Ordering::Acquire);
        number
    }

    /// The entry that has to finish before there is room for the next one.
    pub fn in_the_way(&self) -> u64 {
        // One entry always stays empty. A full ring would look like an empty one.
        (self.submitted + 1).saturating_sub(ENTRIES - 1)
    }

    /// The slot of the next entry. See [`Queue::in_the_way`].
    pub fn next_slot(&self) -> Slot {
        assert!(
            self.finished() >= self.in_the_way(),
            "the card still uses this slot"
        );
        let index = self.submitted % ENTRIES;
        Slot {
            address: self.slots.address + index * SLOT_BYTES as u64,
        }
    }

    /// Submits the next entry.
    ///
    /// The card runs entries one after the other: before it writes down that one
    /// is finished, it waits for all threads, and only then it goes on.
    pub fn submit(&mut self, commands: &[u32]) {
        let slot = self.next_slot();
        let index = self.submitted % ENTRIES;
        self.submitted += 1;

        let [address_high, address_low] = halves(self.finished.address);
        let [number_high, number_low] = halves(self.submitted);
        let finish = NVC56F_SEM_EXECUTE_OPERATION.of(NVC56F_SEM_EXECUTE_OPERATION_RELEASE)
            | NVC56F_SEM_EXECUTE_RELEASE_WFI.of(NVC56F_SEM_EXECUTE_RELEASE_WFI_EN)
            | NVC56F_SEM_EXECUTE_PAYLOAD_SIZE.of(NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT);
        let write_number = command(
            0,
            NVC56F_SEM_ADDR_LO,
            &[address_low, address_high, number_low, number_high, finish],
        );
        let commands = [commands, &write_number].concat();
        assert!(
            size_of_val(&commands[..]) <= COMMANDS_BYTES,
            "too many commands"
        );

        let address = slot.address + COMMANDS as u64;
        let [address_high, address_low] = halves(address);
        let entry_high = NVC56F_GP_ENTRY1_GET_HI.of(address_high)
            | NVC56F_GP_ENTRY1_LEVEL.of(NVC56F_GP_ENTRY1_LEVEL_SUBROUTINE)
            | NVC56F_GP_ENTRY1_LENGTH.of(commands.len() as u32);
        let entry = u64::from(entry_high) << 32 | u64::from(address_low);
        let put = (self.submitted % ENTRIES) as u32;

        // The card may only see each of these once the ones before it are
        // complete. The fences make sure of that.
        //
        // SAFETY: all addresses are inside memory that belongs to this queue,
        // and the card is not using this slot or this entry.
        unsafe {
            copy(as_bytes(&commands), address);
            fence(Ordering::SeqCst);
            let ring = self.ring.pointer();
            ring.cast::<u64>().add(index as usize).write_volatile(entry);
            fence(Ordering::SeqCst);
            let state = ring.add(ENTRIES as usize * size_of::<u64>());
            state.add(RING_PUT).cast::<u32>().write_volatile(put);
            fence(Ordering::SeqCst);
            self.doorbell.write_volatile(self.token);
        }
    }
}

fn create<const ADDED: usize>(
    card: &Card,
    group: u32,
    context_share: u32,
    ring: &Memory,
    state_offset: usize,
) -> Result<u32> {
    // RM writes down here if the queue breaks. It gets as much as Sounio gives.
    let error = card.allocate_for_driver(1 << 20)?;
    let mut request = NewQueue::<ADDED> {
        error,
        buffer: ring.handle(),
        ring: ring.address,
        entries: ENTRIES as u32,
        context_share,
        ..NewQueue::zeroed()
    };
    request.state_memory[0] = ring.handle();
    request.state_offset[0] = state_offset as u64;
    let queue = card
        .driver
        .create(group, AMPERE_CHANNEL_GPFIFO_A, &mut request);
    queue.context("creating the queue")
}

fn start<const ADDED: usize>(card: &Card, group: u32) -> Result<()> {
    let mut request = StartQueue {
        enable: 1,
        added: [0; ADDED],
    };
    card.driver
        .control(group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &mut request)
}

/// How much memory for threads each pair of processors gets.
fn local_bytes_per_pair(card: &Card) -> u64 {
    const THREADS_PER_GROUP: u64 = 32;
    let group = (LOCAL_BYTES * THREADS_PER_GROUP).next_multiple_of(0x200);
    let groups = card.size.groups_per_processor * card.size.processors_per_pair;
    (group * u64::from(groups)).next_multiple_of(0x8000)
}

fn as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: whole numbers can always be seen as the bytes they consist of.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

/// Copies to memory that the card can see too.
///
/// # Safety
/// There must be enough room at `address`, and nobody may be using it.
unsafe fn copy(from: &[u8], address: u64) {
    // SAFETY: promised by the caller.
    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), address as *mut u8, from.len()) }
}
