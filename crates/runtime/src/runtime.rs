//! Loads kernels, launches them, and waits for them.

use std::collections::VecDeque;
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};

use crate::card::{Card, Memory};
use crate::card_abi::*;
use crate::crash::{Cause, Debugger};
use crate::cubin::{self, KernelCode};
use crate::queue::*;

/// A kernel in the card's reach, ready to launch.
#[derive(Clone, Debug)]
pub struct Kernel {
    name: Rc<str>,
    address: u64,
    code_bytes: usize,
    registers: u32,
    arguments_offset: usize,
    arguments_bytes: usize,
}

impl Kernel {
    pub fn name(&self) -> &str {
        &self.name
    }
}

pub struct Runtime {
    card: Card,
    queue: Queue,
    debugger: Debugger,
    /// The kernels that were launched and may not be finished, oldest first,
    /// with their numbers in the queue.
    running: VecDeque<(u64, Kernel)>,
    /// The memory that is in use now, to explain bad addresses: where it starts,
    /// and its size.
    in_use: Vec<(u64, usize)>,
    /// After a crash, the queue does not work any more.
    crashed: bool,
}

/// Machine code starts at a multiple of this many bytes. The card wants 128 for
/// the code itself, and fetches it in pieces of 256.
const CODE_ALIGNMENT: usize = 256;
/// The card reads a bit past the end of the code. There must be something there.
const CODE_PADDING: usize = 4096;

impl Runtime {
    /// Opens the card and its queue. `report` hears about every step before it
    /// happens.
    pub fn open(report: &mut dyn FnMut(&str)) -> Result<Self> {
        let mut card = Card::open(report)?;
        let queue = Queue::open(&mut card, report)?;
        let debugger = Debugger::open(&card, &queue);
        let mut runtime = Self {
            card,
            queue,
            debugger,
            running: VecDeque::new(),
            in_use: Vec::new(),
            crashed: false,
        };
        runtime.finish()?;
        report("the queue works");
        Ok(runtime)
    }

    pub fn card_name(&self) -> &str {
        &self.card.name
    }

    /// Sets aside memory on the card, which the CPU cannot see.
    pub fn allocate(&mut self, bytes: usize) -> Result<Memory> {
        let memory = self.card.allocate(bytes)?;
        self.in_use.push((memory.address, memory.bytes));
        Ok(memory)
    }

    /// Sets aside some of the computer's memory that both can see.
    pub fn allocate_shared(&mut self, bytes: usize) -> Result<Memory> {
        let memory = self.card.allocate_shared(bytes)?;
        self.in_use.push((memory.address, memory.bytes));
        Ok(memory)
    }

    /// Gives memory back, once all launched kernels are done.
    pub fn free(&mut self, memory: Memory) -> Result<()> {
        self.finish()?;
        self.in_use
            .retain(|(address, _)| *address != memory.address);
        self.card.free(memory)
    }

    /// Puts all kernels of a cubin where the card can find them. They work for
    /// as long as the memory is not freed.
    pub fn load(&mut self, cubin: &[u8]) -> Result<(Vec<Kernel>, Memory)> {
        let codes = cubin::parse(cubin)?;
        let room = |code: &KernelCode| code.code.len().next_multiple_of(CODE_ALIGNMENT);
        let bytes: usize = codes.iter().map(room).sum();
        let memory = self.allocate_shared(bytes + CODE_PADDING)?;
        let mut offset = 0;
        let mut kernels = Vec::new();
        for code in codes {
            ensure!(
                code.arguments_offset + code.arguments_bytes <= CONSTANTS_BYTES,
                "{} has too many arguments",
                code.name
            );
            // SAFETY: the memory is new and large enough for all kernels.
            unsafe {
                let to = memory.pointer().add(offset);
                std::ptr::copy_nonoverlapping(code.code.as_ptr(), to, code.code.len());
            }
            let address = memory.address + offset as u64;
            offset += room(&code);
            kernels.push(Kernel {
                name: code.name.into(),
                address,
                code_bytes: code.code.len(),
                registers: code.registers,
                arguments_offset: code.arguments_offset,
                arguments_bytes: code.arguments_bytes,
            });
        }
        Ok((kernels, memory))
    }

    /// Starts `blocks` blocks of `block_threads` threads. They see the results
    /// of all earlier launches, but may still be running when this returns.
    pub fn launch(
        &mut self,
        kernel: &Kernel,
        arguments: &[u8],
        blocks: u32,
        block_threads: u32,
    ) -> Result<()> {
        ensure!(
            arguments.len() == kernel.arguments_bytes,
            "{} takes {} bytes of arguments, not {}",
            kernel.name,
            kernel.arguments_bytes,
            arguments.len()
        );
        ensure!(
            blocks > 0 && (1..=1024).contains(&block_threads),
            "impossible number of threads"
        );
        self.wait_for(self.queue.in_the_way())?;

        let slot = self.queue.next_slot();
        slot.write_constants(&constants(kernel, arguments, blocks, block_threads));
        let description = describe(kernel, slot.constants_address(), blocks, block_threads);
        let description = slot.write_description(&description);

        let launch = [
            command(COMPUTE, NVC9C0_SEND_PCAS_A, &[(description >> 8) as u32]),
            command(
                COMPUTE,
                NVC9C0_SEND_SIGNALING_PCAS2_B,
                &[NVC9C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE],
            ),
        ];
        self.queue.submit(&launch.concat());
        self.running
            .push_back((self.queue.submitted(), kernel.clone()));
        Ok(())
    }

    /// Waits until everything that was launched is done.
    pub fn finish(&mut self) -> Result<()> {
        self.wait_for(self.queue.submitted())
    }

    /// Waits until the card has finished entry number `number`.
    fn wait_for(&mut self, number: u64) -> Result<()> {
        /// If nothing finishes for this long, ask the driver about a crash.
        const SUSPICIOUS: Duration = Duration::from_millis(200);
        /// If nothing finishes for this long, give up.
        const HOPELESS: Duration = Duration::from_secs(20);

        ensure!(
            !self.crashed,
            "the card's queue stopped after an earlier crash"
        );
        let mut finished = self.queue.finished();
        let mut last_progress = Instant::now();
        let mut next_question = SUSPICIOUS;
        while finished < number {
            let waited = last_progress.elapsed();
            if waited > next_question {
                next_question = waited + SUSPICIOUS;
                let causes = self.debugger.causes(&self.card, &self.queue);
                // It may have finished while we were asking.
                if !causes.is_empty() && self.queue.finished() < number {
                    self.crashed = true;
                    bail!("{}", self.explain(&causes));
                }
            }
            if waited > HOPELESS {
                self.crashed = true;
                bail!("{}", self.explain(&[]));
            }
            // Most kernels take microseconds, so do not go to sleep at first.
            if waited < Duration::from_millis(1) {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            let now = self.queue.finished();
            if now != finished {
                (finished, last_progress, next_question) = (now, Instant::now(), SUSPICIOUS);
            }
        }
        while self
            .running
            .front()
            .is_some_and(|(number, _)| *number <= finished)
        {
            self.running.pop_front();
        }
        Ok(())
    }

    /// The crash report.
    fn explain(&self, causes: &[Cause]) -> String {
        let finished = self.queue.finished();
        let mut waiting = self.running.iter().filter(|(number, _)| *number > finished);
        // The card runs one entry at a time, so it must be the first of them.
        let culprit = waiting.next().map(|(_, kernel)| kernel);
        let mut text = match culprit {
            Some(kernel) if causes.is_empty() => format!("{} never finished", kernel.name),
            Some(kernel) => format!("{} crashed", kernel.name),
            None => "the card does not react to its queue".to_owned(),
        };
        for cause in causes {
            text.push_str("\n  ");
            text.push_str(&match cause {
                Cause::Address { address, writing } => {
                    let action = if *writing { "wrote to" } else { "read from" };
                    format!(
                        "it {action} address {address:#x}, {}",
                        self.locate(*address)
                    )
                }
                Cause::Instruction {
                    processor,
                    address,
                    code,
                    global,
                } => {
                    let place = culprit
                        .and_then(|kernel| address.checked_sub(kernel.address))
                        .map_or(format!("address {address:#x}"), |offset| {
                            format!("byte {offset:#x} of its machine code")
                        });
                    format!(
                        "processor {processor} stopped at {place}, with error {code:#x} \
                         ({global:#x})"
                    )
                }
            });
        }
        text.push_str("\n  `sudo dmesg` may say more; look for lines with \"Xid\"");
        text
    }

    /// Says where an address is, compared to the memory in use.
    fn locate(&self, address: u64) -> String {
        let before = self.in_use.iter().filter(|(start, _)| *start <= address);
        match before.max_by_key(|(start, _)| start) {
            Some((start, bytes)) => {
                let offset = address - start;
                match offset.checked_sub(*bytes as u64) {
                    None => format!("byte {offset} of the {bytes} at {start:#x}"),
                    Some(past) => {
                        format!("which is {past} bytes past the end of the {bytes} at {start:#x}")
                    }
                }
            }
            None => "which is before all memory in use".to_owned(),
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Closing the driver's files frees everything. Do not pull memory from
        // under a running kernel, though.
        if !self.crashed {
            let _ = self.finish();
        }
    }
}

/// The table of constants for one launch. The start of it is for the kernel's
/// questions about itself, such as how many threads there are. NVIDIA does not
/// document that part; Sounio measured what CUDA writes there.
fn constants(kernel: &Kernel, arguments: &[u8], blocks: u32, block_threads: u32) -> Vec<u8> {
    let mut words = vec![block_threads, 1, 1, blocks, 1, 1];
    for address in [SHARED_WINDOW, LOCAL_WINDOW, 0xff_fdc0] {
        // Unlike in commands, the lower half comes first.
        let [high, low] = halves(address);
        words.extend([low, high]);
    }
    let mut table: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    assert!(table.len() <= kernel.arguments_offset);
    table.resize(kernel.arguments_offset, 0);
    table.extend(arguments);
    table
}

fn describe(
    kernel: &Kernel,
    constants_address: u64,
    blocks: u32,
    block_threads: u32,
) -> LaunchDescription {
    use qmd::*;
    let mut launch = LaunchDescription::empty();
    launch.set(QMD_MAJOR_VERSION, 3);
    launch.set(QMD_VERSION, 0);
    launch.set(QMD_GROUP_ID, 0x3f);

    launch.set(CTA_RASTER_WIDTH, blocks.into());
    launch.set(CTA_RASTER_HEIGHT, 1);
    launch.set(CTA_RASTER_DEPTH, 1);
    launch.set(CTA_THREAD_DIMENSION0, block_threads.into());
    launch.set(CTA_THREAD_DIMENSION1, 1);
    launch.set(CTA_THREAD_DIMENSION2, 1);

    launch.set_address(PROGRAM_ADDRESS_LOWER, PROGRAM_ADDRESS_UPPER, kernel.address);
    // 8.9 is the version of the 4070's machine code, as in "sm_89".
    launch.set(SASS_VERSION, 0x89);
    launch.set(REGISTER_COUNT_V, kernel.registers.into());
    launch.set(BARRIER_COUNT, 1);
    launch.set_address(
        PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED,
        PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED,
        kernel.address >> 8,
    );
    let pieces = kernel.code_bytes as u64 >> 8;
    launch.set(PROGRAM_PREFETCH_SIZE, pieces.min(0x1ff));

    launch.set(CONSTANT_BUFFER_VALID, 1);
    launch.set(CONSTANT_BUFFER_INVALIDATE, 1);
    launch.set_address(
        CONSTANT_BUFFER_ADDR_LOWER,
        CONSTANT_BUFFER_ADDR_UPPER,
        constants_address,
    );
    launch.set(CONSTANT_BUFFER_SIZE_SHIFTED4, CONSTANTS_BYTES as u64 / 16);

    // Our kernels use no shared memory. This is the smallest amount, 1 KB, from
    // processors that set 32 KB aside, in steps of 4 KB plus 1.
    launch.set(SHARED_MEMORY_SIZE, 0x400);
    launch.set(MIN_SM_CONFIG_SHARED_MEM_SIZE, 32 / 4 + 1);
    launch.set(TARGET_SM_CONFIG_SHARED_MEM_SIZE, 32 / 4 + 1);
    launch.set(MAX_SM_CONFIG_SHARED_MEM_SIZE, 100 / 4 + 1);
    launch.set(SHADER_LOCAL_MEMORY_HIGH_SIZE, LOCAL_BYTES);

    launch.set(SM_GLOBAL_CACHING_ENABLE, 1);
    launch.set(INVALIDATE_TEXTURE_HEADER_CACHE, 1);
    launch.set(INVALIDATE_TEXTURE_SAMPLER_CACHE, 1);
    launch.set(INVALIDATE_TEXTURE_DATA_CACHE, 1);
    launch.set(INVALIDATE_SHADER_DATA_CACHE, 1);
    launch.set(CWD_MEMBAR_TYPE, CWD_MEMBAR_TYPE_L1_SYSMEMBAR);
    launch.set(API_VISIBLE_CALL_LIMIT, 1);
    launch.set(SAMPLER_INDEX, 1);
    launch
}
