//! Finds out why a kernel crashed.
//!
//! When a kernel does something forbidden, the card stops the whole queue. The
//! only sign is that no more numbers arrive. The driver knows more: which
//! address was bad, or which processor hit an error.

use crate::card::Card;
use crate::driver_abi::*;
use crate::queue::Queue;

pub struct Debugger {
    /// The driver may refuse to give us one. Then reports are less detailed.
    handle: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cause {
    /// A thread used an address where there is nothing.
    Address { address: u64, writing: bool },
    /// A processor stopped at an instruction.
    Instruction {
        processor: usize,
        address: u64,
        code: u32,
        global: u32,
    },
}

impl Debugger {
    pub fn open(card: &Card, queue: &Queue) -> Self {
        let mut request = NewDebugger {
            obsolete: 0,
            client: card.driver.client,
            compute: queue.compute,
        };
        let handle = card
            .driver
            .create(card.device, GT200_DEBUGGER, &mut request)
            .ok();
        Self { handle }
    }

    /// Everything the driver knows about a crash. Empty if there was none.
    pub fn causes(&self, card: &Card, queue: &Queue) -> Vec<Cause> {
        const WRITE: u32 = 1;
        let Some(debugger) = self.handle else {
            return Vec::new();
        };
        let mut errors = Box::new(ProcessorErrors {
            queue: queue.handle,
            count: 100,
            ..ProcessorErrors::zeroed()
        });
        let command = NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES;
        if card
            .driver
            .control(debugger, command, &mut *errors)
            .is_err()
        {
            return Vec::new();
        }

        if errors.bad_address_valid != 0 {
            let mut bad = BadAddresses::zeroed();
            let command = NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO;
            if card.driver.control(debugger, command, &mut bad).is_ok() && bad.count > 0 {
                let list = bad.list.iter().take(bad.count as usize);
                return list
                    .map(|bad| Cause::Address {
                        address: bad.address,
                        writing: bad.access == WRITE,
                    })
                    .collect();
            }
        }
        let errors = errors.errors.iter().enumerate();
        errors
            .filter(|(_, error)| error.global != 0 || error.warp != 0)
            .map(|(processor, error)| Cause::Instruction {
                processor,
                address: error.warp_pc,
                code: error.warp,
                global: error.global,
            })
            .collect()
    }
}
