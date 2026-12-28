//! Runs machine code on an NVIDIA card without NVIDIA's CUDA library.
//!
//! Normally a program calls CUDA, and CUDA talks to NVIDIA's kernel driver, the
//! part of the driver that lives inside Linux. This crate takes CUDA's place.
//! It works in two stages:
//!
//! 1. **Setting up.** It asks the kernel driver for memory and for a queue. The
//!    driver answers through `ioctl`, the system call for "do something special
//!    with this device file". This is slow, but happens only once.
//! 2. **Launching.** It writes a description of the launch into memory, puts the
//!    address of that into the queue, and "rings the doorbell": it writes a
//!    number to a special address, which tells the card to look at its queue.
//!    The kernel driver is not involved, so this is fast.
//!
//! The files, in reading order:
//!
//! - [`bits`]: numbers that are packed together in one word
//! - [`driver_abi`]: the structs and numbers NVIDIA's kernel driver uses
//! - [`driver`]: sends requests to the kernel driver
//! - [`card`]: opens the card and hands out its memory
//! - [`card_abi`]: the commands the card itself understands
//! - [`queue`]: the queue and the doorbell
//! - [`cubin`]: reads the files that `ptxas` makes
//! - [`crash`]: finds out why a kernel crashed
//! - [`runtime`]: loads and launches kernels, using all of the above
//!
//! Everything here follows what NVIDIA publishes in its repositories
//! `open-gpu-kernel-modules` and `open-gpu-doc`. Names in capitals are
//! NVIDIA's, so you can search for them there, and `tests/headers.rs` compares
//! every one of them with NVIDIA's files. Those files do not say in which order
//! to do things. That comes from two projects with a runtime of their own:
//! tinygrad (`ops_nv.py`) and Sounio (pull request 3816).

pub mod bits;
pub mod card;
pub mod card_abi;
pub mod crash;
pub mod cubin;
pub mod driver;
pub mod driver_abi;
pub mod queue;
pub mod runtime;

pub use card::Memory;
pub use runtime::{Kernel, Runtime};
