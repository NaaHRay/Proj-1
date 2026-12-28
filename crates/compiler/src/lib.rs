//! Turns a model into GPU programs.
//!
//! The model passes through three languages, each closer to the hardware:
//!
//! ```text
//! graph    whole tensors      "multiply this table by this vector, then add"
//!   │ fuse: decide what one GPU program (a kernel) should do
//! kernel   one thread         "out[i] = sum(j: table[1024*i + j] * x[j])"
//!   │ lower: spell it out in steps
//! ptx      one instruction    "mul.rn.f32 %f2, %f0, %f1;"
//! ```
//!
//! Every language has an interpreter that runs on the CPU. All three must give
//! exactly the same answer, down to the last bit, so when they do not, it is
//! clear which step broke.
//!
//! A good reading order:
//!
//! 1. [`scalar`]: the operations on single numbers, shared by all languages
//! 2. [`graph`], and [`qwen3`] for the model written in it
//! 3. [`expr`] and [`kernel`]: the second language
//! 4. [`fuse`]: from the first to the second
//! 5. [`ptx`] and [`lower`]: the third, and how to get there
//! 6. [`memory`]: which results can share the same memory
//! 7. [`program`]: everything put together
//!
//! The interpreters are [`graph_eval`], [`kernel_eval`] and, for PTX, the
//! simulator in the `device` crate. [`random`] makes programs to test them on.

pub mod expr;
pub mod fuse;
pub mod graph;
pub mod graph_eval;
pub mod kernel;
pub mod kernel_eval;
pub mod lower;
pub mod memory;
pub mod program;
pub mod ptx;
pub mod qwen3;
pub mod random;
pub mod scalar;
