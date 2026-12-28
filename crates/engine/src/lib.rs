//! The reference engine: runs a Qwen3 model on the CPU, slowly and simply.
//!
//! Its job is to be obviously correct. The compiler and the GPU runtime are
//! later checked against the numbers it produces.
//!
//! A good reading order is the order data flows through it:
//!
//! 1. [`tokenizer`]: text to token numbers
//! 2. [`safetensors`] and [`config`]: the model's files
//! 3. [`ops`] and [`rope`]: the maths building blocks
//! 4. [`model`] and [`cache`]: the layers, and the memory of earlier tokens
//! 5. [`session`] and [`sampler`]: the loop that writes one token at a time
//! 6. [`chat`]: the format that turns a conversation into one long prompt

pub mod cache;
pub mod chat;
pub mod config;
pub mod model;
pub mod ops;
pub mod rng;
pub mod rope;
pub mod safetensors;
pub mod sampler;
pub mod session;
pub mod tokenizer;
