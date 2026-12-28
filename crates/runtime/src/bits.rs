//! Numbers that are packed together.
//!
//! NVIDIA's structs and commands often put several small numbers into one word.
//! Its headers write the place of such a number as `7:4`, for bits 4 up to and
//! including 7.

/// The place of a number: its highest and lowest bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub high: u32,
    pub low: u32,
}

impl Field {
    /// A word that holds `value` at this place, and is 0 everywhere else.
    /// Combine such words with `|`.
    pub fn of(self, value: u32) -> u32 {
        assert!(self.fits(value.into()), "{value} does not fit in {self:?}");
        value << self.low
    }

    pub fn fits(self, value: u64) -> bool {
        let bits = self.high - self.low + 1;
        bits >= u64::BITS || value >> bits == 0
    }
}

/// Defines numbers under the names NVIDIA uses, and a list of all of them that
/// the tests compare with NVIDIA's files.
macro_rules! numbers {
    ($list:ident: $($(#[$doc:meta])* $name:ident = $value:expr;)*) => {
        $($(#[$doc])* pub const $name: u32 = $value;)*
        pub const $list: &[(&str, u32)] = &[$((stringify!($name), $name)),*];
    };
}

/// The same for [`Field`]s.
macro_rules! fields {
    ($list:ident: $($(#[$doc:meta])* $name:ident = $high:literal : $low:literal;)*) => {
        $(
            $(#[$doc])*
            pub const $name: crate::bits::Field = crate::bits::Field { high: $high, low: $low };
        )*
        pub const $list: &[(&str, crate::bits::Field)] = &[$((stringify!($name), $name)),*];
    };
}

pub(crate) use {fields, numbers};
