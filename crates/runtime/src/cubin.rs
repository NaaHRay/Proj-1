//! Reads the files that `ptxas` makes, which NVIDIA calls cubins.
//!
//! `ptxas` turns PTX into the card's own machine code. The file it writes has
//! the usual format for programs on Linux, ELF: a list of named sections. For
//! each kernel there is one with its code, and some that say how many registers
//! it uses and where it expects its arguments.
//!
//! NVIDIA does not document those last sections. What the numbers mean comes
//! from tinygrad. Anything a kernel needs that this runtime does not provide is
//! an error, instead of a crash later.

use anyhow::{Context, Result, bail, ensure};

/// One kernel, ready to be copied to the card.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelCode {
    pub name: String,
    pub code: Vec<u8>,
    /// How many registers each thread needs.
    pub registers: u32,
    /// Where in the table of constants the kernel looks for its arguments.
    pub arguments_offset: usize,
    pub arguments_bytes: usize,
}

/// Facts about a kernel or the whole file: a kind, and some bytes.
mod fact {
    /// The kernel's symbol, and the place and size of its arguments.
    pub const ARGUMENTS: u8 = 0x0a;
    /// The kernel's symbol, and how much memory it needs besides registers.
    pub const STACK: u8 = 0x12;
    /// The kernel's symbol, and how many registers it uses.
    pub const REGISTERS: u8 = 0x2f;
}

/// How the names of sections with code start.
const CODE: &str = ".text.";

struct Section<'a> {
    name: &'a str,
    kind: u32,
    data: &'a [u8],
    /// The number of a related section.
    link: usize,
}

/// Finds all kernels in a cubin, in no particular order.
pub fn parse(file: &[u8]) -> Result<Vec<KernelCode>> {
    let sections = sections(file).context("this is not a proper cubin")?;
    for section in &sections {
        // Kernels with any of these need more help to start than they get here.
        let unsupported = [".nv.shared", ".nv.global", ".rel.text", ".rela.text"];
        let other_constants =
            section.name.starts_with(".nv.constant") && !section.name.starts_with(".nv.constant0.");
        ensure!(
            !other_constants
                && !unsupported
                    .iter()
                    .any(|name| section.name.starts_with(name)),
            "the runtime does not support kernels with a section {:?}",
            section.name
        );
    }

    if !sections
        .iter()
        .any(|section| section.name.starts_with(CODE))
    {
        // There is nothing to know about no kernels.
        return Ok(Vec::new());
    }
    let find = |name: &str| sections.iter().find(|section| section.name == name);
    let general = find(".nv.info").context("the cubin has no section .nv.info")?;
    let symbols = Symbols::new(&sections, general.link)?;
    let mut kernels = Vec::new();
    for section in &sections {
        let Some(name) = section.name.strip_prefix(CODE) else {
            continue;
        };
        let about = |wanted: u8| -> Result<Option<u32>> {
            for (kind, data) in facts(general.data)? {
                if kind == wanted && symbols.name(u32_at(data, 0)? as usize)? == name {
                    return Ok(Some(u32_at(data, 4)?));
                }
            }
            Ok(None)
        };
        let stack = about(fact::STACK)?.unwrap_or(0);
        ensure!(
            stack == 0,
            "{name} needs {stack} bytes of memory per thread; registers only, please"
        );

        let own = find(&format!(".nv.info.{name}"));
        let own = own.with_context(|| format!("the cubin has no facts about {name}"))?;
        let arguments = facts(own.data)?
            .into_iter()
            .find(|(kind, _)| *kind == fact::ARGUMENTS);
        let (_, arguments) = arguments.with_context(|| format!("where are {name}'s arguments?"))?;
        kernels.push(KernelCode {
            name: name.to_owned(),
            code: section.data.to_vec(),
            registers: about(fact::REGISTERS)?
                .with_context(|| format!("how many registers does {name} use?"))?,
            arguments_offset: u16_at(arguments, 4)?.into(),
            arguments_bytes: u16_at(arguments, 6)?.into(),
        });
    }
    Ok(kernels)
}

/// Reads the list of sections. The layout is that of every 64-bit ELF file.
fn sections(file: &[u8]) -> Result<Vec<Section<'_>>> {
    const SECTION_BYTES: usize = 64;
    const NO_DATA: u32 = 8;
    /// The kind of processor this file is for: "NVIDIA CUDA architecture".
    const CUDA: u16 = 190;
    ensure!(
        file.starts_with(b"\x7fELF\x02\x01"),
        "it is not a 64-bit ELF file"
    );
    ensure!(u16_at(file, 18)? == CUDA, "it is not for an NVIDIA card");
    let table = u64_at(file, 40)? as usize;
    ensure!(
        u16_at(file, 58)? as usize == SECTION_BYTES,
        "unknown kind of section table"
    );
    let count = u16_at(file, 60)? as usize;
    let names = u16_at(file, 62)? as usize;

    let entry = |index: usize| slice(file, table + index * SECTION_BYTES, SECTION_BYTES);
    let data = |entry: &[u8]| -> Result<&[u8]> {
        if u32_at(entry, 4)? == NO_DATA {
            return Ok(&[]);
        }
        slice(
            file,
            u64_at(entry, 24)? as usize,
            u64_at(entry, 32)? as usize,
        )
    };
    let names = data(entry(names)?)?;
    let read = |index| {
        let entry = entry(index)?;
        Ok(Section {
            name: text_at(names, u32_at(entry, 0)? as usize)?,
            kind: u32_at(entry, 4)?,
            data: data(entry)?,
            link: u32_at(entry, 40)? as usize,
        })
    };
    (0..count).map(read).collect()
}

/// The names of everything in the file, by number.
struct Symbols<'a> {
    entries: &'a [u8],
    names: &'a [u8],
}

impl<'a> Symbols<'a> {
    fn new(sections: &[Section<'a>], index: usize) -> Result<Self> {
        const SYMBOL_TABLE: u32 = 2;
        let table = sections.get(index).context("there is no symbol table")?;
        ensure!(
            table.kind == SYMBOL_TABLE,
            "{} is not a symbol table",
            table.name
        );
        let names = sections
            .get(table.link)
            .context("the symbols have no names")?;
        Ok(Self {
            entries: table.data,
            names: names.data,
        })
    }

    fn name(&self, index: usize) -> Result<&'a str> {
        const SYMBOL_BYTES: usize = 24;
        text_at(
            self.names,
            u32_at(self.entries, index * SYMBOL_BYTES)? as usize,
        )
    }
}

/// Splits a section into its facts.
fn facts(data: &[u8]) -> Result<Vec<(u8, &[u8])>> {
    /// Facts of this form have a size and then that many bytes. In all other
    /// forms, the value itself is where the size would be.
    const HAS_BYTES: u8 = 4;
    let mut facts = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let header = slice(data, at, 4)?;
        let (form, kind) = (header[0], header[1]);
        at += 4;
        if form == HAS_BYTES {
            let size = u16_at(header, 2)? as usize;
            facts.push((kind, slice(data, at, size)?));
            at += size;
        } else if !(1..=3).contains(&form) {
            bail!("unknown form of fact: {form}");
        }
    }
    Ok(facts)
}

fn slice(data: &[u8], at: usize, bytes: usize) -> Result<&[u8]> {
    let end = at.checked_add(bytes);
    let part = end.and_then(|end| data.get(at..end));
    part.context("it ends too early")
}

fn u16_at(data: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(slice(data, at, 2)?.try_into()?))
}

fn u32_at(data: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(slice(data, at, 4)?.try_into()?))
}

fn u64_at(data: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(slice(data, at, 8)?.try_into()?))
}

/// A name, which goes on until a zero byte.
fn text_at(data: &[u8], at: usize) -> Result<&str> {
    let rest = data.get(at..).context("it ends too early")?;
    let end = rest.iter().position(|byte| *byte == 0);
    Ok(std::str::from_utf8(
        &rest[..end.context("a name does not end")?],
    )?)
}
