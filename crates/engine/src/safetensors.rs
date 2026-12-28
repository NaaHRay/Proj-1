//! Reader for `.safetensors`, the file format the weights come in.
//!
//! The layout is:
//!
//! ```text
//! 8 bytes     N, the header length (little-endian u64)
//! N bytes     JSON: {"tensor name": {"dtype", "shape", "data_offsets"}, ...}
//! the rest    raw numbers; data_offsets count from the start of this part
//! ```

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

/// Where one tensor is in the file, and how to interpret its bytes.
#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// A block of numbers with a shape. A 2×3 tensor stores row 0, then row 1.
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// An open file whose header has been read. Tensor data is read on request.
pub struct SafeTensors {
    file: File,
    data_start: u64,
    entries: BTreeMap<String, Entry>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_inner(path).with_context(|| format!("reading {}", path.display()))
    }

    fn open_inner(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();

        let mut len_bytes = [0; 8];
        file.read_exact_at(&mut len_bytes, 0)?;
        let header_len = u64::from_le_bytes(len_bytes);
        // Check before allocating: a corrupt length could ask for exabytes.
        ensure!(
            header_len <= file_len - 8,
            "header claims {header_len} bytes, but the file has only {file_len}"
        );

        let mut header = vec![0; header_len as usize];
        file.read_exact_at(&mut header, 8)?;
        let mut header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&header)?;
        // Free-form notes from whoever wrote the file, not a tensor.
        header.remove("__metadata__");

        let mut entries = BTreeMap::new();
        for (name, value) in header {
            let entry = Entry::deserialize(value).with_context(|| format!("tensor {name}"))?;
            entries.insert(name, entry);
        }
        Ok(Self {
            file,
            data_start: 8 + header_len,
            entries,
        })
    }

    /// Every tensor name, in alphabetical order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Reads a tensor of floating-point numbers, widening it to `f32`.
    pub fn floats(&self, name: &str) -> Result<Tensor> {
        let entry = self.entry(name)?;
        let data = match entry.dtype.as_str() {
            "F32" => self
                .values::<4>(name, entry)?
                .into_iter()
                .map(f32::from_le_bytes)
                .collect(),
            // bfloat16 is the top half of an f32, so widening it just puts the
            // missing lower 16 bits back as zeros. No rounding happens.
            "BF16" => self
                .values::<2>(name, entry)?
                .into_iter()
                .map(|b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                .collect(),
            other => bail!("tensor {name}: {other} is not a supported number format"),
        };
        Ok(Tensor {
            shape: entry.shape.clone(),
            data,
        })
    }

    /// Reads a list of token numbers, stored as 64-bit integers.
    pub fn tokens(&self, name: &str) -> Result<Vec<u32>> {
        let entry = self.entry(name)?;
        ensure!(
            entry.dtype == "I64",
            "tensor {name}: expected I64, found {}",
            entry.dtype
        );
        self.values::<8>(name, entry)?
            .into_iter()
            .map(|b| Ok(u32::try_from(i64::from_le_bytes(b))?))
            .collect()
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .with_context(|| format!("the file has no tensor named {name}"))
    }

    /// Reads a tensor's raw values, each of them `SIZE` bytes.
    fn values<const SIZE: usize>(&self, name: &str, entry: &Entry) -> Result<Vec<[u8; SIZE]>> {
        let [start, end] = entry.data_offsets;
        let count = entry
            .shape
            .iter()
            .try_fold(1usize, |total, &dim| total.checked_mul(dim));
        let expected = count.and_then(|count| count.checked_mul(SIZE));
        let actual = end.checked_sub(start).map(|len| len as usize);
        ensure!(
            expected.is_some() && expected == actual,
            "tensor {name}: shape {:?} does not match its byte range {start}..{end}",
            entry.shape
        );
        ensure!(
            self.data_start.checked_add(end) <= Some(self.file.metadata()?.len()),
            "tensor {name} runs past the end of the file; is the download complete?"
        );

        let mut bytes = vec![0; (end - start) as usize];
        self.file
            .read_exact_at(&mut bytes, self.data_start + start)
            .with_context(|| format!("tensor {name}"))?;
        Ok(bytes.as_chunks::<SIZE>().0.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(name: &str, header: &str, data: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("engine-{}-{name}", std::process::id()));
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn reads_bf16() {
        // 1.0, -2.0 and 0.5 as bfloat16.
        let data = [0x80, 0x3f, 0x00, 0xc0, 0x00, 0x3f];
        let path = write(
            "bf16",
            r#"{"__metadata__":{"format":"pt"},"x":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#,
            &data,
        );
        let tensor = SafeTensors::open(&path).unwrap().floats("x").unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(tensor.shape, [3]);
        assert_eq!(tensor.data, [1.0, -2.0, 0.5]);
    }

    #[test]
    fn rejects_damaged_files() {
        let header = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let truncated = write("truncated", header, &[0; 4]);
        let error = SafeTensors::open(&truncated).unwrap().floats("x").err();
        assert!(error.unwrap().to_string().contains("past the end"));
        std::fs::remove_file(truncated).unwrap();

        let huge = write("huge", "", &[]);
        std::fs::write(&huge, u64::MAX.to_le_bytes()).unwrap();
        assert!(SafeTensors::open(&huge).is_err());
        std::fs::remove_file(huge).unwrap();
    }
}
