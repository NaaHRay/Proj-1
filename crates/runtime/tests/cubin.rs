//! Reads files that two versions of `ptxas` made: the oldest one that knows the
//! RTX 4070, and a recent one. Both contain the two kernels in
//! crates/device/src/small_kernels.rs.

use runtime::cubin::parse;

const FILES: [(&str, &[u8]); 2] = [
    ("11.8", include_bytes!("data/ptxas-11.8.cubin")),
    ("13.5", include_bytes!("data/ptxas-13.5.cubin")),
];

#[test]
fn finds_everything_about_each_kernel() {
    for (version, file) in FILES {
        let mut kernels = parse(file).unwrap();
        kernels.sort_by(|a, b| a.name.cmp(&b.name));
        let names: Vec<_> = kernels.iter().map(|kernel| kernel.name.as_str()).collect();
        assert_eq!(names, ["add_one", "copy"], "ptxas {version}");
        for (kernel, buffers) in kernels.iter().zip([1, 2]) {
            // An address for each buffer, and three numbers.
            assert_eq!(kernel.arguments_bytes, buffers * 8 + 3 * 4);
            assert_eq!(kernel.arguments_offset, 0x160);
            assert!((4..20).contains(&kernel.registers), "{}", kernel.registers);
            // An instruction has 16 bytes, and code is filled up to 128.
            assert!(!kernel.code.is_empty() && kernel.code.len().is_multiple_of(128));
        }
    }
}

#[test]
fn broken_files_are_errors_and_not_crashes() {
    for (_, file) in FILES {
        for bytes in 0..file.len() {
            // It may miss that something at the end is gone, but must not panic.
            let _ = parse(&file[..bytes]);
            let mut changed = file.to_vec();
            changed[bytes] ^= 0xff;
            let _ = parse(&changed);
        }
        assert!(parse(&file[..file.len() / 2]).is_err());
    }
    assert!(parse(b"").is_err());
    assert!(parse(b"#!/bin/sh").is_err());
}
