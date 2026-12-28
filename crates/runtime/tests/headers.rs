//! Compares our structs and numbers with NVIDIA's own files.
//!
//! This writes a C program that includes NVIDIA's files and claims, for every
//! number, field and struct in this crate, that both sides agree. If a claim is
//! wrong, the C compiler says which. To run it, download NVIDIA's files for a
//! driver version, for example the one `cat /sys/module/nvidia/version` shows:
//!
//! ```sh
//! git clone --depth 1 --branch 580.95.05 https://github.com/NVIDIA/open-gpu-kernel-modules
//! git clone --depth 1 https://github.com/NVIDIA/open-gpu-doc
//! NVIDIA_DRIVER=$PWD/open-gpu-kernel-modules NVIDIA_DOC=$PWD/open-gpu-doc \
//!     cargo test -p runtime --test headers -- --ignored
//! ```

use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use runtime::bits::Field;
use runtime::driver::Version;
use runtime::{card_abi, driver_abi::*};

/// Claims that a struct has the same size and the same fields. Leaving out one
/// of our fields is a compile error.
macro_rules! same {
    ($c:expr, $ours:ident $(<$added:literal>)? $kind:ident $theirs:ident { $($field:ident: $name:expr),* $(,)? }) => {{
        type Ours = $ours $(<$added>)?;
        // Not called. It exists to make sure that every field is listed.
        let _all = |$ours { $($field: _),* }: Ours| {};
        compare_size($c, size_of::<Ours>(), stringify!($kind), stringify!($theirs));
        $(
            let name: &str = $name;
            if !name.is_empty() {
                let offset = std::mem::offset_of!(Ours, $field);
                let example = Ours::zeroed();
                let bytes = size_of_val(&{ example.$field });
                writeln!(
                    $c,
                    "CLAIM(offsetof({theirs}, {name}) == {offset}); \
                     CLAIM(sizeof((({theirs} *)0)->{name}) == {bytes});",
                    theirs = stringify!($theirs),
                )
                .unwrap();
            }
        )*
    }};
}

/// `exact`: the driver compares the sizes. `larger`: it copies as many bytes as
/// its version has, so ours may have more at the end.
fn compare_size(c: &mut String, ours: usize, kind: &str, theirs: &str) {
    let test = match kind {
        "exact" => "==",
        "larger" => "<=",
        _ => unreachable!("{kind}"),
    };
    writeln!(c, "CLAIM(sizeof({theirs}) {test} {ours});").unwrap();
}

fn compare_numbers(c: &mut String, numbers: &[(&str, u32)]) {
    for (name, value) in numbers {
        writeln!(c, "CLAIM((unsigned long long)({name}) == {value:#x}ull);").unwrap();
    }
}

/// NVIDIA defines a field as `7:4`, which is not valid C by itself. It is the
/// second half of `1 ? 7:4`, though, which gives the 7.
fn compare_fields(c: &mut String, prefix: &str, fields: &[(&str, Field)]) {
    for (name, Field { high, low }) in fields {
        writeln!(
            c,
            "CLAIM((1 ? {prefix}{name}) == {high}); CLAIM((0 ? {prefix}{name}) == {low});"
        )
        .unwrap();
    }
}

const START: &str = "#include <stddef.h>\n#define CLAIM(x) _Static_assert(x, #x)\n";

fn compile(name: &str, code: &str, options: &[String]) {
    let file =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}.c", std::process::id()));
    std::fs::write(&file, code).unwrap();
    let mut compiler = Command::new("cc");
    compiler
        .args(["-fsyntax-only", "-w"])
        .args(options)
        .arg(&file);
    let result = compiler.output().expect("this needs a C compiler");
    std::fs::remove_file(&file).unwrap();
    let errors = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{errors}");
    println!("{name}: {} claims hold", code.matches("CLAIM(").count() - 1);
}

fn folder(variable: &str) -> PathBuf {
    let folder = std::env::var_os(variable);
    folder
        .unwrap_or_else(|| panic!("set {variable}; see the top of this file"))
        .into()
}

#[test]
#[ignore = "needs NVIDIA's files"]
fn driver() {
    let nvidia = folder("NVIDIA_DRIVER");
    let version = std::fs::read_to_string(nvidia.join("version.mk")).unwrap();
    let version = version
        .lines()
        .find_map(|line| line.strip_prefix("NVIDIA_VERSION = "));
    let version = Version::parse(version.unwrap()).unwrap();

    let mut c = START.to_owned();
    for file in [
        "nvtypes.h",
        "nvos.h",
        "nvstatus.h",
        "class/cl0000.h",
        "class/cl0040.h",
        "class/cl003e.h",
        "class/cl0041.h",
        "class/cl0070.h",
        "class/cl0071.h",
        "class/cl0080.h",
        "class/cl2080.h",
        "class/cl83de.h",
        "class/cl9067.h",
        "class/cl90f1.h",
        "class/cla06c.h",
        "class/clc361.h",
        "class/clc461.h",
        "class/clc56f.h",
        "class/clc9c0.h",
        "alloc/alloc_channel.h",
        "ctrl/ctrl0000/ctrl0000gpu.h",
        "ctrl/ctrl0080/ctrl0080gpu.h",
        "ctrl/ctrl0080/ctrl0080gr.h",
        "ctrl/ctrl2080/ctrl2080gpu.h",
        "ctrl/ctrl2080/ctrl2080gr.h",
        "ctrl/ctrl83de/ctrl83dedebug.h",
        "ctrl/ctrla06c.h",
        "ctrl/ctrlc36f.h",
        "nv-ioctl.h",
        "nv_escape.h",
        "nv-unix-nvos-params-wrappers.h",
        "uvm_ioctl.h",
        "uvm_linux_ioctl.h",
    ] {
        writeln!(c, "#include \"{file}\"").unwrap();
    }

    compare_numbers(&mut c, NUMBERS);
    compare_numbers(&mut c, ERRORS);
    compare_fields(&mut c, "", FIELDS);
    writeln!(c, "CLAIM(offsetof(Nvc56fControl, GPPut) == {RING_PUT});").unwrap();
    writeln!(c, "CLAIM(sizeof(Nvc56fControl) <= {QUEUE_STATE_BYTES});").unwrap();
    driver_structs(&mut c, version);

    let include = [
        "src/common/sdk/nvidia/inc",
        "src/common/inc",
        "kernel-open/common/inc",
        "kernel-open/nvidia-uvm",
        "src/nvidia/arch/nvalloc/unix/include",
    ];
    let include = include.map(|path| format!("-I{}", nvidia.join(path).display()));
    let options = [
        vec!["-DNV_UNIX".into(), "-DNV_LINUX".into()],
        include.to_vec(),
    ]
    .concat();
    compile(
        &format!("driver {}.{}", version.major, version.minor),
        &c,
        &options,
    );
}

fn driver_structs(c: &mut String, version: Version) {
    same!(c, Create exact NVOS21_PARAMETERS {
        client: "hRoot", parent: "hObjectParent", object: "hObjectNew", class: "hClass",
        parameters: "pAllocParms", parameters_size: "paramsSize", status: "status",
    });
    same!(c, Free exact NVOS00_PARAMETERS {
        client: "hRoot", parent: "hObjectParent", object: "hObjectOld", status: "status",
    });
    same!(c, Control exact NVOS54_PARAMETERS {
        client: "hClient", object: "hObject", command: "cmd", flags: "flags",
        parameters: "params", parameters_size: "paramsSize", status: "status",
    });
    same!(c, ShareMemory exact nv_ioctl_nvos02_parameters_with_fd {
        client: "params.hRoot", parent: "params.hObjectParent", object: "params.hObjectNew",
        class: "params.hClass", flags: "params.flags", address: "params.pMemory",
        limit: "params.limit", status: "params.status", padding: "", file: "fd",
    });
    same!(c, MapForCpu exact nv_ioctl_nvos33_parameters_with_fd {
        client: "params.hClient", device: "params.hDevice", memory: "params.hMemory",
        offset: "params.offset", length: "params.length", address: "params.pLinearAddress",
        status: "params.status", flags: "params.flags", file: "fd",
    });
    if version.major >= 580 {
        same!(c, MapForCard<2> exact NVOS46_PARAMETERS {
            client: "hClient", device: "hDevice", addresses: "hDma", memory: "hMemory",
            offset: "offset", length: "length", flags: "flags", added: "",
            address: "dmaOffset", status: "status",
        });
    } else {
        same!(c, MapForCard<0> exact NVOS46_PARAMETERS {
            client: "hClient", device: "hDevice", addresses: "hDma", memory: "hMemory",
            offset: "offset", length: "length", flags: "flags", added: "",
            address: "dmaOffset", status: "status",
        });
    }
    same!(c, CardInfo exact nv_ioctl_card_info_t {
        valid: "valid", domain: "pci_info.domain", bus: "pci_info.bus", slot: "pci_info.slot",
        function: "pci_info.function", vendor: "pci_info.vendor_id", device: "pci_info.device_id",
        id: "gpu_id", interrupt_line: "interrupt_line", registers_address: "reg_address",
        registers_size: "reg_size", memory_address: "fb_address", memory_size: "fb_size",
        minor: "minor_number", name: "dev_name",
    });
    same!(c, RegisterFile exact nv_ioctl_register_fd_t { control: "ctl_fd" });

    same!(c, NewDevice larger NV0080_ALLOC_PARAMETERS {
        device: "deviceId", client_share: "hClientShare", target_client: "hTargetClient",
        target_device: "hTargetDevice", flags: "flags", address_space_size: "vaSpaceSize",
        address_space_start: "vaStartInternal", address_space_limit: "vaLimitInternal",
        address_space_mode: "vaMode",
    });
    same!(c, NewSubdevice larger NV2080_ALLOC_PARAMETERS { subdevice: "subDeviceId" });
    same!(c, NewVirtualMemory larger NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS {
        offset: "offset", limit: "limit", address_space: "hVASpace",
    });
    same!(c, NewMemory larger NV_MEMORY_ALLOCATION_PARAMS {
        owner: "owner", kind: "type", flags: "flags", width: "width", height: "height",
        pitch: "pitch", attributes: "attr", attributes2: "attr2", format: "format",
        compression_coverage: "comprCovg", depth_coverage: "zcullCovg", range_low: "rangeLo",
        range_high: "rangeHi", size: "size", alignment: "alignment", offset: "offset",
        limit: "limit", address: "address", compression_offset: "ctagOffset",
        address_space: "hVASpace", internal_flags: "internalflags", tag: "tag",
        numa_node: "numaNode",
    });
    same!(c, NewAddressSpace larger NV_VASPACE_ALLOCATION_PARAMETERS {
        index: "index", flags: "flags", size: "vaSize", internal_start: "vaStartInternal",
        internal_limit: "vaLimitInternal", big_page_size: "bigPageSize", base: "vaBase",
        process: "",
    });
    same!(c, NewQueueGroup larger NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS {
        error: "hObjectError", memory_error: "hObjectEccError", address_space: "hVASpace",
        engine: "engineType", is_virtual_machine_plugin: "bIsCallingContextVgpuPlugin",
        reserved: "",
    });
    same!(c, NewContextShare larger NV_CTXSHARE_ALLOCATION_PARAMETERS {
        address_space: "hVASpace", flags: "flags", id: "subctxId", reserved: "",
    });
    if version.major >= 610 {
        same!(c, NewQueue<1> larger NV_CHANNEL_ALLOC_PARAMS {
            error: "hObjectError", buffer: "hObjectBuffer", ring: "gpFifoOffset",
            entries: "gpFifoEntries", flags: "flags", context_share: "hContextShare",
            address_space: "hVASpace", added: "hHandleVASpace", state_memory: "hUserdMemory",
            state_offset: "userdOffset", engine: "engineType", reserved: "",
        });
    } else {
        same!(c, NewQueue<0> larger NV_CHANNEL_ALLOC_PARAMS {
            error: "hObjectError", buffer: "hObjectBuffer", ring: "gpFifoOffset",
            entries: "gpFifoEntries", flags: "flags", context_share: "hContextShare",
            address_space: "hVASpace", added: "", state_memory: "hUserdMemory",
            state_offset: "userdOffset", engine: "engineType", reserved: "",
        });
    }
    same!(c, NewDebugger larger NV83DE_ALLOC_PARAMETERS {
        obsolete: "hDebuggerClient_Obsolete", client: "hAppClient", compute: "hClass3dObject",
    });

    same!(c, CardId exact NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS {
        id: "gpuId", flags: "gpuFlags", device: "deviceInstance", subdevice: "subDeviceInstance",
        sli_status: "sliStatus", board: "boardId", instance: "gpuInstance", numa_node: "numaId",
    });
    same!(c, ClassList exact NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS {
        count: "numClasses", list: "classList",
    });
    same!(c, CardUuid exact NV2080_CTRL_GPU_GET_GID_INFO_PARAMS {
        index: "index", flags: "flags", length: "length", data: "data",
    });
    same!(c, ComputeInfo exact NV2080_CTRL_GR_GET_INFO_PARAMS {
        count: "grInfoListSize", list: "grInfoList", route: "grRouteInfo",
    });
    same!(c, ComputeFact exact NV2080_CTRL_GR_INFO { index: "index", data: "data" });
    if version.major >= 575 {
        same!(c, StartQueue<2> exact NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS {
            enable: "bEnable", added: "",
        });
    } else {
        same!(c, StartQueue<1> exact NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS {
            enable: "bEnable", added: "",
        });
    }
    same!(c, QueueToken exact NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS {
        token: "workSubmitToken",
    });
    same!(c, ProcessorErrors exact NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS {
        queue: "hTargetChannel", count: "numSMsToRead", errors: "smErrorStateArray",
        obsolete: "mmuFaultInfo", bad_address_valid: "mmuFault.valid",
        bad_address_info: "mmuFault.faultInfo", first: "startingSM",
    });
    same!(c, ProcessorError exact NV83DE_SM_ERROR_STATE_REGISTERS {
        global: "hwwGlobalEsr", warp: "hwwWarpEsr", warp_pc_low: "hwwWarpEsrPc",
        global_mask: "hwwGlobalEsrReportMask", warp_mask: "hwwWarpEsrReportMask",
        // Before 620, this was unnamed padding.
        info: if version.major >= 620 { "hwwEsrInfo" } else { "" }, address: "hwwEsrAddr", warp_pc: "hwwWarpEsrPc64",
        cga: "hwwCgaEsr", cga_mask: "hwwCgaEsrReportMask",
    });
    same!(c, BadAddresses exact NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS {
        list: "mmuFaultInfoList", count: "count",
    });
    same!(c, BadAddress exact NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_ENTRY {
        address: "faultAddress", kind: "faultType", access: "accessType",
    });

    same!(c, Initialize exact UVM_INITIALIZE_PARAMS { flags: "flags", status: "rmStatus" });
    same!(c, InitializeMemory exact UVM_MM_INITIALIZE_PARAMS { file: "uvmFd", status: "rmStatus" });
    same!(c, RegisterCard exact UVM_REGISTER_GPU_PARAMS {
        card: "gpu_uuid", numa_enabled: "numaEnabled", numa_node: "numaNodeId",
        control: "rmCtrlFd", client: "hClient", partition: "hSmcPartRef", status: "rmStatus",
    });
    same!(c, RegisterAddressSpace exact UVM_REGISTER_GPU_VASPACE_PARAMS {
        card: "gpuUuid", control: "rmCtrlFd", client: "hClient", address_space: "hVaSpace",
        status: "rmStatus",
    });
    same!(c, RegisterQueue exact UVM_REGISTER_CHANNEL_PARAMS {
        card: "gpuUuid", control: "rmCtrlFd", client: "hClient", queue: "hChannel",
        base: "base", length: "length", status: "rmStatus",
    });
    same!(c, ReserveAddresses exact UVM_CREATE_EXTERNAL_RANGE_PARAMS {
        base: "base", length: "length", status: "rmStatus",
    });
    same!(c, MapMemory exact UVM_MAP_EXTERNAL_ALLOCATION_PARAMS {
        base: "base", length: "length", offset: "offset", cards: "perGpuAttributes",
        cards_count: "gpuAttributesCount", control: "rmCtrlFd", client: "hClient",
        memory: "hMemory", status: "rmStatus",
    });
    same!(c, MapAttributes exact UvmGpuMappingAttributes {
        card: "gpuUuid", access: "gpuMappingType", caching: "gpuCachingType",
        format: "gpuFormatType", element_bits: "gpuElementBits",
        compression: "gpuCompressionType",
    });
    if version.major >= 590 {
        same!(c, FreeAddresses<0> exact UVM_FREE_PARAMS {
            base: "base", added: "", status: "rmStatus",
        });
    } else {
        same!(c, FreeAddresses<1> exact UVM_FREE_PARAMS {
            base: "base", added: "length", status: "rmStatus",
        });
    }
}

#[test]
#[ignore = "needs NVIDIA's files"]
fn card() {
    let nvidia = folder("NVIDIA_DOC");
    // The launch description's fields are defined through a helper, MW.
    let mut c = format!("{START}#define MW(x) x\n");
    for file in ["compute/clc9c0.h", "compute/clc9c0qmd.h", "host/clc56f.h"] {
        writeln!(c, "#include \"{file}\"").unwrap();
    }
    compare_numbers(&mut c, card_abi::NUMBERS);
    compare_fields(&mut c, "", card_abi::FIELDS);
    compare_fields(&mut c, "NVC9C0_QMDV03_00_", card_abi::qmd::FIELDS);
    compare_fields(
        &mut c,
        "NVC9C0_QMDV03_00_",
        card_abi::qmd::FIELDS_OF_TABLE_0,
    );
    let sysmembar = card_abi::qmd::CWD_MEMBAR_TYPE_L1_SYSMEMBAR;
    writeln!(
        c,
        "CLAIM(NVC9C0_QMDV03_00_CWD_MEMBAR_TYPE_L1_SYSMEMBAR == {sysmembar});"
    )
    .unwrap();
    // Some of these files include one of the driver's.
    let include = [
        nvidia.join("classes"),
        folder("NVIDIA_DRIVER").join("src/common/sdk/nvidia/inc"),
    ];
    compile(
        "card",
        &c,
        &include.map(|path| format!("-I{}", path.display())),
    );
}
