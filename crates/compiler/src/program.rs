//! The compiler from start to finish.

use crate::fuse::{BufferId, BufferKind, Schedule, fuse};
use crate::graph::{Graph, Shape, Size, count};
use crate::kernel::Kernel;
use crate::lower::lower;
use crate::memory::{Need, plan};
use crate::ptx::Function;

/// Everything a GPU needs to run a graph.
pub struct Program {
    pub capacity: usize,
    pub functions: Vec<Function>,
    pub buffers: Vec<Buffer>,
    /// What to run each step, in order.
    pub launches: Vec<Launch>,
    pub outputs: Vec<(String, BufferId)>,
    /// How much memory the temporary buffers share.
    pub shared_bytes: usize,
}

pub struct Buffer {
    pub place: Place,
    pub shape: Shape,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    /// Memory of its own, filled in from outside.
    Input(String),
    /// Memory of its own, kept between steps.
    Memory(String),
    /// This many bytes into the memory that temporary buffers share.
    Shared(usize),
}

pub struct Launch {
    /// Which of the program's functions to run.
    pub function: usize,
    pub buffers: Vec<BufferId>,
    /// Multiplied together, these give the number of threads.
    pub grid: Vec<Size>,
}

impl Program {
    /// How many bytes a buffer takes at its largest.
    pub fn bytes(&self, buffer: BufferId) -> usize {
        bytes(&self.buffers[buffer.0].shape, self.capacity)
    }
}

fn bytes(shape: &[Size], capacity: usize) -> usize {
    count(shape, capacity) * size_of::<f32>()
}

pub fn compile(graph: &Graph) -> Program {
    let schedule = fuse(graph);

    // A model's layers all look alike, so most kernels are copies of an earlier
    // one that work on different buffers. Those only need compiling once.
    let mut kernels: Vec<&Kernel> = Vec::new();
    let mut functions = Vec::new();
    let mut launches = Vec::new();
    for launch in &schedule.launches {
        let known = kernels.iter().position(|kernel| **kernel == launch.kernel);
        let function = known.unwrap_or_else(|| {
            let name = format!("kernel{}", functions.len());
            functions.push(lower(&launch.kernel, &name));
            kernels.push(&launch.kernel);
            functions.len() - 1
        });
        launches.push(Launch {
            function,
            buffers: launch.buffers.clone(),
            grid: launch.kernel.grid_sizes(),
        });
    }

    let (offsets, shared_bytes) = share_memory(&schedule);
    let buffers = schedule.buffers.into_iter().zip(offsets);
    Program {
        capacity: schedule.capacity,
        functions,
        launches,
        outputs: schedule.outputs,
        shared_bytes,
        buffers: buffers
            .map(|(buffer, offset)| Buffer {
                place: match buffer.kind {
                    BufferKind::Input(name) => Place::Input(name),
                    BufferKind::Memory(name) => Place::Memory(name),
                    BufferKind::Temporary => Place::Shared(offset),
                },
                shape: buffer.shape,
            })
            .collect(),
    }
}

/// Finds a place in shared memory for every temporary buffer. Gives an offset
/// for each buffer, meaningless for those that are not temporary.
fn share_memory(schedule: &Schedule) -> (Vec<usize>, usize) {
    let mut temporary = Vec::new();
    let mut needs = Vec::new();
    for (index, buffer) in schedule.buffers.iter().enumerate() {
        if buffer.kind != BufferKind::Temporary {
            continue;
        }
        let id = BufferId(index);
        let uses = |launch: &crate::fuse::Launch| launch.buffers.contains(&id);
        let first = schedule.launches.iter().position(uses);
        let last = schedule.launches.iter().rposition(uses);
        let is_output = schedule.outputs.iter().any(|(_, output)| *output == id);
        temporary.push(index);
        needs.push(Need {
            bytes: bytes(&buffer.shape, schedule.capacity),
            first: first.expect("a kernel writes it"),
            // Outputs must survive until the caller reads them.
            last: if is_output {
                schedule.launches.len()
            } else {
                last.expect("a kernel writes it")
            },
        });
    }

    let plan = plan(&needs);
    let mut offsets = vec![0; schedule.buffers.len()];
    for (index, offset) in temporary.into_iter().zip(plan.offsets) {
        offsets[index] = offset;
    }
    (offsets, plan.bytes)
}
