//! The memory planner: lets results share memory when they are not needed at
//! the same time.
//!
//! Imagine the program's steps along one side of a sheet of paper and memory
//! along the other. A result is a rectangle: as wide as the steps it is needed
//! for, as tall as its size. The planner places the rectangles without overlap,
//! trying to use as little height as possible.

/// A result that needs memory.
#[derive(Clone, Debug)]
pub struct Need {
    pub bytes: usize,
    /// The step that writes it.
    pub first: usize,
    /// The last step that reads it.
    pub last: usize,
}

#[derive(Debug, PartialEq)]
pub struct Plan {
    /// Where each result starts, in the order they were given.
    pub offsets: Vec<usize>,
    /// How much memory everything takes together.
    pub bytes: usize,
}

/// Every result starts at a multiple of this, so that none shares one of the
/// card's cache lines with another.
const ALIGNMENT: usize = 256;

/// Places the largest results first, each in the lowest gap that is free for as
/// long as it is needed. Not always perfect, but fast and usually close.
pub fn plan(needs: &[Need]) -> Plan {
    let mut order: Vec<usize> = (0..needs.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(needs[*i].bytes));

    let mut offsets = vec![0; needs.len()];
    let mut placed: Vec<usize> = Vec::new();
    for new in order {
        // Those in the way, from the bottom up.
        let mut in_the_way: Vec<usize> = placed
            .iter()
            .copied()
            .filter(|old| needs[*old].first <= needs[new].last)
            .filter(|old| needs[new].first <= needs[*old].last)
            .collect();
        in_the_way.sort_by_key(|old| offsets[*old]);

        let mut offset = 0;
        for old in in_the_way {
            if offset + needs[new].bytes <= offsets[old] {
                break; // It fits below this one.
            }
            let above = (offsets[old] + needs[old].bytes).next_multiple_of(ALIGNMENT);
            offset = offset.max(above);
        }
        offsets[new] = offset;
        placed.push(new);
    }
    let ends = offsets.iter().zip(needs).map(|(o, need)| o + need.bytes);
    Plan {
        bytes: ends.max().unwrap_or(0),
        offsets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::rng::Rng;

    #[test]
    fn reuses_memory_once_it_is_free() {
        let need = |bytes, first, last| Need { bytes, first, last };
        let plan = plan(&[need(1024, 0, 1), need(1024, 1, 2), need(1024, 2, 3)]);
        assert_eq!(plan.bytes, 2048);
        assert_eq!(plan.offsets[0], plan.offsets[2]);
    }

    #[test]
    fn never_overlaps() {
        let mut rng = Rng::new(1);
        for _ in 0..500 {
            let needs: Vec<Need> = (0..rng.below(40))
                .map(|_| {
                    let first = rng.below(30);
                    let last = first + rng.below(10);
                    let bytes = 4 * (1 + rng.below(1000));
                    Need { bytes, first, last }
                })
                .collect();
            let plan = plan(&needs);
            for (a, b) in (0..needs.len()).flat_map(|b| (0..b).map(move |a| (a, b))) {
                let same_time = needs[a].first <= needs[b].last && needs[b].first <= needs[a].last;
                let end = |i: usize| plan.offsets[i] + needs[i].bytes;
                let same_place = plan.offsets[a] < end(b) && plan.offsets[b] < end(a);
                assert!(!(same_time && same_place), "{:?} {:?}", needs[a], needs[b]);
                assert!(end(b) <= plan.bytes);
            }
        }
    }
}
