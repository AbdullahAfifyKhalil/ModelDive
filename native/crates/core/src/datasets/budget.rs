//! A limit on what decoding may allocate, tied to how much data is really there: a small file that
//! describes gigabytes (all-null columns, shared children, repeated ranges) is refused with a
//! message, while large files get an allowance that grows with their size.

use crate::{bail, Result};

pub struct Budget {
    left: usize,
}

impl Budget {
    /// What a decoded cell takes up, roughly, with its share of the row around it.
    pub const CELL: usize = 128;
    /// Allowed however small the input is.
    const BASE: usize = 2 << 30;

    /// For decoding `stored` bytes: 2 GB plus 64 bytes for each of them.
    pub fn new(stored: u64) -> Budget {
        Budget { left: Self::BASE.saturating_add(usize::try_from(stored).unwrap_or(usize::MAX).saturating_mul(64)) }
    }

    /// Count `items` of `size` bytes each, before allocating them.
    pub fn take(&mut self, items: usize, size: usize) -> Result<()> {
        match items.checked_mul(size).and_then(|n| self.left.checked_sub(n)) {
            Some(left) => self.left = left,
            None => bail!("This part of the file expands to more than ModelDive holds in memory at once (its stored data is far smaller than what it describes)"),
        }
        Ok(())
    }
}
