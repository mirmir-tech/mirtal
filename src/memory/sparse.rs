//! Metal placement sparse buffers: a fixed range of GPU address space whose
//! memory is mapped tile by tile. Arrays over the buffer never move, so a
//! store can grow into it and give memory back without copying.

use std::{
    fmt::{Debug, Formatter, Result as FmtResult},
    ops::Range,
    pin::Pin,
};

use mirtal_sys::sparse::ffi;

use crate::{Array, DType, Error, Result, Stream};

const SPARSE_BUFFER_LABEL: &str = "sparse buffer";
const SPARSE_BUFFER_READY_LABEL: &str = "sparse buffer ready";
const SPARSE_RELEASE_PROBE_LABEL: &str = "sparse release probe";

/// A placement sparse buffer. Its mapped tiles come from placement heaps the
/// process shares; their bytes count as active memory in [`super::stats`].
pub struct SparseBuffer {
    raw: cxx::UniquePtr<ffi::SparseBuffer>,
    tile_bytes: usize,
}

impl Debug for SparseBuffer {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter
            .debug_struct("SparseBuffer")
            .field("tiles", &self.tiles())
            .field("tile_bytes", &self.tile_bytes)
            .field("mapped_bytes", &self.mapped_bytes())
            .finish_non_exhaustive()
    }
}

impl SparseBuffer {
    /// Whether this device and OS support placement sparse buffers.
    #[must_use]
    pub fn supported() -> bool {
        ffi::sparse_buffers_supported()
    }

    /// Reserves `bytes` of address space, rounded up to whole tiles.
    pub fn new(bytes: usize) -> Result<Self> {
        Ok(Self {
            raw: ffi::new_sparse_buffer(bytes)?,
            tile_bytes: ffi::sparse_tile_bytes()?,
        })
    }

    /// The bytes one tile maps.
    #[must_use]
    pub const fn tile_bytes(&self) -> usize {
        self.tile_bytes
    }

    /// The buffer's length in tiles.
    #[must_use]
    pub fn tiles(&self) -> usize {
        self.raw.as_ref().map_or(0, ffi::sparse_buffer_tiles)
    }

    /// The whole buffer as an array of `shape` and `dtype`, without a copy.
    pub fn array(&self, shape: &[i32], dtype: DType) -> Result<Array> {
        Array::from_raw(
            ffi::sparse_buffer_array(self.native()?, shape, dtype.into())?,
            SPARSE_BUFFER_LABEL,
        )
    }

    /// Maps the tiles of `ranges` not mapped yet. Work reading them must
    /// follow [`Self::ready`].
    pub fn commit(&mut self, ranges: &[Range<usize>]) -> Result<()> {
        let (starts, counts) = split(ranges);
        Ok(ffi::sparse_buffer_commit(self.native_mut()?, &starts, &counts)?)
    }

    /// Unmaps the tiles of `ranges` and returns their memory, waiting until
    /// that completes. No work using those tiles may be in flight.
    pub fn release(&mut self, ranges: &[Range<usize>]) -> Result<()> {
        let (starts, counts) = split(ranges);
        Ok(ffi::sparse_buffer_release(self.native_mut()?, &starts, &counts)?)
    }

    /// `array` (over this buffer) once every mapping committed so far is in
    /// place on the GPU.
    pub fn ready(&self, array: &Array, stream: &Stream) -> Result<Array> {
        Array::from_raw(
            ffi::sparse_buffer_ready(self.native()?, array.native()?, stream.native()?)?,
            SPARSE_BUFFER_READY_LABEL,
        )
    }

    /// Whether `tile` is mapped.
    pub fn mapped(&self, tile: usize) -> Result<bool> {
        Ok(ffi::sparse_buffer_mapped(self.native()?, tile)?)
    }

    /// Bytes of tiles currently mapped.
    #[must_use]
    pub fn mapped_bytes(&self) -> usize {
        self.raw.as_ref().map_or(0, ffi::sparse_buffer_mapped_bytes)
    }

    fn native(&self) -> Result<&ffi::SparseBuffer> {
        self.raw.as_ref().ok_or(Error::NullHandle(SPARSE_BUFFER_LABEL))
    }

    fn native_mut(&mut self) -> Result<Pin<&mut ffi::SparseBuffer>> {
        self.raw.as_mut().ok_or(Error::NullHandle(SPARSE_BUFFER_LABEL))
    }
}

fn split(ranges: &[Range<usize>]) -> (Vec<usize>, Vec<usize>) {
    ranges
        .iter()
        .filter(|range| !range.is_empty())
        .map(|range| (range.start, range.len()))
        .unzip()
}

/// Evaluates whether releasing candidate tile ranges across one or more
/// [`SparseBuffer`]s would empty at least one shared placement heap.
pub struct SparseReleaseProbe {
    raw: cxx::UniquePtr<ffi::SparseReleaseProbe>,
}

impl Default for SparseReleaseProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseReleaseProbe {
    /// Creates an empty heap-release probe.
    #[must_use]
    pub fn new() -> Self {
        Self { raw: ffi::new_sparse_release_probe() }
    }

    /// Adds disjoint candidate tile ranges from `buffer` to the probe.
    pub fn add(&mut self, buffer: &SparseBuffer, ranges: &[Range<usize>]) -> Result<()> {
        let (starts, counts) = split(ranges);
        if starts.is_empty() {
            return Ok(());
        }
        let probe = self.raw.as_mut().ok_or(Error::NullHandle(SPARSE_RELEASE_PROBE_LABEL))?;
        Ok(ffi::sparse_release_probe_add(probe, buffer.native()?, &starts, &counts)?)
    }

    /// Whether unmapping the added ranges would return at least one placement
    /// heap to the OS.
    #[must_use]
    pub fn frees_heap(&self) -> bool {
        self.raw.as_ref().is_some_and(ffi::sparse_release_probe_frees_heap)
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::{SparseBuffer, SparseReleaseProbe, ffi};
    use crate::Result;

    const TEST_BUFFER_BYTES: usize = 8 << 20;

    #[test]
    fn sparse_heaps_bound_cache_limit_and_probe_detects_full_heap_release() -> Result<()> {
        if !SparseBuffer::supported() {
            return Ok(());
        }
        let mut first = SparseBuffer::new(TEST_BUFFER_BYTES)?;
        let mut second = SparseBuffer::new(TEST_BUFFER_BYTES)?;
        let tile = 0..1;
        assert!(!ffi::sparse_cache_limit_bounded());

        first.commit(slice::from_ref(&tile))?;
        second.commit(slice::from_ref(&tile))?;
        assert!(ffi::sparse_cache_limit_bounded());

        let mut partial = SparseReleaseProbe::new();
        partial.add(&first, slice::from_ref(&tile))?;
        assert!(!partial.frees_heap());

        let mut full = SparseReleaseProbe::new();
        full.add(&first, slice::from_ref(&tile))?;
        full.add(&second, slice::from_ref(&tile))?;
        assert!(full.frees_heap());

        first.release(slice::from_ref(&tile))?;
        assert!(ffi::sparse_cache_limit_bounded());
        second.release(slice::from_ref(&tile))?;
        assert!(!ffi::sparse_cache_limit_bounded());
        Ok(())
    }
}
