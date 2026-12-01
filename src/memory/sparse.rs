//! Metal placement sparse buffers: a fixed range of GPU address space whose
//! memory is mapped tile by tile. Arrays over the buffer never move, so a
//! store can grow into it and give memory back without copying.

use std::ops::Range;

use mirtal_sys::sparse::ffi;

use crate::{Array, DType, Result, Stream};

/// A placement sparse buffer with the heaps its mapped tiles come from.
pub struct SparseBuffer {
    raw: cxx::UniquePtr<ffi::SparseBuffer>,
    tile_bytes: usize,
}

impl std::fmt::Debug for SparseBuffer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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

    /// Reserves `bytes` of address space, rounded up to whole tiles, mapping
    /// memory from heaps of `heap_bytes` each.
    pub fn new(bytes: usize, heap_bytes: usize) -> Result<Self> {
        Ok(Self {
            raw: ffi::new_sparse_buffer(bytes, heap_bytes)?,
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
            "sparse buffer",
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
            "sparse buffer ready",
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

    /// Bytes of heaps held, mapped or free.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.raw.as_ref().map_or(0, ffi::sparse_buffer_heap_bytes)
    }

    fn native(&self) -> Result<&ffi::SparseBuffer> {
        self.raw.as_ref().ok_or(crate::Error::NullHandle("sparse buffer"))
    }

    fn native_mut(&mut self) -> Result<std::pin::Pin<&mut ffi::SparseBuffer>> {
        self.raw.as_mut().ok_or(crate::Error::NullHandle("sparse buffer"))
    }
}

fn split(ranges: &[Range<usize>]) -> (Vec<usize>, Vec<usize>) {
    ranges
        .iter()
        .filter(|range| !range.is_empty())
        .map(|range| (range.start, range.len()))
        .unzip()
}
