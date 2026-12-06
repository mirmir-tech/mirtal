use std::{error::Error as StdError, result::Result as StdResult, slice};

use mirtal::{
    AliasingDispatch, Array, DType, Device, Result,
    memory::{self, SparseBuffer},
};

const BUFFER_BYTES: usize = 1 << 30;
const VALUE_PERIOD: u16 = 4096;
const COPY_THREADS: usize = 256;

mirtal::metal_library! {
    fn copy_library {
        name: "mirtal_test_sparse_copy",
        source: file "tests/kernels/copy.metal",
    }
}

/// Tiles mapped in the middle of a large sparse buffer take memory only for
/// themselves, hold what a kernel writes into them in place, and give their
/// memory back when released.
#[test]
fn maps_writes_and_releases_tiles_of_a_sparse_buffer() -> StdResult<(), Box<dyn StdError>> {
    if !SparseBuffer::supported() {
        return Ok(());
    }
    let stream = Device::gpu(0).new_stream()?;
    let active = memory::stats()?.active;
    let mut buffer = SparseBuffer::new(BUFFER_BYTES)?;
    assert_eq!(buffer.mapped_bytes(), 0);
    let per_tile = buffer.tile_bytes() / size_of::<f32>();
    let tiles = 100..102;
    buffer.commit(slice::from_ref(&tiles))?;
    assert_eq!(buffer.mapped_bytes(), 2 * buffer.tile_bytes());
    assert!(memory::stats()?.active >= active + 2 * buffer.tile_bytes());
    assert!(buffer.mapped(100)? && !buffer.mapped(102)?);

    let elements = i32::try_from(buffer.tiles() * per_tile)?;
    let whole = buffer.array(&[elements], DType::Float32)?;
    let whole = buffer.ready(&whole, &stream)?;
    let (start, stop) = (tiles.start * per_tile, tiles.end * per_tile);
    let target = stream.graph().slice(&whole, &[start], &[stop])?;
    // Values repeat every 4096 elements, so they stay exact in f32 whatever
    // the tile size.
    let values = (0_u16..VALUE_PERIOD)
        .cycle()
        .take(stop - start)
        .map(|index| f32::from(index) * 0.5)
        .collect::<Vec<_>>();
    let source = Array::from_slice(&values, [stop - start])?;
    let dispatch = AliasingDispatch::new([1])
        .grid([stop - start, 1, 1])
        .threadgroup([COPY_THREADS, 1, 1]);
    let [written] = copy_library()?.export("copy_f32")?.dispatch_aliasing_array(
        &stream,
        &[&source, &target],
        &dispatch,
    )?;
    assert_eq!(stream.read::<f32>(&written)?, values);
    let reread = stream.graph().slice(&whole, &[start + 7], &[start + 9])?;
    assert_eq!(stream.read::<f32>(&reread)?, vec![3.5, 4.0]);
    drop((written, reread, target, whole, source));
    stream.synchronize()?;

    buffer.release(slice::from_ref(&tiles))?;
    assert_eq!(buffer.mapped_bytes(), 0);
    assert!(memory::stats()?.active <= active);
    Ok(())
}

/// Out-of-range commit requests fail before mutating any earlier valid range.
#[test]
fn invalid_commit_range_leaves_mapping_unchanged() -> Result<()> {
    if !SparseBuffer::supported() {
        return Ok(());
    }
    let mut buffer = SparseBuffer::new(BUFFER_BYTES)?;
    let total = buffer.tiles();
    let result = buffer.commit(&[0..1, total..total + 1]);
    assert!(result.is_err());
    assert_eq!(buffer.mapped_bytes(), 0);
    assert!(!buffer.mapped(0)?);
    Ok(())
}
