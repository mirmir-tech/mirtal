use mirtal::{AliasingDispatch, Array, DType, Device, Result, memory::SparseBuffer};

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
fn maps_writes_and_releases_tiles_of_a_sparse_buffer() -> Result<()> {
    if !SparseBuffer::supported() {
        return Ok(());
    }
    let stream = Device::gpu(0).new_stream()?;
    let active = mirtal::memory::stats()?.active;
    let bytes = std::env::var("X_SPARSE_GIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        << 30;
    let mut buffer = SparseBuffer::new(bytes)?;
    assert_eq!(buffer.mapped_bytes(), 0);
    let per_tile = buffer.tile_bytes() / size_of::<f32>();
    let tiles = 100..102;
    buffer.commit(std::slice::from_ref(&tiles))?;
    assert_eq!(buffer.mapped_bytes(), 2 * buffer.tile_bytes());
    assert!(mirtal::memory::stats()?.active >= active + 2 * buffer.tile_bytes());
    assert!(buffer.mapped(100)? && !buffer.mapped(102)?);

    let elements = buffer.tiles() * per_tile;
    let elements = i32::try_from(elements).map_err(|_| mirtal::Error::NullHandle("elements"))?;
    let whole = buffer.array(&[elements], DType::Float32)?;
    let whole = buffer.ready(&whole, &stream)?;
    let (start, stop) = (tiles.start * per_tile, tiles.end * per_tile);
    let target = stream.graph().slice(&whole, &[start], &[stop])?;
    // Values repeat every 4096 elements, so they stay exact in f32 whatever
    // the tile size.
    let values = (0_u16..4096)
        .cycle()
        .take(stop - start)
        .map(|index| f32::from(index) * 0.5)
        .collect::<Vec<_>>();
    let source = Array::from_slice(&values, [stop - start])?;
    let dispatch = AliasingDispatch::new([1]).grid([stop - start, 1, 1]).threadgroup([256, 1, 1]);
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

    buffer.release(std::slice::from_ref(&tiles))?;
    assert_eq!(buffer.mapped_bytes(), 0);
    assert!(mirtal::memory::stats()?.active <= active);
    Ok(())
}
