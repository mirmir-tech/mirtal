#[allow(let_underscore_drop, clippy::must_use_candidate, clippy::panic)]
#[cxx::bridge(namespace = "mirtal")]
pub mod ffi {
    unsafe extern "C++" {
        include!("mirtal/bridge/sparse.h");

        type Array = crate::ffi::Array;
        type DType = crate::ffi::DType;
        type Stream = crate::ffi::Stream;
        type SparseBuffer;

        fn sparse_buffers_supported() -> bool;
        fn sparse_tile_bytes() -> Result<usize>;
        fn new_sparse_buffer(bytes: usize, heap_bytes: usize) -> Result<UniquePtr<SparseBuffer>>;
        fn sparse_buffer_array(
            buffer: &SparseBuffer,
            shape: &[i32],
            dtype: DType,
        ) -> Result<SharedPtr<Array>>;
        fn sparse_buffer_commit(
            buffer: Pin<&mut SparseBuffer>,
            starts: &[usize],
            counts: &[usize],
        ) -> Result<()>;
        fn sparse_buffer_release(
            buffer: Pin<&mut SparseBuffer>,
            starts: &[usize],
            counts: &[usize],
        ) -> Result<()>;
        fn sparse_buffer_ready(
            buffer: &SparseBuffer,
            array: &Array,
            stream: &Stream,
        ) -> Result<SharedPtr<Array>>;
        fn sparse_buffer_mapped(buffer: &SparseBuffer, tile: usize) -> Result<bool>;
        fn sparse_buffer_mapped_bytes(buffer: &SparseBuffer) -> usize;
        fn sparse_buffer_heap_bytes(buffer: &SparseBuffer) -> usize;
        fn sparse_buffer_tiles(buffer: &SparseBuffer) -> usize;
        fn sparse_heap_memory() -> usize;
    }
}

// SAFETY: the native state is behind a mutex, and its Metal objects are
// thread-safe; a buffer is only mutated through `Pin<&mut>`.
#[allow(clippy::non_send_fields_in_send_ty)]
unsafe impl Send for ffi::SparseBuffer {}
// SAFETY: shared access only reads under the native mutex.
unsafe impl Sync for ffi::SparseBuffer {}
