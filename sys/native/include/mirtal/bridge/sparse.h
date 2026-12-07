#pragma once

#include "mirtal/bridge/dtype.h"
#include "mirtal/native.h"
#include "rust/cxx.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace mirtal {

// A Metal placement sparse buffer: its whole length is virtual address space,
// and memory comes tile by tile from placement heaps the process shares. The
// buffer never moves, so arrays over it stay valid while tiles are mapped
// and unmapped.
struct SparseState;
struct SparseBuffer {
  std::shared_ptr<SparseState> state;
};

// Whether this device and OS support placement sparse buffers.
bool sparse_buffers_supported() noexcept;

// The bytes one sparse tile maps.
std::size_t sparse_tile_bytes();

// A sparse buffer of `bytes` (rounded up to whole tiles) taking memory from
// placement heaps the process shares.
std::unique_ptr<SparseBuffer> new_sparse_buffer(std::size_t bytes);

// The buffer's whole length as an array of `shape` and `dtype`, without a
// copy. The array keeps the buffer alive.
std::shared_ptr<Array> sparse_buffer_array(
    const SparseBuffer& buffer,
    rust::Slice<const std::int32_t> shape,
    DType dtype);

// Maps tiles `[starts[i], starts[i] + counts[i])` that are not mapped yet.
// Mapping is queued at once; work reading the tiles must follow
// `sparse_buffer_ready` on the array over the buffer.
void sparse_buffer_commit(
    SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts);

// Unmaps tiles in the ranges and returns them to their heaps, waiting until
// the unmapping completes. No work using those tiles may be in flight.
void sparse_buffer_release(
    SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts);

// `array` (over the buffer) after every mapping committed so far: the GPU
// waits for those mappings before work that depends on the result.
std::shared_ptr<Array> sparse_buffer_ready(
    const SparseBuffer& buffer,
    const Array& array,
    const Stream& stream);

// Whether tile `tile` is mapped.
bool sparse_buffer_mapped(const SparseBuffer& buffer, std::size_t tile);

// Bytes of tiles currently mapped.
std::size_t sparse_buffer_mapped_bytes(const SparseBuffer& buffer) noexcept;

// Bytes of the placement heaps sparse buffers share, mapped or free.
std::size_t sparse_heap_memory() noexcept;

// The buffer's length in tiles.
std::size_t sparse_buffer_tiles(const SparseBuffer& buffer) noexcept;

// Accumulates candidate tile releases across sparse buffers to test whether
// unmapping them would empty at least one shared placement heap.
struct SparseReleaseProbe {
  std::unordered_map<std::uint32_t, std::size_t> counts;
};
std::unique_ptr<SparseReleaseProbe> new_sparse_release_probe();
void sparse_release_probe_add(
    SparseReleaseProbe& probe,
    const SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts);
bool sparse_release_probe_frees_heap(const SparseReleaseProbe& probe) noexcept;
bool sparse_cache_limit_bounded() noexcept;

}  // namespace mirtal
