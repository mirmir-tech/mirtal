#include "mirtal/bridge/sparse.h"

#include "mirtal/bridge.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mirtal {
namespace {

// 256 KiB tiles: with 64 KiB ones the GPU read K/V scattered over placement
// heaps measurably slower (Qwen3-8B Q4_K_M, 16k tokens, five requests: prefill
// 19% below arrays MLX allocated); 256 KiB ones match them.
constexpr MTLSparsePageSize kPageSize = MTLSparsePageSize256;
constexpr std::int64_t kUnmapped = -1;
constexpr std::uint64_t kWaitMilliseconds = 60'000;

// Bytes of placement heaps every sparse buffer in the process holds.
std::atomic<std::size_t> heap_memory{0};

// MLX's memory limit assumes every byte is its own: a heap taken for sparse
// buffers lowers it by at most its size, returning the exact delta so freeing
// the heap restores the same amount without drifting upward.
std::size_t charge_limit_take(std::size_t bytes) {
  auto limit = mx::get_memory_limit();
  auto delta = std::min(limit, bytes);
  mx::set_memory_limit(limit - delta);
  return delta;
}

void charge_limit_give(std::size_t delta) {
  mx::set_memory_limit(mx::get_memory_limit() + delta);
}


id<MTLDevice> device() {
  static id<MTLDevice> value = MTLCreateSystemDefaultDevice();
  if (value == nil) throw std::runtime_error("no Metal device");
  return value;
}

std::size_t round_up(std::size_t value, std::size_t step) {
  if (step == 0 || value > std::numeric_limits<std::size_t>::max() - (step - 1)) {
    throw std::runtime_error("sparse buffer size overflows size_t");
  }
  return (value + step - 1) / step * step;
}

}  // namespace

namespace {

// Bytes of each placement heap the shared pool allocates.
constexpr std::size_t kHeapBytes = 64 << 20;
// While placement sparse heaps exist, bound MLX's allocator cache to this
// fraction of recommended working-set memory so MLX returns freed buffers to
// the OS promptly instead of competing with sparse heaps.
constexpr std::size_t kSparseCacheDivisor = 16;

// One placement heap and its tiles not mapped anywhere.
struct SparseHeap {
  id<MTLHeap> heap;
  std::vector<std::uint32_t> free;
  std::size_t tiles;
  std::size_t charged_limit;
};

// Placement heaps every sparse buffer in the process maps tiles from, so a
// partly used heap is shared instead of held per buffer.
class HeapPool {
 public:
  // A free heap tile, adding a heap when every one is full.
  std::pair<std::uint32_t, std::uint32_t> take(std::size_t tile_bytes) {
    @autoreleasepool {
      std::lock_guard lock(mutex_);
      for (std::size_t index = 0; index < heaps_.size(); ++index) {
        auto& heap = heaps_[index];
        if (heap.heap != nil && !heap.free.empty()) {
          auto tile = heap.free.back();
          heap.free.pop_back();
          return {static_cast<std::uint32_t>(index), tile};
        }
      }
      auto tiles = std::max<std::size_t>(1, kHeapBytes / tile_bytes);
      auto bytes = tiles * tile_bytes;
      MTLHeapDescriptor* descriptor = [MTLHeapDescriptor new];
      descriptor.type = MTLHeapTypePlacement;
      descriptor.storageMode = MTLStorageModePrivate;
      descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      descriptor.size = bytes;
      descriptor.maxCompatiblePlacementSparsePageSize = kPageSize;
      id<MTLHeap> heap = [device() newHeapWithDescriptor:descriptor];
      if (heap == nil) throw std::runtime_error("Metal could not allocate a placement heap");
      heap_memory += bytes;
      auto charged = charge_limit_take(bytes);
      SparseHeap entry{heap, {}, tiles, charged};
      entry.free.reserve(tiles);
      for (std::size_t tile = tiles; tile > 1; --tile) {
        entry.free.push_back(static_cast<std::uint32_t>(tile - 1));
      }
      auto slot = std::find_if(
          heaps_.begin(), heaps_.end(), [](const SparseHeap& heap) { return heap.heap == nil; });
      auto index = static_cast<std::uint32_t>(slot - heaps_.begin());
      if (slot == heaps_.end()) {
        heaps_.push_back(std::move(entry));
      } else {
        *slot = std::move(entry);
      }
      if (++active_heaps_ == 1) {
        tighten_cache_limit();
      }
      return {index, 0};
    }
  }

  // Returns tiles (heap index << 32 | heap tile) no buffer maps any longer,
  // releasing heaps left with no mapped tile.
  void give(const std::vector<std::int64_t>& tiles, std::size_t tile_bytes) {
    @autoreleasepool {
      std::lock_guard lock(mutex_);
      for (auto entry : tiles) {
        auto encoded = static_cast<std::uint64_t>(entry);
        auto& heap = heaps_.at(static_cast<std::size_t>(encoded >> 32));
        heap.free.push_back(static_cast<std::uint32_t>(encoded & 0xffffffffU));
        if (heap.free.size() == heap.tiles) {
          heap_memory -= heap.tiles * tile_bytes;
          charge_limit_give(heap.charged_limit);
          heap = SparseHeap{nil, {}, 0, 0};
          if (active_heaps_ > 0 && --active_heaps_ == 0) {
            restore_cache_limit();
          }
        }
      }
    }
  }

  // Whether returning `counts[heap]` tiles per heap would empty at least one
  // active placement heap.
  bool would_release_heap(const std::unordered_map<std::uint32_t, std::size_t>& counts) {
    std::lock_guard lock(mutex_);
    for (const auto& [index, count] : counts) {
      if (count == 0 || index >= heaps_.size()) continue;
      const auto& heap = heaps_[index];
      if (heap.heap != nil && heap.free.size() + count >= heap.tiles) {
        return true;
      }
    }
    return false;
  }

  bool cache_limit_bounded() {
    std::lock_guard lock(mutex_);
    return saved_cache_limit_.has_value();
  }

  id<MTLHeap> heap(std::uint32_t index) {
    std::lock_guard lock(mutex_);
    return heaps_.at(index).heap;
  }

 private:
  void tighten_cache_limit() {
    auto recommended = recommended_memory();
    if (recommended == 0) return;
    auto bound = recommended / kSparseCacheDivisor;
    auto previous = mx::set_cache_limit(bound);
    if (previous < bound) {
      mx::set_cache_limit(previous);
    }
    saved_cache_limit_ = previous;
  }

  void restore_cache_limit() {
    if (!saved_cache_limit_.has_value()) return;
    mx::set_cache_limit(*saved_cache_limit_);
    saved_cache_limit_.reset();
  }

  std::mutex mutex_;
  std::vector<SparseHeap> heaps_;
  std::size_t active_heaps_ = 0;
  std::optional<std::size_t> saved_cache_limit_;
};

HeapPool& pool() {
  static HeapPool value;
  return value;
}

}  // namespace

struct SparseState {
  id<MTLBuffer> buffer;
  id<MTL4CommandQueue> queue;
  id<MTLSharedEvent> event;
  std::size_t tile_bytes;
  std::mutex mutex;
  // Per buffer tile: heap index << 32 | heap tile, or kUnmapped.
  std::vector<std::int64_t> mapping;
  std::uint64_t committed = 0;
  std::size_t mapped = 0;

  // Wait for any queued mappings, release the sparse buffer before its heaps,
  // and return mapped tiles to the shared pool.
  ~SparseState() {
    @autoreleasepool {
      if (committed > 0 && event != nil) {
        [event waitUntilSignaledValue:committed timeoutMS:kWaitMilliseconds];
      }
      buffer = nil;
      queue = nil;
      event = nil;
      std::vector<std::int64_t> tiles;
      for (auto entry : mapping) {
        if (entry != kUnmapped) tiles.push_back(entry);
      }
      if (tiles.empty()) return;
      try {
        pool().give(tiles, tile_bytes);
      } catch (...) {
        // A destructor must not throw; the heaps stay held until exit.
      }
    }
  }
};

namespace {

// Consecutive buffer tiles mapped to consecutive tiles of one heap.
struct Run {
  std::uint32_t heap;
  std::size_t buffer_tile;
  std::size_t heap_tile;
  std::size_t count;
};

void check_range(const SparseState& state, std::size_t start, std::size_t count) {
  if (start > state.mapping.size() || count > state.mapping.size() - start) {
    throw std::runtime_error("sparse tile range exceeds the buffer");
  }
}

void signal_and_wait(SparseState& state) {
  auto value = ++state.committed;
  [state.queue signalEvent:state.event value:value];
  if (![state.event waitUntilSignaledValue:value timeoutMS:kWaitMilliseconds]) {
    throw std::runtime_error("sparse tile unmapping did not complete");
  }
}

class SparseReady final : public mx::Primitive {
 public:
  SparseReady(mx::Stream stream, id<MTLSharedEvent> event, std::uint64_t value)
      : Primitive(stream), event_(event), value_(value) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("sparse buffers require a GPU stream");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    outputs[0].copy_shared_buffer(inputs[0]);
    auto& encoder = mx::metal::get_command_encoder(stream());
    if (value_ == 0) return;
    encoder.end_encoding();
    id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)encoder.get_command_buffer();
    [buffer encodeWaitForEvent:event_ value:value_];
  }

  const char* name() const override { return "SparseReady"; }

 private:
  id<MTLSharedEvent> event_;
  std::uint64_t value_;
};

}  // namespace

bool sparse_buffers_supported() noexcept {
  @autoreleasepool {
    id<MTLDevice> value = MTLCreateSystemDefaultDevice();
    if (value == nil) return false;
    if (@available(macOS 26.4, *)) return value.supportsPlacementSparse;
    return false;
  }
}

std::size_t sparse_tile_bytes() {
  @autoreleasepool {
    return [device() sparseTileSizeInBytesForSparsePageSize:kPageSize];
  }
}

std::unique_ptr<SparseBuffer> new_sparse_buffer(std::size_t bytes) {
  @autoreleasepool {
    if (!sparse_buffers_supported()) {
      throw std::runtime_error("this device does not support placement sparse buffers");
    }
    auto state = std::make_shared<SparseState>();
    state->tile_bytes = sparse_tile_bytes();
    auto length = round_up(std::max<std::size_t>(bytes, 1), state->tile_bytes);
    state->buffer = [device() newBufferWithLength:length
                                          options:MTLResourceStorageModePrivate |
                                                  MTLResourceHazardTrackingModeUntracked
                          placementSparsePageSize:kPageSize];
    if (state->buffer == nil) throw std::runtime_error("Metal could not reserve a sparse buffer");
    state->queue = [device() newMTL4CommandQueue];
    state->event = [device() newSharedEvent];
    if (state->queue == nil || state->event == nil) {
      throw std::runtime_error("Metal could not create the sparse mapping queue");
    }
    state->mapping.assign(length / state->tile_bytes, kUnmapped);
    return std::make_unique<SparseBuffer>(SparseBuffer{std::move(state)});
  }
}

std::shared_ptr<Array> sparse_buffer_array(
    const SparseBuffer& buffer,
    rust::Slice<const std::int32_t> shape,
    DType dtype) {
  mx::Shape dims(shape.begin(), shape.end());
  auto type = native_dtype(dtype);
  std::size_t elements = 1;
  for (auto dim : dims) {
    if (dim < 0) throw std::runtime_error("sparse array shape is negative");
    auto count = static_cast<std::size_t>(dim);
    if (count > 0 && elements > std::numeric_limits<std::size_t>::max() / count) {
      throw std::runtime_error("sparse array shape overflows size_t");
    }
    elements *= count;
  }
  auto max_elements = buffer.state->buffer.length / type.size();
  if (elements > max_elements) {
    throw std::runtime_error("sparse array exceeds its buffer");
  }
  auto keep = buffer.state;
  mx::allocator::Data data(
      mx::allocator::Buffer((__bridge void*)buffer.state->buffer),
      [keep](mx::allocator::Buffer) mutable { keep.reset(); });
  return std::make_shared<Array>(mx::array(std::move(data), std::move(dims), type));
}

void sparse_buffer_commit(
    SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts) {
  @autoreleasepool {
    if (starts.size() != counts.size()) throw std::runtime_error("sparse ranges differ in length");
    auto& state = *buffer.state;
    std::lock_guard lock(state.mutex);
    for (std::size_t range = 0; range < starts.size(); ++range) {
      check_range(state, starts[range], counts[range]);
    }
    std::vector<Run> runs;
    std::vector<std::pair<std::size_t, std::int64_t>> staged;
    try {
      for (std::size_t range = 0; range < starts.size(); ++range) {
        for (auto tile = starts[range]; tile < starts[range] + counts[range]; ++tile) {
          if (state.mapping[tile] != kUnmapped) continue;
          auto [heap, heap_tile] = pool().take(state.tile_bytes);
          auto encoded = static_cast<std::int64_t>(static_cast<std::uint64_t>(heap) << 32 | heap_tile);
          state.mapping[tile] = encoded;
          ++state.mapped;
          staged.emplace_back(tile, encoded);
          if (!runs.empty() && runs.back().heap == heap &&
              runs.back().buffer_tile + runs.back().count == tile &&
              runs.back().heap_tile + runs.back().count == heap_tile) {
            ++runs.back().count;
          } else {
            runs.push_back({heap, tile, heap_tile, 1});
          }
        }
      }
      if (runs.empty()) return;
      std::vector<std::uint32_t> heaps;
      for (const auto& run : runs) heaps.push_back(run.heap);
      std::sort(heaps.begin(), heaps.end());
      heaps.erase(std::unique(heaps.begin(), heaps.end()), heaps.end());
      // Pre-build every per-heap batch before submitting any Metal update so
      // an allocation failure cannot leave earlier heaps mapped while rolling
      // back their tiles to the shared pool.
      std::vector<std::pair<id<MTLHeap>, std::vector<MTL4UpdateSparseBufferMappingOperation>>>
          batches;
      batches.reserve(heaps.size());
      for (auto heap : heaps) {
        std::vector<MTL4UpdateSparseBufferMappingOperation> operations;
        for (const auto& run : runs) {
          if (run.heap != heap) continue;
          operations.push_back({MTLSparseTextureMappingModeMap,
                                NSMakeRange(run.buffer_tile, run.count), run.heap_tile});
        }
        batches.emplace_back(pool().heap(heap), std::move(operations));
      }
      for (const auto& [heap, operations] : batches) {
        [state.queue updateBufferMappings:state.buffer
                                     heap:heap
                               operations:operations.data()
                                    count:operations.size()];
      }
      [state.queue signalEvent:state.event value:++state.committed];
    } catch (...) {
      std::vector<std::int64_t> rollback;
      rollback.reserve(staged.size());
      for (const auto& [tile, encoded] : staged) {
        state.mapping[tile] = kUnmapped;
        --state.mapped;
        rollback.push_back(encoded);
      }
      if (!rollback.empty()) pool().give(rollback, state.tile_bytes);
      throw;
    }
  }
}

void sparse_buffer_release(
    SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts) {
  @autoreleasepool {
    if (starts.size() != counts.size()) throw std::runtime_error("sparse ranges differ in length");
    auto& state = *buffer.state;
    std::lock_guard lock(state.mutex);
    for (std::size_t range = 0; range < starts.size(); ++range) {
      check_range(state, starts[range], counts[range]);
    }
    std::vector<MTL4UpdateSparseBufferMappingOperation> operations;
    std::vector<std::int64_t> freed;
    for (std::size_t range = 0; range < starts.size(); ++range) {
      for (auto tile = starts[range]; tile < starts[range] + counts[range]; ++tile) {
        if (state.mapping[tile] == kUnmapped) continue;
        freed.push_back(state.mapping[tile]);
        state.mapping[tile] = kUnmapped;
        --state.mapped;
        if (!operations.empty() &&
            operations.back().bufferRange.location + operations.back().bufferRange.length == tile) {
          ++operations.back().bufferRange.length;
        } else {
          operations.push_back({MTLSparseTextureMappingModeUnmap, NSMakeRange(tile, 1), 0});
        }
      }
    }
    if (operations.empty()) return;
    [state.queue updateBufferMappings:state.buffer
                                 heap:nil
                           operations:operations.data()
                                count:operations.size()];
    signal_and_wait(state);
    pool().give(freed, state.tile_bytes);
  }
}

std::shared_ptr<Array> sparse_buffer_ready(
    const SparseBuffer& buffer,
    const Array& array,
    const Stream& stream) {
  std::uint64_t value;
  {
    std::lock_guard lock(buffer.state->mutex);
    value = buffer.state->committed;
  }
  auto primitive = std::make_shared<SparseReady>(stream.value, buffer.state->event, value);
  auto outputs = mx::array::make_arrays(
      {array.value.shape()}, {array.value.dtype()}, std::move(primitive), {array.value});
  return std::make_shared<Array>(std::move(outputs.front()));
}

bool sparse_buffer_mapped(const SparseBuffer& buffer, std::size_t tile) {
  std::lock_guard lock(buffer.state->mutex);
  if (tile >= buffer.state->mapping.size()) throw std::runtime_error("sparse tile is out of range");
  return buffer.state->mapping[tile] != kUnmapped;
}

std::size_t sparse_buffer_mapped_bytes(const SparseBuffer& buffer) noexcept {
  std::lock_guard lock(buffer.state->mutex);
  return buffer.state->mapped * buffer.state->tile_bytes;
}

std::size_t sparse_heap_memory() noexcept {
  return heap_memory.load();
}

std::size_t sparse_buffer_tiles(const SparseBuffer& buffer) noexcept {
  return buffer.state->mapping.size();
}

std::unique_ptr<SparseReleaseProbe> new_sparse_release_probe() {
  return std::make_unique<SparseReleaseProbe>();
}

void sparse_release_probe_add(
    SparseReleaseProbe& probe,
    const SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts) {
  if (starts.size() != counts.size()) throw std::runtime_error("sparse ranges differ in length");
  auto& state = *buffer.state;
  std::lock_guard lock(state.mutex);
  for (std::size_t range = 0; range < starts.size(); ++range) {
    check_range(state, starts[range], counts[range]);
  }
  for (std::size_t range = 0; range < starts.size(); ++range) {
    for (auto tile = starts[range]; tile < starts[range] + counts[range]; ++tile) {
      auto entry = state.mapping[tile];
      if (entry == kUnmapped) continue;
      auto heap = static_cast<std::uint32_t>(static_cast<std::uint64_t>(entry) >> 32);
      ++probe.counts[heap];
    }
  }
}

bool sparse_release_probe_frees_heap(const SparseReleaseProbe& probe) noexcept {
  return pool().would_release_heap(probe.counts);
}

bool sparse_cache_limit_bounded() noexcept {
  return pool().cache_limit_bounded();
}

}  // namespace mirtal
