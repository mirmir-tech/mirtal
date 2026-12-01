#include "mirtal/bridge/sparse.h"

#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mirtal {
namespace {

constexpr MTLSparsePageSize kPageSize = MTLSparsePageSize64;
constexpr std::int64_t kUnmapped = -1;
constexpr std::uint64_t kWaitMilliseconds = 60'000;

// Bytes of placement heaps every sparse buffer in the process holds.
std::atomic<std::size_t> heap_memory{0};

id<MTLDevice> device() {
  static id<MTLDevice> value = MTLCreateSystemDefaultDevice();
  if (value == nil) throw std::runtime_error("no Metal device");
  return value;
}

std::size_t round_up(std::size_t value, std::size_t step) {
  return (value + step - 1) / step * step;
}

}  // namespace

// One placement heap and the heap tiles not mapped anywhere.
struct SparseHeap {
  id<MTLHeap> heap;
  std::vector<std::uint32_t> free;
  std::size_t tiles;
};

struct SparseState {
  id<MTLBuffer> buffer;
  id<MTL4CommandQueue> queue;
  id<MTLSharedEvent> event;
  std::size_t tile_bytes;
  std::size_t heap_tiles;
  std::mutex mutex;
  // Per buffer tile: heap index << 32 | heap tile, or kUnmapped.
  std::vector<std::int64_t> mapping;
  std::vector<SparseHeap> heaps;
  std::uint64_t committed = 0;
  std::size_t mapped = 0;

  ~SparseState() {
    for (const auto& heap : heaps) {
      if (heap.heap != nil) heap_memory -= heap.tiles * tile_bytes;
    }
  }

  // A free heap tile, adding a heap when every one is full.
  std::pair<std::uint32_t, std::uint32_t> take() {
    for (std::size_t index = 0; index < heaps.size(); ++index) {
      auto& heap = heaps[index];
      if (heap.heap != nil && !heap.free.empty()) {
        auto tile = heap.free.back();
        heap.free.pop_back();
        return {static_cast<std::uint32_t>(index), tile};
      }
    }
    MTLHeapDescriptor* descriptor = [MTLHeapDescriptor new];
    descriptor.type = MTLHeapTypePlacement;
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    descriptor.size = heap_tiles * tile_bytes;
    descriptor.maxCompatiblePlacementSparsePageSize = kPageSize;
    id<MTLHeap> heap = [device() newHeapWithDescriptor:descriptor];
    if (heap == nil) throw std::runtime_error("Metal could not allocate a placement heap");
    heap_memory += heap_tiles * tile_bytes;
    SparseHeap entry{heap, {}, heap_tiles};
    entry.free.reserve(heap_tiles);
    for (std::size_t tile = heap_tiles; tile > 1; --tile) {
      entry.free.push_back(static_cast<std::uint32_t>(tile - 1));
    }
    auto slot = std::find_if(heaps.begin(), heaps.end(), [](const SparseHeap& h) { return h.heap == nil; });
    auto index = static_cast<std::uint32_t>(slot - heaps.begin());
    if (slot == heaps.end()) {
      heaps.push_back(std::move(entry));
    } else {
      *slot = std::move(entry);
    }
    return {index, 0};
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
    if (value_ == 0) return;
    auto& encoder = mx::metal::get_command_encoder(stream());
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
  return [device() sparseTileSizeInBytesForSparsePageSize:kPageSize];
}

std::unique_ptr<SparseBuffer> new_sparse_buffer(std::size_t bytes, std::size_t heap_bytes) {
  if (!sparse_buffers_supported()) {
    throw std::runtime_error("this device does not support placement sparse buffers");
  }
  auto state = std::make_shared<SparseState>();
  state->tile_bytes = sparse_tile_bytes();
  auto length = round_up(std::max<std::size_t>(bytes, 1), state->tile_bytes);
  state->heap_tiles = std::max<std::size_t>(round_up(heap_bytes, state->tile_bytes) / state->tile_bytes, 1);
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

std::shared_ptr<Array> sparse_buffer_array(
    const SparseBuffer& buffer,
    rust::Slice<const std::int32_t> shape,
    DType dtype) {
  mx::Shape dims(shape.begin(), shape.end());
  auto type = native_dtype(dtype);
  std::size_t elements = 1;
  for (auto dim : dims) {
    if (dim < 0) throw std::runtime_error("sparse array shape is negative");
    elements *= static_cast<std::size_t>(dim);
  }
  if (elements * type.size() > buffer.state->buffer.length) {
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
  if (starts.size() != counts.size()) throw std::runtime_error("sparse ranges differ in length");
  auto& state = *buffer.state;
  std::lock_guard lock(state.mutex);
  std::vector<Run> runs;
  for (std::size_t range = 0; range < starts.size(); ++range) {
    check_range(state, starts[range], counts[range]);
    for (auto tile = starts[range]; tile < starts[range] + counts[range]; ++tile) {
      if (state.mapping[tile] != kUnmapped) continue;
      auto [heap, heap_tile] = state.take();
      state.mapping[tile] = static_cast<std::int64_t>(heap) << 32 | heap_tile;
      ++state.mapped;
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
  for (std::size_t heap = 0; heap < state.heaps.size(); ++heap) {
    std::vector<MTL4UpdateSparseBufferMappingOperation> operations;
    for (const auto& run : runs) {
      if (run.heap != heap) continue;
      operations.push_back({MTLSparseTextureMappingModeMap,
                            NSMakeRange(run.buffer_tile, run.count), run.heap_tile});
    }
    if (operations.empty()) continue;
    [state.queue updateBufferMappings:state.buffer
                                 heap:state.heaps[heap].heap
                           operations:operations.data()
                                count:operations.size()];
  }
  [state.queue signalEvent:state.event value:++state.committed];
}

void sparse_buffer_release(
    SparseBuffer& buffer,
    rust::Slice<const std::size_t> starts,
    rust::Slice<const std::size_t> counts) {
  if (starts.size() != counts.size()) throw std::runtime_error("sparse ranges differ in length");
  auto& state = *buffer.state;
  std::lock_guard lock(state.mutex);
  std::vector<MTL4UpdateSparseBufferMappingOperation> operations;
  std::vector<std::int64_t> freed;
  for (std::size_t range = 0; range < starts.size(); ++range) {
    check_range(state, starts[range], counts[range]);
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
  for (auto entry : freed) {
    auto& heap = state.heaps[static_cast<std::size_t>(entry >> 32)];
    heap.free.push_back(static_cast<std::uint32_t>(entry & 0xffffffff));
    if (heap.free.size() == heap.tiles) {
      heap_memory -= heap.tiles * state.tile_bytes;
      heap = SparseHeap{nil, {}, 0};
    }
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

std::size_t sparse_buffer_heap_bytes(const SparseBuffer& buffer) noexcept {
  std::lock_guard lock(buffer.state->mutex);
  std::size_t tiles = 0;
  for (const auto& heap : buffer.state->heaps) tiles += heap.heap == nil ? 0 : heap.tiles;
  return tiles * buffer.state->tile_bytes;
}

std::size_t sparse_heap_memory() noexcept {
  return heap_memory.load();
}

std::size_t sparse_buffer_tiles(const SparseBuffer& buffer) noexcept {
  return buffer.state->mapping.size();
}

}  // namespace mirtal
