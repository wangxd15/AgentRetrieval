#define NAPI_VERSION 8
#include <node_api.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr char kMagic[8] = {'A', 'R', 'S', 'P', 'I', 'N', 'V', '1'};
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kHeaderSize = 64;
constexpr int32_t kMaxTopK = 100000;

inline uint64_t align8(uint64_t offset) {
  return (offset + 7ULL) & ~7ULL;
}

template <typename T>
inline T read_le(const uint8_t* ptr) {
  T val{};
  std::memcpy(&val, ptr, sizeof(T));
  return val;
}

struct MappedIndex {
  void* map_base = MAP_FAILED;
  size_t map_size = 0;
  std::atomic<bool> closed{false};

  int32_t block_size = 128;
  int32_t num_docs = 0;
  int32_t vocab_size = 0;
  uint64_t total_nnz = 0;
  uint64_t total_blocks = 0;
  uint32_t flags = 0;

  const int64_t* indptr = nullptr;
  const int64_t* block_ptr = nullptr;
  const int32_t* doc_ids = nullptr;
  const float* weights = nullptr;
  const int32_t* block_max_doc = nullptr;
  const float* block_max_weight = nullptr;

  ~MappedIndex() {
    if (map_base != MAP_FAILED && map_size > 0) {
      ::munmap(map_base, map_size);
      map_base = MAP_FAILED;
      map_size = 0;
    }
  }
};

struct HandleWrapper {
  std::shared_ptr<MappedIndex> index;
};

struct TermCursor {
  double qw;
  double term_ub;
  int64_t cur_pos;
  int64_t list_start;
  int64_t list_end;
  int64_t cur_block;
  int64_t block_start;
  int64_t block_end;
  int32_t cur_doc;
};

struct HeapHit {
  double score;
  int32_t doc_id;
};

inline bool is_better(const HeapHit& a, const HeapHit& b) {
  if (a.score != b.score) return a.score > b.score;
  return a.doc_id < b.doc_id;
}

inline void seek_ge(
    TermCursor& c,
    int32_t target,
    int32_t block_size,
    const int32_t* doc_ids,
    const int32_t* block_max_doc) {
  if (c.cur_pos >= c.list_end || c.cur_doc >= target) {
    return;
  }
  int64_t b = c.cur_block;
  while (b < c.block_end && block_max_doc[b] < target) {
    ++b;
  }
  if (b >= c.block_end) {
    c.cur_block = c.block_end;
    c.cur_pos = c.list_end;
    c.cur_doc = std::numeric_limits<int32_t>::max();
    return;
  }
  c.cur_block = b;
  const int64_t blk_lo =
      std::max(c.cur_pos, c.list_start + (b - c.block_start) * static_cast<int64_t>(block_size));
  const int64_t blk_hi =
      std::min(c.list_end, c.list_start + (b - c.block_start + 1) * static_cast<int64_t>(block_size));
  const int32_t* it = std::lower_bound(doc_ids + blk_lo, doc_ids + blk_hi, target);
  c.cur_pos = it - doc_ids;
  c.cur_doc = (c.cur_pos < blk_hi) ? doc_ids[c.cur_pos] : std::numeric_limits<int32_t>::max();
}

inline void step_one(TermCursor& c, int32_t block_size, const int32_t* doc_ids) {
  ++c.cur_pos;
  if (c.cur_pos >= c.list_end) {
    c.cur_doc = std::numeric_limits<int32_t>::max();
    c.cur_block = c.block_end;
    return;
  }
  c.cur_doc = doc_ids[c.cur_pos];
  c.cur_block = c.block_start + (c.cur_pos - c.list_start) / static_cast<int64_t>(block_size);
}

int32_t bmw_query_exact(
    const MappedIndex& idx,
    int32_t q_len,
    const int32_t* q_terms,
    const float* q_weights,
    int32_t topk,
    int32_t n_allowed,
    const int32_t* allowed_ords,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_scores) {
  const int32_t num_docs = idx.num_docs;
  const int32_t vocab_size = idx.vocab_size;
  const int32_t block_size = idx.block_size;

  if (topk <= 0 || q_len <= 0 || num_docs <= 0 || idx.total_nnz == 0) {
    return 0;
  }

  std::vector<TermCursor> cursors;
  cursors.reserve(static_cast<size_t>(q_len));

  const bool has_filter = (n_allowed > 0 && allowed_ords != nullptr);
  const int32_t min_allowed = has_filter ? allowed_ords[0] : 0;
  const int32_t max_allowed = has_filter ? allowed_ords[n_allowed - 1] : (num_docs - 1);

  for (int32_t i = 0; i < q_len; ++i) {
    const int32_t tid = q_terms[i];
    const double qw = static_cast<double>(q_weights[i]);
    if (tid < 0 || tid >= vocab_size || qw <= 0.0) {
      continue;
    }
    const int64_t start = idx.indptr[tid];
    const int64_t end = idx.indptr[tid + 1];
    if (start >= end) {
      continue;
    }
    const int64_t b_start = idx.block_ptr[tid];
    const int64_t b_end = idx.block_ptr[tid + 1];
    float max_bw = 0.0f;
    for (int64_t b = b_start; b < b_end; ++b) {
      if (idx.block_max_weight[b] > max_bw) {
        max_bw = idx.block_max_weight[b];
      }
    }
    TermCursor cur{};
    cur.qw = qw;
    cur.term_ub = qw * static_cast<double>(max_bw);
    cur.cur_pos = start;
    cur.list_start = start;
    cur.list_end = end;
    cur.cur_block = b_start;
    cur.block_start = b_start;
    cur.block_end = b_end;
    cur.cur_doc = idx.doc_ids[start];
    if (has_filter && cur.cur_doc < min_allowed) {
      seek_ge(cur, min_allowed, block_size, idx.doc_ids, idx.block_max_doc);
    }
    if (cur.cur_pos < cur.list_end && cur.cur_doc <= max_allowed) {
      cursors.push_back(cur);
    }
  }

  const int32_t active_n = static_cast<int32_t>(cursors.size());
  if (active_n == 0) {
    return 0;
  }

  // Fast path 1: small explicit candidate subsets (n_allowed <= 256)
  // Monotonic seek_ge over sorted allowed_ords via block_max_doc skips.
  if (has_filter && n_allowed <= 256) {
    std::vector<double> allowed_scores(static_cast<size_t>(n_allowed), 0.0);
    for (int32_t ci = 0; ci < active_n; ++ci) {
      TermCursor& c = cursors[ci];
      for (int32_t ai = 0; ai < n_allowed; ++ai) {
        const int32_t target = allowed_ords[ai];
        if (c.cur_doc < target) {
          seek_ge(c, target, block_size, idx.doc_ids, idx.block_max_doc);
        }
        if (c.cur_pos >= c.list_end) {
          break;
        }
        if (c.cur_doc == target) {
          allowed_scores[ai] += c.qw * static_cast<double>(idx.weights[c.cur_pos]);
          step_one(c, block_size, idx.doc_ids);
        }
      }
    }
    std::vector<HeapHit> hits;
    hits.reserve(static_cast<size_t>(n_allowed));
    for (int32_t ai = 0; ai < n_allowed; ++ai) {
      if (allowed_scores[ai] > 0.0) {
        hits.push_back({allowed_scores[ai], allowed_ords[ai]});
      }
    }
    const int32_t out_n = std::min<int32_t>(topk, static_cast<int32_t>(hits.size()));
    if (out_n <= 0) {
      return 0;
    }
    if (static_cast<int32_t>(hits.size()) > out_n) {
      std::nth_element(hits.begin(), hits.begin() + out_n, hits.end(), is_better);
    }
    std::sort(hits.begin(), hits.begin() + out_n, is_better);
    out_ids.resize(static_cast<size_t>(out_n));
    out_scores.resize(static_cast<size_t>(out_n));
    for (int32_t i = 0; i < out_n; ++i) {
      out_ids[i] = hits[i].doc_id;
      out_scores[i] = static_cast<float>(hits[i].score);
    }
    return out_n;
  }

  // General path: branch-free sequential TAAT over L3-resident thread_local accumulator.
  thread_local std::vector<float> tl_scores;
  if (static_cast<int32_t>(tl_scores.size()) < num_docs) {
    tl_scores.resize(static_cast<size_t>(num_docs), 0.0f);
  }
  float* scores_buf = tl_scores.data();
  std::memset(scores_buf, 0, static_cast<size_t>(num_docs) * sizeof(float));

  const int32_t* doc_ids = idx.doc_ids;
  const float* weights = idx.weights;
  for (int32_t ci = 0; ci < active_n; ++ci) {
    const TermCursor& c = cursors[ci];
    const float qw = static_cast<float>(c.qw);
    const int64_t start = c.list_start;
    const int64_t end = c.list_end;
    for (int64_t p = start; p < end; ++p) {
      scores_buf[doc_ids[p]] += qw * weights[p];
    }
  }

  std::vector<HeapHit> heap;
  heap.reserve(static_cast<size_t>(topk) + 1);
  double theta = 0.0;

  auto push_doc = [&](int32_t d, double s) {
    if (s <= 0.0) return;
    const bool full = (static_cast<int32_t>(heap.size()) == topk);
    if (!full) {
      heap.push_back({s, d});
      std::push_heap(heap.begin(), heap.end(), is_better);
      if (static_cast<int32_t>(heap.size()) == topk) theta = heap[0].score;
    } else if (s > theta || (s == theta && d < heap[0].doc_id)) {
      std::pop_heap(heap.begin(), heap.end(), is_better);
      heap.back() = {s, d};
      std::push_heap(heap.begin(), heap.end(), is_better);
      theta = heap[0].score;
    }
  };

  if (has_filter) {
    for (int32_t ai = 0; ai < n_allowed; ++ai) {
      const int32_t d = allowed_ords[ai];
      if (d >= 0 && d < num_docs) {
        push_doc(d, static_cast<double>(scores_buf[d]));
      }
    }
  } else {
    for (int32_t d = 0; d < num_docs; ++d) {
      const float s = scores_buf[d];
      if (s > static_cast<float>(theta) ||
          (s > 0.0f && static_cast<int32_t>(heap.size()) < topk) ||
          (s == static_cast<float>(theta) && s > 0.0f)) {
        push_doc(d, static_cast<double>(s));
      }
    }
  }

  std::sort(heap.begin(), heap.end(), is_better);
  const int32_t out_n = static_cast<int32_t>(heap.size());
  out_ids.resize(static_cast<size_t>(out_n));
  out_scores.resize(static_cast<size_t>(out_n));
  for (int32_t i = 0; i < out_n; ++i) {
    out_ids[i] = heap[i].doc_id;
    out_scores[i] = static_cast<float>(heap[i].score);
  }
  return out_n;
}

bool open_mapped_index(const std::string& path, std::shared_ptr<MappedIndex>& out, std::string& err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    err = "Failed to open '" + path + "': " + std::strerror(errno);
    return false;
  }

  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    err = "Failed to fstat '" + path + "': " + std::strerror(errno);
    ::close(fd);
    return false;
  }
  if (st.st_size < static_cast<off_t>(kHeaderSize)) {
    err = "Truncated sparse inverted index header: " + path;
    ::close(fd);
    return false;
  }

  const size_t file_size = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (mapped == MAP_FAILED) {
    err = "Failed to mmap '" + path + "': " + std::strerror(errno);
    return false;
  }

  auto idx = std::make_shared<MappedIndex>();
  idx->map_base = mapped;
  idx->map_size = file_size;

  const uint8_t* base = static_cast<const uint8_t*>(mapped);
  if (std::memcmp(base, kMagic, sizeof(kMagic)) != 0) {
    err = "Unsupported sparse inverted index magic in " + path;
    return false;
  }
  const uint32_t version = read_le<uint32_t>(base + 8);
  if (version != kFormatVersion) {
    err = "Unsupported sparse inverted index version in " + path;
    return false;
  }

  const uint32_t block_size = read_le<uint32_t>(base + 12);
  const uint32_t num_docs = read_le<uint32_t>(base + 16);
  const uint32_t vocab_size = read_le<uint32_t>(base + 20);
  const uint64_t total_nnz = read_le<uint64_t>(base + 24);
  const uint64_t total_blocks = read_le<uint64_t>(base + 32);
  const uint32_t flags = read_le<uint32_t>(base + 40);

  if (block_size == 0 ||
      num_docs > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
      vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    err = "Invalid sparse inverted index dimensions in " + path;
    return false;
  }

  idx->block_size = static_cast<int32_t>(block_size);
  idx->num_docs = static_cast<int32_t>(num_docs);
  idx->vocab_size = static_cast<int32_t>(vocab_size);
  idx->total_nnz = total_nnz;
  idx->total_blocks = total_blocks;
  idx->flags = flags;

  const uint64_t indptr_bytes = (static_cast<uint64_t>(vocab_size) + 1ULL) * 8ULL;
  const uint64_t block_ptr_bytes = (static_cast<uint64_t>(vocab_size) + 1ULL) * 8ULL;
  const uint64_t doc_ids_bytes = total_nnz * 4ULL;
  const uint64_t weights_bytes = total_nnz * 4ULL;
  const uint64_t bdoc_bytes = total_blocks * 4ULL;
  const uint64_t bw_bytes = total_blocks * 4ULL;

  uint64_t off = kHeaderSize;
  const uint64_t off_indptr = align8(off);
  off = off_indptr + indptr_bytes;
  const uint64_t off_block_ptr = align8(off);
  off = off_block_ptr + block_ptr_bytes;
  const uint64_t off_doc_ids = align8(off);
  off = off_doc_ids + doc_ids_bytes;
  const uint64_t off_weights = align8(off);
  off = off_weights + weights_bytes;
  const uint64_t off_bdoc = align8(off);
  off = off_bdoc + bdoc_bytes;
  const uint64_t off_bw = align8(off);
  off = off_bw + bw_bytes;
  const uint64_t expected_size = align8(off);

  if (file_size < expected_size) {
    err = "Corrupt sparse inverted index " + path + ": file size smaller than layout";
    return false;
  }

  idx->indptr = reinterpret_cast<const int64_t*>(base + off_indptr);
  idx->block_ptr = reinterpret_cast<const int64_t*>(base + off_block_ptr);
  idx->doc_ids = total_nnz > 0 ? reinterpret_cast<const int32_t*>(base + off_doc_ids) : nullptr;
  idx->weights = total_nnz > 0 ? reinterpret_cast<const float*>(base + off_weights) : nullptr;
  idx->block_max_doc =
      total_blocks > 0 ? reinterpret_cast<const int32_t*>(base + off_bdoc) : nullptr;
  idx->block_max_weight =
      total_blocks > 0 ? reinterpret_cast<const float*>(base + off_bw) : nullptr;

  out = std::move(idx);
  return true;
}

void finalize_handle(napi_env /*env*/, void* data, void* /*hint*/) {
  delete static_cast<HandleWrapper*>(data);
}

bool get_handle(napi_env env, napi_value val, std::shared_ptr<MappedIndex>& out) {
  void* data = nullptr;
  if (napi_get_value_external(env, val, &data) != napi_ok || data == nullptr) {
    napi_throw_type_error(env, nullptr, "Invalid ARSPINV1 index handle");
    return false;
  }
  auto* wrapper = static_cast<HandleWrapper*>(data);
  if (!wrapper->index || wrapper->index->closed.load(std::memory_order_acquire)) {
    napi_throw_error(env, nullptr, "SparseInvertedIndex is closed");
    return false;
  }
  out = wrapper->index;
  return true;
}

bool extract_query_inputs(
    napi_env env,
    const MappedIndex& idx,
    size_t argc,
    const napi_value* argv,
    std::vector<int32_t>& q_terms,
    std::vector<float>& q_weights,
    int32_t& topk,
    bool& has_empty_filter,
    std::vector<int32_t>& allowed_ords) {
  has_empty_filter = false;
  if (argc < 4) {
    napi_throw_type_error(
        env, nullptr, "query expects (handle, termIds: Int32Array, weights: Float32Array, topk, allowedOrds?)");
    return false;
  }

  napi_typedarray_type t_type{};
  size_t t_len = 0;
  void* t_data = nullptr;
  if (napi_get_typedarray_info(env, argv[1], &t_type, &t_len, &t_data, nullptr, nullptr) != napi_ok ||
      t_type != napi_int32_array) {
    napi_throw_type_error(env, nullptr, "termIds must be an Int32Array");
    return false;
  }

  napi_typedarray_type w_type{};
  size_t w_len = 0;
  void* w_data = nullptr;
  if (napi_get_typedarray_info(env, argv[2], &w_type, &w_len, &w_data, nullptr, nullptr) != napi_ok ||
      w_type != napi_float32_array) {
    napi_throw_type_error(env, nullptr, "weights must be a Float32Array");
    return false;
  }

  if (t_len != w_len) {
    napi_throw_range_error(env, nullptr, "termIds and weights must have equal length");
    return false;
  }

  if (napi_get_value_int32(env, argv[3], &topk) != napi_ok) {
    napi_throw_type_error(env, nullptr, "topk must be an int32");
    return false;
  }
  if (topk < 1 || topk > kMaxTopK) {
    napi_throw_range_error(env, nullptr, "topk must be between 1 and 100000");
    return false;
  }

  if (argc >= 5) {
    napi_valuetype a_val_type = napi_undefined;
    if (napi_typeof(env, argv[4], &a_val_type) != napi_ok) {
      return false;
    }
    if (a_val_type != napi_undefined && a_val_type != napi_null) {
      napi_typedarray_type a_type{};
      size_t a_len = 0;
      void* a_data = nullptr;
      if (napi_get_typedarray_info(env, argv[4], &a_type, &a_len, &a_data, nullptr, nullptr) != napi_ok ||
          a_type != napi_int32_array) {
        napi_throw_type_error(env, nullptr, "allowedOrds must be an Int32Array or null/undefined");
        return false;
      }
      if (a_len == 0) {
        has_empty_filter = true;
        return true;
      }
      const int32_t* raw_allowed = static_cast<const int32_t*>(a_data);
      allowed_ords.reserve(a_len);
      bool strictly_sorted = true;
      int32_t prev = -1;
      for (size_t i = 0; i < a_len; ++i) {
        const int32_t d = raw_allowed[i];
        if (d >= 0 && d < idx.num_docs) {
          if (d <= prev) {
            strictly_sorted = false;
          }
          prev = d;
          allowed_ords.push_back(d);
        }
      }
      if (allowed_ords.empty()) {
        has_empty_filter = true;
        return true;
      }
      if (!strictly_sorted) {
        std::sort(allowed_ords.begin(), allowed_ords.end());
        allowed_ords.erase(std::unique(allowed_ords.begin(), allowed_ords.end()), allowed_ords.end());
      }
    }
  }

  const int32_t* raw_terms = static_cast<const int32_t*>(t_data);
  const float* raw_weights = static_cast<const float*>(w_data);
  q_terms.assign(raw_terms, raw_terms + t_len);
  q_weights.assign(raw_weights, raw_weights + w_len);
  return true;
}

napi_value build_result_object(
    napi_env env,
    const std::vector<int32_t>& ids,
    const std::vector<float>& scores) {
  const size_t n = ids.size();

  napi_value ids_ab = nullptr;
  void* ids_buf = nullptr;
  napi_create_arraybuffer(env, n * sizeof(int32_t), &ids_buf, &ids_ab);
  if (n > 0 && ids_buf != nullptr) {
    std::memcpy(ids_buf, ids.data(), n * sizeof(int32_t));
  }
  napi_value ids_ta = nullptr;
  napi_create_typedarray(env, napi_int32_array, n, ids_ab, 0, &ids_ta);

  napi_value scores_ab = nullptr;
  void* scores_buf = nullptr;
  napi_create_arraybuffer(env, n * sizeof(float), &scores_buf, &scores_ab);
  if (n > 0 && scores_buf != nullptr) {
    std::memcpy(scores_buf, scores.data(), n * sizeof(float));
  }
  napi_value scores_ta = nullptr;
  napi_create_typedarray(env, napi_float32_array, n, scores_ab, 0, &scores_ta);

  napi_value result = nullptr;
  napi_create_object(env, &result);
  napi_set_named_property(env, result, "ids", ids_ta);
  napi_set_named_property(env, result, "scores", scores_ta);
  return result;
}

napi_value napi_open_index(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "open(path) requires a file path string");
    return nullptr;
  }
  size_t len = 0;
  if (napi_get_value_string_utf8(env, argv[0], nullptr, 0, &len) != napi_ok) {
    napi_throw_type_error(env, nullptr, "open(path) requires a string");
    return nullptr;
  }
  std::string path(len, '\0');
  napi_get_value_string_utf8(env, argv[0], path.data(), len + 1, &len);

  std::shared_ptr<MappedIndex> idx;
  std::string err;
  if (!open_mapped_index(path, idx, err)) {
    napi_throw_error(env, nullptr, err.c_str());
    return nullptr;
  }

  auto* wrapper = new HandleWrapper{std::move(idx)};
  napi_value external = nullptr;
  napi_create_external(env, wrapper, finalize_handle, nullptr, &external);
  return external;
}

napi_value napi_close_index(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "close(handle) requires a handle");
    return nullptr;
  }
  void* data = nullptr;
  if (napi_get_value_external(env, argv[0], &data) != napi_ok || data == nullptr) {
    napi_throw_type_error(env, nullptr, "Invalid ARSPINV1 index handle");
    return nullptr;
  }
  auto* wrapper = static_cast<HandleWrapper*>(data);
  if (wrapper->index) {
    wrapper->index->closed.store(true, std::memory_order_release);
    wrapper->index.reset();
  }
  napi_value undef = nullptr;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value napi_stats_index(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "stats(handle) requires a handle");
    return nullptr;
  }
  std::shared_ptr<MappedIndex> idx;
  if (!get_handle(env, argv[0], idx)) {
    return nullptr;
  }

  napi_value obj = nullptr;
  napi_create_object(env, &obj);

  auto set_i32 = [&](const char* k, int32_t v) {
    napi_value nv = nullptr;
    napi_create_int32(env, v, &nv);
    napi_set_named_property(env, obj, k, nv);
  };
  auto set_i64 = [&](const char* k, uint64_t v) {
    napi_value nv = nullptr;
    napi_create_int64(env, static_cast<int64_t>(v), &nv);
    napi_set_named_property(env, obj, k, nv);
  };

  set_i32("blockSize", idx->block_size);
  set_i32("numDocs", idx->num_docs);
  set_i32("vocabSize", idx->vocab_size);
  set_i64("totalNnz", idx->total_nnz);
  set_i64("totalBlocks", idx->total_blocks);
  set_i32("flags", static_cast<int32_t>(idx->flags));
  return obj;
}

napi_value napi_query_sync(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value argv[5];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(env, nullptr, "query expects (handle, termIds, weights, topk, allowedOrds?)");
    return nullptr;
  }

  std::shared_ptr<MappedIndex> idx;
  if (!get_handle(env, argv[0], idx)) {
    return nullptr;
  }

  std::vector<int32_t> q_terms;
  std::vector<float> q_weights;
  std::vector<int32_t> allowed_ords;
  int32_t topk = 0;
  bool has_empty_filter = false;
  if (!extract_query_inputs(
          env, *idx, argc, argv, q_terms, q_weights, topk, has_empty_filter, allowed_ords)) {
    return nullptr;
  }

  std::vector<int32_t> out_ids;
  std::vector<float> out_scores;
  if (!has_empty_filter && !q_terms.empty()) {
    const int32_t n_allowed = static_cast<int32_t>(allowed_ords.size());
    const int32_t eff_topk =
        std::min(topk, n_allowed > 0 ? n_allowed : idx->num_docs);
    bmw_query_exact(
        *idx,
        static_cast<int32_t>(q_terms.size()),
        q_terms.data(),
        q_weights.data(),
        eff_topk,
        n_allowed,
        n_allowed > 0 ? allowed_ords.data() : nullptr,
        out_ids,
        out_scores);
  }
  return build_result_object(env, out_ids, out_scores);
}

struct AsyncQueryWork {
  std::shared_ptr<MappedIndex> idx;
  std::vector<int32_t> q_terms;
  std::vector<float> q_weights;
  std::vector<int32_t> allowed_ords;
  int32_t topk = 0;
  bool has_empty_filter = false;

  std::vector<int32_t> out_ids;
  std::vector<float> out_scores;
  napi_deferred deferred = nullptr;
  napi_async_work work = nullptr;
};

void execute_async_query(napi_env /*env*/, void* data) {
  auto* job = static_cast<AsyncQueryWork*>(data);
  if (job->has_empty_filter || job->q_terms.empty() || !job->idx) {
    return;
  }
  const int32_t n_allowed = static_cast<int32_t>(job->allowed_ords.size());
  const int32_t eff_topk =
      std::min(job->topk, n_allowed > 0 ? n_allowed : job->idx->num_docs);
  bmw_query_exact(
      *job->idx,
      static_cast<int32_t>(job->q_terms.size()),
      job->q_terms.data(),
      job->q_weights.data(),
      eff_topk,
      n_allowed,
      n_allowed > 0 ? job->allowed_ords.data() : nullptr,
      job->out_ids,
      job->out_scores);
}

void complete_async_query(napi_env env, napi_status status, void* data) {
  std::unique_ptr<AsyncQueryWork> job(static_cast<AsyncQueryWork*>(data));
  if (status != napi_ok) {
    napi_value msg = nullptr;
    napi_create_string_utf8(env, "arspinv_napi async query failed or was cancelled", NAPI_AUTO_LENGTH, &msg);
    napi_value err = nullptr;
    napi_create_error(env, nullptr, msg, &err);
    napi_reject_deferred(env, job->deferred, err);
  } else {
    napi_value res = build_result_object(env, job->out_ids, job->out_scores);
    napi_resolve_deferred(env, job->deferred, res);
  }
  napi_delete_async_work(env, job->work);
}

napi_value napi_query_async(napi_env env, napi_callback_info info) {
  size_t argc = 5;
  napi_value argv[5];
  napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
  if (argc < 1) {
    napi_throw_type_error(
        env, nullptr, "queryAsync expects (handle, termIds, weights, topk, allowedOrds?)");
    return nullptr;
  }

  std::shared_ptr<MappedIndex> idx;
  if (!get_handle(env, argv[0], idx)) {
    return nullptr;
  }

  auto job = std::make_unique<AsyncQueryWork>();
  job->idx = std::move(idx);
  if (!extract_query_inputs(
          env,
          *job->idx,
          argc,
          argv,
          job->q_terms,
          job->q_weights,
          job->topk,
          job->has_empty_filter,
          job->allowed_ords)) {
    return nullptr;
  }

  napi_value promise = nullptr;
  if (napi_create_promise(env, &job->deferred, &promise) != napi_ok) {
    napi_throw_error(env, nullptr, "Failed to create Promise");
    return nullptr;
  }

  napi_value resource_name = nullptr;
  napi_create_string_utf8(env, "arspinv_query_async", NAPI_AUTO_LENGTH, &resource_name);
  if (napi_create_async_work(
          env,
          nullptr,
          resource_name,
          execute_async_query,
          complete_async_query,
          job.get(),
          &job->work) != napi_ok) {
    napi_throw_error(env, nullptr, "Failed to create async work");
    return nullptr;
  }
  if (napi_queue_async_work(env, job->work) != napi_ok) {
    napi_delete_async_work(env, job->work);
    napi_throw_error(env, nullptr, "Failed to queue async work");
    return nullptr;
  }
  job.release();
  return promise;
}

napi_value Init(napi_env env, napi_value exports) {
  const napi_property_descriptor props[] = {
      {"open", nullptr, napi_open_index, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"close", nullptr, napi_close_index, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"stats", nullptr, napi_stats_index, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"query", nullptr, napi_query_sync, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"queryAsync", nullptr, napi_query_async, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(props) / sizeof(props[0]), props);
  return exports;
}

}  // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
