#define NAPI_VERSION 8
#include <node_api.h>

#include "../include/sparse_cuda_engine.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using FnConfigInit = void (*)(sce_config_t*);
using FnEngineCreate = int (*)(const sce_config_t*, sce_engine_t**);
using FnEncodePackedTopK = int (*)(
    sce_engine_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t,
    uint32_t*, float*, int32_t*);
using FnEncodePackedTopKPipelined = int (*)(
    sce_engine_t*, const int32_t*, const int32_t*, int32_t, int32_t, int32_t,
    int32_t, uint32_t*, float*, int32_t*);
using FnVocabSize = int32_t (*)(const sce_engine_t*);
using FnMaxSeqlen = int32_t (*)(const sce_engine_t*);
using FnBackendName = const char* (*)(const sce_engine_t*);
using FnGetLastStats = int (*)(const sce_engine_t*, sce_perf_stats_t*);
using FnLastError = const char* (*)(const sce_engine_t*);
using FnStatusString = const char* (*)(int);
using FnEngineDestroy = void (*)(sce_engine_t*);

struct LoadedBackend {
  void* dl_handle = nullptr;
  sce_engine_t* engine = nullptr;
  std::string lib_path;

  FnConfigInit config_init = nullptr;
  FnEngineCreate engine_create = nullptr;
  FnEncodePackedTopK encode_packed_topk = nullptr;
  FnEncodePackedTopKPipelined encode_packed_topk_pipelined = nullptr;
  FnVocabSize vocab_size = nullptr;
  FnMaxSeqlen max_seqlen = nullptr;
  FnBackendName backend_name = nullptr;
  FnGetLastStats get_last_stats = nullptr;
  FnLastError last_error = nullptr;
  FnStatusString status_string = nullptr;
  FnEngineDestroy engine_destroy = nullptr;

  void close() {
    if (engine != nullptr && engine_destroy != nullptr) {
      engine_destroy(engine);
      engine = nullptr;
    }
    if (dl_handle != nullptr) {
      ::dlclose(dl_handle);
      dl_handle = nullptr;
    }
  }

  ~LoadedBackend() { close(); }
};

void finalize_backend(napi_env /*env*/, void* data, void* /*hint*/) {
  auto* b = static_cast<LoadedBackend*>(data);
  delete b;
}

template <typename Fn>
bool load_sym(void* dl, const char* name, Fn& out, std::string& err) {
  ::dlerror();
  void* sym = ::dlsym(dl, name);
  const char* dlerr = ::dlerror();
  if (dlerr != nullptr || sym == nullptr) {
    err = std::string("dlsym(") + name + ") failed: " + (dlerr ? dlerr : "null");
    return false;
  }
  out = reinterpret_cast<Fn>(sym);
  return true;
}

bool get_prop_string(napi_env env, napi_value obj, const char* key, std::string& out) {
  bool has = false;
  if (napi_has_named_property(env, obj, key, &has) != napi_ok || !has) return false;
  napi_value val;
  if (napi_get_named_property(env, obj, key, &val) != napi_ok) return false;
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok || t != napi_string) return false;
  size_t len = 0;
  if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) return false;
  out.assign(len, '\0');
  if (napi_get_value_string_utf8(env, val, out.data(), len + 1, &len) != napi_ok) return false;
  out.resize(len);
  return true;
}

bool get_prop_int32(napi_env env, napi_value obj, const char* key, int32_t& out) {
  bool has = false;
  if (napi_has_named_property(env, obj, key, &has) != napi_ok || !has) return false;
  napi_value val;
  if (napi_get_named_property(env, obj, key, &val) != napi_ok) return false;
  napi_valuetype t;
  if (napi_typeof(env, val, &t) != napi_ok || t != napi_number) return false;
  return napi_get_value_int32(env, val, &out) == napi_ok;
}

std::string build_dir_of(const std::string& lib_path) {
  auto pos = lib_path.find_last_of('/');
  return pos == std::string::npos ? "." : lib_path.substr(0, pos);
}

bool try_open_backend(
    const std::string& lib_path,
    const std::string& model_dir,
    int32_t device_id,
    int32_t max_batch_size,
    int32_t max_total_tokens,
    int32_t max_seqlen,
    int32_t precision_mode,
    int32_t enable_cuda_graph,
    int32_t num_streams,
    std::unique_ptr<LoadedBackend>& out_backend,
    std::string& out_err) {
  void* dl = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (dl == nullptr) {
    const char* e = ::dlerror();
    out_err = std::string("dlopen(") + lib_path + ") failed: " + (e ? e : "unknown");
    return false;
  }

  auto b = std::make_unique<LoadedBackend>();
  b->dl_handle = dl;
  b->lib_path = lib_path;

  if (!load_sym(dl, "sce_config_init", b->config_init, out_err) ||
      !load_sym(dl, "sce_engine_create", b->engine_create, out_err) ||
      !load_sym(dl, "sce_engine_encode_packed_topk", b->encode_packed_topk, out_err) ||
      !load_sym(dl, "sce_engine_vocab_size", b->vocab_size, out_err) ||
      !load_sym(dl, "sce_engine_max_seqlen", b->max_seqlen, out_err) ||
      !load_sym(dl, "sce_engine_backend_name", b->backend_name, out_err) ||
      !load_sym(dl, "sce_engine_get_last_stats", b->get_last_stats, out_err) ||
      !load_sym(dl, "sce_engine_last_error", b->last_error, out_err) ||
      !load_sym(dl, "sce_status_string", b->status_string, out_err) ||
      !load_sym(dl, "sce_engine_destroy", b->engine_destroy, out_err)) {
    return false;
  }
  ::dlerror();
  b->encode_packed_topk_pipelined =
      reinterpret_cast<FnEncodePackedTopKPipelined>(::dlsym(dl, "sce_engine_encode_packed_topk_pipelined"));
  ::dlerror();

  sce_config_t cfg{};
  b->config_init(&cfg);
  cfg.model_dir = model_dir.c_str();
  cfg.device_id = device_id;
  if (max_batch_size > 0) cfg.max_batch_size = max_batch_size;
  if (max_total_tokens > 0) cfg.max_total_tokens = max_total_tokens;
  if (max_seqlen > 0) cfg.max_seqlen = max_seqlen;
  if (precision_mode >= 0) cfg.precision_mode = precision_mode;
  if (enable_cuda_graph >= 0) cfg.enable_cuda_graph = enable_cuda_graph;
  if (num_streams > 0) cfg.num_streams = num_streams;

  sce_engine_t* engine = nullptr;
  int st = b->engine_create(&cfg, &engine);
  if (st != SCE_OK || engine == nullptr) {
    const char* s = b->status_string ? b->status_string(st) : "unknown";
    out_err = std::string("sce_engine_create failed on ") + lib_path + ": " + (s ? s : "error");
    return false;
  }
  b->engine = engine;
  out_backend = std::move(b);
  return true;
}

LoadedBackend* unwrap_backend(napi_env env, napi_value ext_val) {
  napi_valuetype t;
  if (napi_typeof(env, ext_val, &t) != napi_ok || t != napi_external) {
    napi_throw_type_error(env, nullptr, "Expected native engine external handle");
    return nullptr;
  }
  void* data = nullptr;
  if (napi_get_value_external(env, ext_val, &data) != napi_ok || data == nullptr) {
    napi_throw_error(env, nullptr, "Native sparse engine has already been destroyed");
    return nullptr;
  }
  return static_cast<LoadedBackend*>(data);
}

napi_value CreateEngine(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value argv[2];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 1) {
    napi_throw_type_error(env, nullptr, "createEngine(configOrModelDir, options?) requires modelDir");
    return nullptr;
  }

  std::string model_dir;
  std::string explicit_lib;
  std::string cpu_lib;
  std::string backend_pref = "auto";
  int32_t device_id = 0;
  int32_t max_batch_size = 512;
  int32_t max_total_tokens = 163840;
  int32_t max_seqlen = 512;
  int32_t precision_mode = SCE_PREC_FP16;
  int32_t enable_cuda_graph = 1;
  int32_t num_streams = 2;

  napi_valuetype arg0_type;
  napi_typeof(env, argv[0], &arg0_type);
  napi_value opt_obj = nullptr;
  if (arg0_type == napi_string) {
    size_t len = 0;
    napi_get_value_string_utf8(env, argv[0], nullptr, 0, &len);
    model_dir.assign(len, '\0');
    napi_get_value_string_utf8(env, argv[0], model_dir.data(), len + 1, &len);
    model_dir.resize(len);
    if (argc >= 2) opt_obj = argv[1];
  } else if (arg0_type == napi_object) {
    opt_obj = argv[0];
    get_prop_string(env, opt_obj, "modelDir", model_dir);
    if (model_dir.empty()) get_prop_string(env, opt_obj, "model_dir", model_dir);
  }

  if (opt_obj != nullptr) {
    napi_valuetype ot;
    if (napi_typeof(env, opt_obj, &ot) == napi_ok && ot == napi_object) {
      get_prop_string(env, opt_obj, "libPath", explicit_lib);
      if (explicit_lib.empty()) get_prop_string(env, opt_obj, "libraryPath", explicit_lib);
      get_prop_string(env, opt_obj, "cpuLibPath", cpu_lib);
      get_prop_string(env, opt_obj, "backend", backend_pref);
      get_prop_int32(env, opt_obj, "deviceId", device_id);
      get_prop_int32(env, opt_obj, "maxBatchSize", max_batch_size);
      get_prop_int32(env, opt_obj, "maxTotalTokens", max_total_tokens);
      get_prop_int32(env, opt_obj, "maxSeqlen", max_seqlen);
      get_prop_int32(env, opt_obj, "precisionMode", precision_mode);
      get_prop_int32(env, opt_obj, "enableCudaGraph", enable_cuda_graph);
      get_prop_int32(env, opt_obj, "numStreams", num_streams);
    }
  }

  if (model_dir.empty()) {
    napi_throw_type_error(env, nullptr, "createEngine requires non-empty modelDir");
    return nullptr;
  }

  std::vector<std::string> candidates;
#ifdef __APPLE__
  const char* kMetalLibName = "/libsparse_metal_engine.dylib";
  const char* kCpuLibName = "/libsparse_cpu_engine.dylib";
#else
  const char* kMetalLibName = "/libsparse_cuda_engine.so";
  const char* kCpuLibName = "/libsparse_cpu_engine.so";
#endif
  if (backend_pref == "cpu") {
    if (!cpu_lib.empty()) candidates.push_back(cpu_lib);
    if (!explicit_lib.empty()) {
      std::string dir = build_dir_of(explicit_lib);
      candidates.push_back(dir + kCpuLibName);
      candidates.push_back(explicit_lib);
    }
  } else {
    if (!explicit_lib.empty()) candidates.push_back(explicit_lib);
    if (backend_pref == "auto") {
      if (!explicit_lib.empty()) {
        std::string dir = build_dir_of(explicit_lib);
        candidates.push_back(dir + kMetalLibName);
      }
      if (!cpu_lib.empty()) {
        candidates.push_back(cpu_lib);
      } else if (!explicit_lib.empty()) {
        std::string dir = build_dir_of(explicit_lib);
        candidates.push_back(dir + kCpuLibName);
      }
    }
  }

  if (candidates.empty()) {
    napi_throw_error(env, nullptr, "createEngine requires libPath or cpuLibPath");
    return nullptr;
  }

  std::unique_ptr<LoadedBackend> backend;
  std::string errors;
  for (const auto& cand : candidates) {
    std::string err;
    if (try_open_backend(
            cand, model_dir, device_id, max_batch_size, max_total_tokens, max_seqlen,
            precision_mode, enable_cuda_graph, num_streams, backend, err)) {
      break;
    }
    if (!errors.empty()) errors += " | ";
    errors += err;
  }

  if (!backend) {
    napi_throw_error(env, nullptr, errors.c_str());
    return nullptr;
  }

  napi_value ext;
  if (napi_create_external(env, backend.get(), finalize_backend, nullptr, &ext) != napi_ok) {
    return nullptr;
  }
  backend.release();
  return ext;
}

napi_value EncodePackedTopK(napi_env env, napi_callback_info info) {
  size_t argc = 6;
  napi_value argv[6];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 5) {
    napi_throw_type_error(
        env, nullptr,
        "encodePackedTopK(handle, tokenIds, cuSeqlens, maxSeqlen, topK, microBatchTokens?)");
    return nullptr;
  }

  LoadedBackend* b = unwrap_backend(env, argv[0]);
  if (b == nullptr || b->engine == nullptr) return nullptr;

  napi_typedarray_type t1, t2;
  size_t len1 = 0, len2 = 0;
  void *ptr1 = nullptr, *ptr2 = nullptr;
  if (napi_get_typedarray_info(env, argv[1], &t1, &len1, &ptr1, nullptr, nullptr) != napi_ok ||
      t1 != napi_int32_array ||
      napi_get_typedarray_info(env, argv[2], &t2, &len2, &ptr2, nullptr, nullptr) != napi_ok ||
      t2 != napi_int32_array) {
    napi_throw_type_error(env, nullptr, "tokenIds and cuSeqlens must be Int32Array");
    return nullptr;
  }

  int32_t max_seqlen = 0;
  int32_t top_k = 0;
  int32_t micro_batch_tokens = 0;
  if (napi_get_value_int32(env, argv[3], &max_seqlen) != napi_ok ||
      napi_get_value_int32(env, argv[4], &top_k) != napi_ok) {
    napi_throw_type_error(env, nullptr, "maxSeqlen and topK must be integers");
    return nullptr;
  }
  if (argc >= 6) {
    napi_valuetype t5;
    if (napi_typeof(env, argv[5], &t5) == napi_ok && t5 == napi_number) {
      napi_get_value_int32(env, argv[5], &micro_batch_tokens);
    }
  }

  if (len2 < 2) {
    napi_throw_range_error(env, nullptr, "cuSeqlens must have length batchSize + 1 >= 2");
    return nullptr;
  }
  const int32_t batch_size = static_cast<int32_t>(len2 - 1);
  if (top_k <= 0) {
    napi_throw_range_error(env, nullptr, "topK must be > 0");
    return nullptr;
  }

  const size_t total_out = static_cast<size_t>(batch_size) * static_cast<size_t>(top_k);
  void* term_data = nullptr;
  void* weight_data = nullptr;
  void* count_data = nullptr;
  napi_value term_ab, weight_ab, count_ab;
  if (napi_create_arraybuffer(env, total_out * sizeof(uint32_t), &term_data, &term_ab) != napi_ok ||
      napi_create_arraybuffer(env, total_out * sizeof(float), &weight_data, &weight_ab) != napi_ok ||
      napi_create_arraybuffer(env, static_cast<size_t>(batch_size) * sizeof(int32_t), &count_data, &count_ab) != napi_ok) {
    return nullptr;
  }

  const auto* token_ids = static_cast<const int32_t*>(ptr1);
  const auto* cu_seqlens = static_cast<const int32_t*>(ptr2);
  int st = SCE_OK;
  if (micro_batch_tokens > 0 && b->encode_packed_topk_pipelined != nullptr) {
    st = b->encode_packed_topk_pipelined(
        b->engine, token_ids, cu_seqlens, batch_size, max_seqlen, top_k, micro_batch_tokens,
        static_cast<uint32_t*>(term_data),
        static_cast<float*>(weight_data),
        static_cast<int32_t*>(count_data));
  } else {
    st = b->encode_packed_topk(
        b->engine, token_ids, cu_seqlens, batch_size, max_seqlen, top_k,
        static_cast<uint32_t*>(term_data),
        static_cast<float*>(weight_data),
        static_cast<int32_t*>(count_data));
  }

  if (st != SCE_OK) {
    const char* err_msg = b->last_error ? b->last_error(b->engine) : nullptr;
    const char* status_msg = b->status_string ? b->status_string(st) : "error";
    std::string full = std::string("encode_packed_topk failed (") +
        (status_msg ? status_msg : "error") + "): " + (err_msg ? err_msg : "");
    napi_throw_error(env, nullptr, full.c_str());
    return nullptr;
  }

  napi_value term_ta, weight_ta, count_ta;
  if (napi_create_typedarray(env, napi_uint32_array, total_out, term_ab, 0, &term_ta) != napi_ok ||
      napi_create_typedarray(env, napi_float32_array, total_out, weight_ab, 0, &weight_ta) != napi_ok ||
      napi_create_typedarray(env, napi_int32_array, batch_size, count_ab, 0, &count_ta) != napi_ok) {
    return nullptr;
  }

  napi_value out;
  napi_create_object(env, &out);
  napi_set_named_property(env, out, "termIds", term_ta);
  napi_set_named_property(env, out, "weights", weight_ta);
  napi_set_named_property(env, out, "counts", count_ta);

  sce_perf_stats_t stats{};
  if (b->get_last_stats != nullptr && b->get_last_stats(b->engine, &stats) == SCE_OK) {
    napi_value st_obj;
    napi_create_object(env, &st_obj);
    auto set_d = [&](const char* k, double v) {
      napi_value nv;
      napi_create_double(env, v, &nv);
      napi_set_named_property(env, st_obj, k, nv);
    };
    set_d("h2d_ms", stats.h2d_ms);
    set_d("embedding_ms", stats.embedding_ms);
    set_d("bert_12l_ms", stats.bert_12l_ms);
    set_d("mlm_pool_topk_ms", stats.mlm_pool_topk_ms);
    set_d("d2h_ms", stats.d2h_ms);
    set_d("total_gpu_ms", stats.total_gpu_ms);
    set_d("total_vram_bytes", static_cast<double>(stats.total_vram_bytes));
    napi_set_named_property(env, out, "stats", st_obj);
  }
  return out;
}

napi_value Capabilities(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 1) {
    napi_throw_type_error(env, nullptr, "capabilities(handle) requires engine handle");
    return nullptr;
  }
  LoadedBackend* b = unwrap_backend(env, argv[0]);
  if (b == nullptr || b->engine == nullptr) return nullptr;

  const char* bname = b->backend_name ? b->backend_name(b->engine) : "unknown";
  std::string bstr = bname ? bname : "unknown";
  std::string kind = (bstr.find("cpu") != std::string::npos) ? "cpu" :
                     (bstr.find("mlx") != std::string::npos ? "mlx" : "cuda");
  std::string dev = (kind == "cpu") ? bstr : (kind == "mlx" ? "mps/mlx" : "cuda:0");

  napi_value obj, v_kind, v_dev, v_vocab, v_maxl, v_batch, v_lib;
  napi_create_object(env, &obj);
  napi_create_string_utf8(env, kind.c_str(), NAPI_AUTO_LENGTH, &v_kind);
  napi_create_string_utf8(env, dev.c_str(), NAPI_AUTO_LENGTH, &v_dev);
  napi_create_int32(env, b->vocab_size ? b->vocab_size(b->engine) : 105879, &v_vocab);
  napi_create_int32(env, b->max_seqlen ? b->max_seqlen(b->engine) : 512, &v_maxl);
  napi_get_boolean(env, true, &v_batch);
  napi_create_string_utf8(env, b->lib_path.c_str(), NAPI_AUTO_LENGTH, &v_lib);

  napi_set_named_property(env, obj, "backend", v_kind);
  napi_set_named_property(env, obj, "device", v_dev);
  napi_set_named_property(env, obj, "vocabSize", v_vocab);
  napi_set_named_property(env, obj, "maxLength", v_maxl);
  napi_set_named_property(env, obj, "supportsBatch", v_batch);
  napi_set_named_property(env, obj, "libraryPath", v_lib);
  return obj;
}

napi_value BackendName(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 1) {
    return nullptr;
  }
  LoadedBackend* b = unwrap_backend(env, argv[0]);
  if (b == nullptr || b->engine == nullptr) return nullptr;
  const char* name = b->backend_name ? b->backend_name(b->engine) : "unknown";
  napi_value out;
  napi_create_string_utf8(env, name ? name : "unknown", NAPI_AUTO_LENGTH, &out);
  return out;
}

napi_value VocabSize(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 1) {
    return nullptr;
  }
  LoadedBackend* b = unwrap_backend(env, argv[0]);
  if (b == nullptr || b->engine == nullptr) return nullptr;
  napi_value out;
  napi_create_int32(env, b->vocab_size ? b->vocab_size(b->engine) : 0, &out);
  return out;
}

napi_value DestroyEngine(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value argv[1];
  if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok || argc < 1) {
    return nullptr;
  }
  void* data = nullptr;
  napi_valuetype t;
  if (napi_typeof(env, argv[0], &t) == napi_ok && t == napi_external) {
    if (napi_get_value_external(env, argv[0], &data) == napi_ok && data != nullptr) {
      static_cast<LoadedBackend*>(data)->close();
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

napi_value Init(napi_env env, napi_value exports) {
  const napi_property_descriptor descs[] = {
      {"createEngine", nullptr, CreateEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"encodePackedTopK", nullptr, EncodePackedTopK, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"capabilities", nullptr, Capabilities, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"backendName", nullptr, BackendName, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"vocabSize", nullptr, VocabSize, nullptr, nullptr, nullptr, napi_default, nullptr},
      {"destroyEngine", nullptr, DestroyEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(descs) / sizeof(descs[0]), descs);
  return exports;
}

}  // namespace

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
