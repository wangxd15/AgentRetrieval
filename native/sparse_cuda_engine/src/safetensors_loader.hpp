#ifndef SCE_SAFETENSORS_LOADER_HPP
#define SCE_SAFETENSORS_LOADER_HPP

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sce {

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

/**
 * Minimal read-only safetensors file reader backed by POSIX open/pread or buffered file stream.
 */
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path, std::string& err);
    bool has(const std::string& name) const;
    const TensorInfo* get(const std::string& name) const;
    bool read_f32(const std::string& name, std::vector<float>& out, std::string& err) const;

private:
    int fd_ = -1;
    uint64_t file_size_ = 0;
    uint64_t data_base_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

/**
 * Minimal config reader helpers for model_dir/config.json and tokenizer_config.json.
 */
struct ModelConfig {
    int32_t hidden_size = 768;
    int32_t num_hidden_layers = 12;
    int32_t num_attention_heads = 12;
    int32_t intermediate_size = 3072;
    int32_t max_position_embeddings = 512;
    int32_t type_vocab_size = 2;
    int32_t vocab_size = 105879;
    float layer_norm_eps = 1e-12f;
    std::vector<int32_t> special_token_ids;
};

bool load_model_config(const std::string& model_dir, ModelConfig& cfg, std::string& err);

}  // namespace sce

#endif  // SCE_SAFETENSORS_LOADER_HPP
