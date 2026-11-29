#include "safetensors_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace sce {
namespace {

struct JsonVal {
    enum Kind { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } kind = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;
};

class JsonParser {
public:
    explicit JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (p_ != end_) {
            err = "trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const char* p_;
    const char* end_;

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool parse_str(std::string& out, std::string& err) {
        if (p_ >= end_ || *p_ != '"') {
            err = "expected '\"'";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) {
                    err = "unterminated escape";
                    return false;
                }
                char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > end_) {
                            err = "bad \\u escape";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p_[i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else {
                                err = "invalid hex in \\u";
                                return false;
                            }
                        }
                        p_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        err = "unsupported JSON escape";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (p_ >= end_) {
            err = "unexpected EOF in JSON";
            return false;
        }
        char c = *p_;
        if (c == '"') {
            out.kind = JsonVal::J_STR;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            out.kind = JsonVal::J_OBJ;
            out.obj.clear();
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == '}') {
                ++p_;
                return true;
            }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_str(key, err)) return false;
                skip_ws();
                if (p_ >= end_ || *p_ != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++p_;
                JsonVal val;
                if (!parse_val(val, err)) return false;
                out.obj.emplace(std::move(key), std::move(val));
                skip_ws();
                if (p_ >= end_) {
                    err = "unexpected EOF in object";
                    return false;
                }
                if (*p_ == '}') {
                    ++p_;
                    return true;
                }
                if (*p_ != ',') {
                    err = "expected ',' or '}'";
                    return false;
                }
                ++p_;
            }
        }
        if (c == '[') {
            out.kind = JsonVal::J_ARR;
            out.arr.clear();
            ++p_;
            skip_ws();
            if (p_ < end_ && *p_ == ']') {
                ++p_;
                return true;
            }
            while (true) {
                JsonVal val;
                if (!parse_val(val, err)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (p_ >= end_) {
                    err = "unexpected EOF in array";
                    return false;
                }
                if (*p_ == ']') {
                    ++p_;
                    return true;
                }
                if (*p_ != ',') {
                    err = "expected ',' or ']'";
                    return false;
                }
                ++p_;
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            out.kind = JsonVal::J_BOOL;
            out.b = true;
            p_ += 4;
            return true;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            out.kind = JsonVal::J_BOOL;
            out.b = false;
            p_ += 5;
            return true;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            out.kind = JsonVal::J_NULL;
            p_ += 4;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            char* endptr = nullptr;
            std::string tmp(p_, std::min<size_t>(64, end_ - p_));
            double v = std::strtod(tmp.c_str(), &endptr);
            if (endptr == tmp.c_str()) {
                err = "invalid number";
                return false;
            }
            p_ += (endptr - tmp.c_str());
            out.kind = JsonVal::J_NUM;
            out.num = v;
            return true;
        }
        err = std::string("unexpected char in JSON: ") + c;
        return false;
    }
};

bool pread_exact(int fd, void* dst, size_t bytes, uint64_t offset, std::string& err) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = ::pread(fd, ptr + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "unexpected EOF during pread";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool read_text_file(const std::string& path, std::string& content, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    content = oss.str();
    return true;
}

}  // namespace

SafetensorsFile::~SafetensorsFile() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool SafetensorsFile::open(const std::string& path, std::string& err) {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "failed to open safetensors '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        err = "fstat failed on safetensors";
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < 8) {
        err = "safetensors file too small";
        return false;
    }

    uint64_t hdr_len = 0;
    if (!pread_exact(fd_, &hdr_len, 8, 0, err)) return false;
    if (hdr_len == 0 || hdr_len > 64ULL * 1024 * 1024 || 8 + hdr_len > file_size_) {
        err = "invalid safetensors header length";
        return false;
    }

    std::string hdr_json(hdr_len, '\0');
    if (!pread_exact(fd_, &hdr_json[0], hdr_len, 8, err)) return false;
    data_base_ = 8 + hdr_len;

    JsonVal root;
    JsonParser parser(hdr_json.data(), hdr_json.size());
    if (!parser.parse(root, err) || root.kind != JsonVal::J_OBJ) {
        err = "invalid safetensors JSON header: " + err;
        return false;
    }

    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        if (kv.second.kind != JsonVal::J_OBJ) {
            err = "tensor entry is not object: " + kv.first;
            return false;
        }
        const auto& tobj = kv.second.obj;
        auto it_dt = tobj.find("dtype");
        auto it_sh = tobj.find("shape");
        auto it_off = tobj.find("data_offsets");
        if (it_dt == tobj.end() || it_sh == tobj.end() || it_off == tobj.end()) {
            err = "missing tensor fields for " + kv.first;
            return false;
        }
        TensorInfo info;
        info.dtype = it_dt->second.str;
        for (const auto& d : it_sh->second.arr) {
            info.shape.push_back(static_cast<int64_t>(d.num));
        }
        if (it_off->second.arr.size() != 2) {
            err = "bad data_offsets for " + kv.first;
            return false;
        }
        info.data_begin = static_cast<uint64_t>(it_off->second.arr[0].num);
        info.data_end = static_cast<uint64_t>(it_off->second.arr[1].num);
        if (info.data_end < info.data_begin || data_base_ + info.data_end > file_size_) {
            err = "data_offsets out of file bounds for " + kv.first;
            return false;
        }
        tensors_.emplace(kv.first, std::move(info));
    }
    return true;
}

bool SafetensorsFile::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorInfo* SafetensorsFile::get(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool SafetensorsFile::read_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
    const TensorInfo* info = get(name);
    if (!info) {
        err = "missing tensor in safetensors: " + name;
        return false;
    }
    if (info->dtype != "F32") {
        err = "expected F32 tensor for " + name + ", got " + info->dtype;
        return false;
    }
    uint64_t bytes = info->data_end - info->data_begin;
    int64_t n = info->numel();
    if (bytes != static_cast<uint64_t>(n) * sizeof(float)) {
        err = "byte size mismatch for tensor " + name;
        return false;
    }
    out.resize(static_cast<size_t>(n));
    return pread_exact(fd_, out.data(), bytes, data_base_ + info->data_begin, err);
}

bool load_model_config(const std::string& model_dir, ModelConfig& cfg, std::string& err) {
    std::string cfg_str;
    if (!read_text_file(model_dir + "/config.json", cfg_str, err)) return false;

    JsonVal root;
    JsonParser parser(cfg_str.data(), cfg_str.size());
    if (!parser.parse(root, err) || root.kind != JsonVal::J_OBJ) {
        err = "invalid config.json: " + err;
        return false;
    }

    auto get_int = [&](const char* key, int32_t& dst) {
        auto it = root.obj.find(key);
        if (it != root.obj.end() && it->second.kind == JsonVal::J_NUM) {
            dst = static_cast<int32_t>(it->second.num);
        }
    };
    get_int("hidden_size", cfg.hidden_size);
    get_int("num_hidden_layers", cfg.num_hidden_layers);
    get_int("num_attention_heads", cfg.num_attention_heads);
    get_int("intermediate_size", cfg.intermediate_size);
    get_int("max_position_embeddings", cfg.max_position_embeddings);
    get_int("type_vocab_size", cfg.type_vocab_size);
    get_int("vocab_size", cfg.vocab_size);

    auto it_eps = root.obj.find("layer_norm_eps");
    if (it_eps != root.obj.end() && it_eps->second.kind == JsonVal::J_NUM) {
        cfg.layer_norm_eps = static_cast<float>(it_eps->second.num);
    }

    // Load special token IDs from tokenizer_config.json (added_tokens_decoder) if present
    cfg.special_token_ids.clear();
    std::string tok_cfg_str;
    std::string ignored_err;
    if (read_text_file(model_dir + "/tokenizer_config.json", tok_cfg_str, ignored_err)) {
        JsonVal troot;
        JsonParser tparser(tok_cfg_str.data(), tok_cfg_str.size());
        if (tparser.parse(troot, ignored_err) && troot.kind == JsonVal::J_OBJ) {
            auto it_dec = troot.obj.find("added_tokens_decoder");
            if (it_dec != troot.obj.end() && it_dec->second.kind == JsonVal::J_OBJ) {
                for (const auto& kv : it_dec->second.obj) {
                    if (kv.second.kind == JsonVal::J_OBJ) {
                        auto it_sp = kv.second.obj.find("special");
                        if (it_sp != kv.second.obj.end() && it_sp->second.kind == JsonVal::J_BOOL && it_sp->second.b) {
                            cfg.special_token_ids.push_back(std::atoi(kv.first.c_str()));
                        }
                    }
                }
            }
        }
    }
    if (cfg.special_token_ids.empty()) {
        cfg.special_token_ids = {0, 100, 101, 102, 103};
    } else {
        std::sort(cfg.special_token_ids.begin(), cfg.special_token_ids.end());
        cfg.special_token_ids.erase(
            std::unique(cfg.special_token_ids.begin(), cfg.special_token_ids.end()),
            cfg.special_token_ids.end());
    }
    return true;
}

}  // namespace sce
