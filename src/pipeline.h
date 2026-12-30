#pragma once
// pipeline.h: YuE2 generation pipeline
//
// Turns one request into tracks: a symbolic plan, a semantic token stream,
// the acoustic flow matching solved from the AR prefix cache, and the VAE
// decode to 48 kHz stereo, for every song of the batch and every noise
// variation of a song.
//
// The modules come from a ModelStore: the AR half for the two token stages,
// the NAR half and the VAE for the synthesis, required per stage and
// released after it, so the store can keep one half in VRAM at a time. The
// KV cache belongs to the pipeline: the NAR reads the cache the AR decode
// left complete, end token included, so a generated song that fits one
// chunk never prefills, and the cache outlives both halves. It lives for
// one generate under the strict policy, so the GPU is empty between
// requests, and stays under --keep-loaded. The adapters of a request merge
// into the halves at load, a half under another adapter list being another
// module of the store.

#include "audio-resample.h"
#include "generate.h"
#include "model-store.h"
#include "nar.h"
#include "request.h"
#include "score-check.h"
#include "score-wordless.h"
#include "timer.h"
#include "torch-cpu-rng.h"
#include "vae-enc.h"
#include "vae.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#define YUE2_SAMPLE_RATE 48000
#define YUE2_FRAME_RATE  25
#define YUE2_LATENT_DIM  64
#define YUE2_HOP         1920

// VRAM and compatibility knobs. The store policy decides which half stays
// resident; max_seq and max_batch size the cache, which the pipeline owns
// and never evicts.
struct Yue2PipelineParams {
    int  max_seq    = 0;                 // 0 = model context, the whole 24576
    int  max_batch  = 1;                 // song batch limit, one KV set per song, two under guidance
    bool no_fa      = false;             // disable flash attention
    bool kv_q8      = false;             // Q8_0 KV cache, about half the F16 one; needs flash attention on a GPU
    bool clamp_fp16 = false;             // clamp hidden states on sub-Ampere CUDA
    int  vae_core   = 512;               // VAE tile core frames
    int  vae_halo   = 16;                // VAE tile halo frames
    int  nar_chunk  = 0;                 // acoustic chunk frame cap, 0 = what the context holds
    int  nar_halo   = 0;                 // frames a later chunk solves before its fade and drops, 0 = the fade alone

    const char * vae_decoder = nullptr;  // a GGUF holding a decoder alone, used to decode; the VAE GGUF keeps encoding

    const char * dump_dir = nullptr;     // probe dumps of the first track for the cossim harness
};

struct Yue2Pipeline {
    ModelStore *       store = nullptr;   // borrowed, owned by the tool
    std::string        model_path;        // the backbone GGUF, both halves and the tokenizer
    std::string        vae_path;
    std::string        transcriber_path;  // the SheetSage2 GGUF, empty without one
    std::string        tokenizer_path;    // the audio tokenizer GGUF, empty without one
    std::string        adapters_dir;      // where request adapter names resolve, empty without one
    std::string        companion_path;    // decoder adapter merged at scale 1 under every NAR load, empty without one
    Yue2PipelineParams params;
    DebugDumper        dumper;

    // The adapters of the running request, per half, as the store keys them
    std::vector<AdapterSpec> ar_adapters;
    std::vector<AdapterSpec> nar_adapters;

    // The cache, bound at configure to its config and to the shared backend,
    // held for the process lifetime. Each stage sizes it to what the request
    // needs, never past context: the model context or the max_seq override.
    Qw3lmKvCache kv;
    BackendPair  kv_backend;
    int          context    = 0;
    bool         configured = false;
};

struct Yue2Song {
    std::string        score;      // ABC of the plan, empty in off mode
    std::vector<int>   tokens;     // semantic stream, codec values
    std::vector<float> latents;    // acoustic latents, [T_lat, 64] time major
    std::vector<float> audio;      // planar stereo, [2, T_audio]
    int                T_audio;    // samples per channel
    int                T_lat;      // semantic frames
    bool               truncated;  // a stage hit its budget before its end token
};

// Parses the CSV interchange of a semantic stream
static bool pipeline_parse_tokens(const std::string & csv, std::vector<int> * out) {
    out->clear();
    const char * p = csv.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') {
            p++;
        }
        if (!*p) {
            break;
        }
        char * end   = nullptr;
        long   value = strtol(p, &end, 10);
        if (end == p || value < 0 || value >= YUE2_CODEC_SIZE) {
            fprintf(stderr, "[Pipeline] FATAL: semantic token outside [0, %d)\n", YUE2_CODEC_SIZE);
            return false;
        }
        out->push_back((int) value);
        p = end;
    }
    return !out->empty();
}

// Writes the CSV interchange of a semantic stream
static std::string pipeline_format_tokens(const std::vector<int> & tokens) {
    std::string csv;
    for (size_t i = 0; i < tokens.size(); i++) {
        csv += (i ? "," : "") + std::to_string(tokens[i]);
    }
    return csv;
}

// Record the paths and the knobs, load the tokenizer, read the backbone
// config the cache is sized from. No GPU module loads here, the first
// generate requires them and allocates the cache.
static bool pipeline_configure(Yue2Pipeline *             p,
                               const char *               model_path,
                               const char *               vae_path,
                               const Yue2PipelineParams & params) {
    p->model_path = model_path;
    p->vae_path   = vae_path;
    p->params     = params;
    debug_init(&p->dumper, params.dump_dir);
    if (params.no_fa) {
        fprintf(stderr, "[Pipeline] Flash attention disabled\n");
    }
    if (params.clamp_fp16) {
        fprintf(stderr, "[Pipeline] FP16 clamp enabled\n");
    }
    if (!store_bpe(p->store, model_path)) {
        return false;
    }

    Qwen3LMConfig cfg;
    if (!qw3lm_read_config(model_path, &cfg)) {
        return false;
    }
    if (params.max_seq > 0) {
        cfg.max_seq_len = params.max_seq;
    }
    p->context    = cfg.max_seq_len;
    p->kv_backend = backend_init("KV");
    qw3lm_kv_init(&p->kv, cfg, p->kv_backend.backend);
    if (params.kv_q8) {
        if (params.no_fa || !p->kv_backend.has_gpu) {
            fprintf(stderr, "[Pipeline] Q8_0 KV cache needs flash attention on a GPU: the cache stays F16\n");
        } else if (cfg.head_dim % (int) ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
            fprintf(stderr, "[Pipeline] Q8_0 KV cache needs a head size in blocks of %d: the cache stays F16\n",
                    (int) ggml_blck_size(GGML_TYPE_Q8_0));
        } else {
            p->kv.type = GGML_TYPE_Q8_0;
        }
    }
    p->configured = true;
    return true;
}

static void pipeline_free(Yue2Pipeline * p) {
    if (!p->configured) {
        return;
    }
    qw3lm_kv_free(&p->kv);
    backend_release(p->kv_backend.backend, p->kv_backend.cpu_backend);
    p->configured = false;
}

// Splits the adapters of a request into the two halves. An adapter that holds
// nothing for a half, or has a zero scale there, stays out of that half's
// list, so changing it never reloads the other half. The companion leads the
// NAR list of every request: request adapters were trained on top of it.
static bool pipeline_resolve_adapters(const Yue2Pipeline *       p,
                                      const Yue2Request &        r,
                                      std::vector<AdapterSpec> * ar,
                                      std::vector<AdapterSpec> * nar,
                                      std::string *              error) {
    ar->clear();
    nar->clear();
    if (!p->companion_path.empty() && r.companion_scale != 0.0f) {
        nar->push_back({ p->companion_path, r.companion_scale });
    }
    for (const auto & a : r.adapters) {
        std::string path;
        if (!adapter_resolve(p->adapters_dir, a.name, &path)) {
            *error = p->adapters_dir.empty() ? "adapters need --adapters <dir>" : "unknown adapter " + a.name;
            return false;
        }
        AdapterInfo info = adapter_inspect(path);
        if (!info.ok) {
            *error = info.error;
            return false;
        }
        float ar_scale  = std::isnan(a.ar_scale) ? a.scale : a.ar_scale;
        float nar_scale = std::isnan(a.nar_scale) ? a.scale : a.nar_scale;
        if (!p->companion_path.empty() && adapter_same_weights(path, p->companion_path)) {
            // the request's strength for the companion, and still one merge
            fprintf(stderr, "[Pipeline] %s is the companion: merged once at scale %.2f\n", a.name.c_str(),
                    (double) nar_scale);
            if (!nar->empty() && nar->front().path == p->companion_path) {
                nar->erase(nar->begin());
            }
            if (nar_scale != 0.0f) {
                nar->insert(nar->begin(), { p->companion_path, nar_scale });
            }
            continue;
        }
        if (info.ar_keys > 0 && ar_scale != 0.0f) {
            ar->push_back({ path, ar_scale });
        }
        if (info.nar_keys > 0 && nar_scale != 0.0f) {
            nar->push_back({ path, nar_scale });
        }
    }
    return true;
}

// Require helpers: one place builds the store key of each module from the
// configured paths, and applies the runtime knobs after every require
// (idempotent on cache hits). The NAR bakes them into its graph at build
// time, the LM reads them at every forward.
static Qwen3LM * require_lm(Yue2Pipeline * p) {
    ModelKey  k = { MODEL_LM, p->model_path, p->ar_adapters };
    Qwen3LM * m = store_require_lm(p->store, k);
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
        m->clamp_fp16     = p->params.clamp_fp16;
    }
    return m;
}

static Yue2NAR * require_nar(Yue2Pipeline * p) {
    ModelKey  k = { MODEL_NAR, p->model_path, p->nar_adapters };
    Yue2NAR * m = store_require_nar(p->store, k);
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
        m->clamp_fp16     = p->params.clamp_fp16;
    }
    return m;
}

static VAEGGML * require_vae(Yue2Pipeline * p) {
    ModelKey k = { MODEL_VAE, p->params.vae_decoder ? std::string(p->params.vae_decoder) : p->vae_path, {} };
    return store_require_vae(p->store, k);
}

static VAEEncoder * require_vae_enc(Yue2Pipeline * p) {
    ModelKey k = { MODEL_VAE_ENC, p->vae_path, {} };
    return store_require_vae_enc(p->store, k);
}

// Latents [T_lat, 64] time major to 48 kHz planar stereo [2, T_audio]
static bool pipeline_decode(Yue2Pipeline *       p,
                            VAEGGML *            vae,
                            const float *        latents,
                            int                  T_lat,
                            std::vector<float> * audio,
                            int *                T_audio,
                            bool (*cancelled)(void *),
                            void * cancel_data) {
    int max_T_audio = T_lat * YUE2_HOP;
    audio->assign((size_t) 2 * max_T_audio, 0.0f);
    *T_audio = vae_ggml_decode_tiled(vae, latents, T_lat, audio->data(), max_T_audio, p->params.vae_core,
                                     p->params.vae_halo, cancelled, cancel_data);
    if (*T_audio < 0) {
        return false;
    }
    audio->resize((size_t) 2 * *T_audio);
    return true;
}

// A recording to its latents: planar stereo at any rate, each channel
// resampled to 48 kHz, through the VAE encoder; [T_lat, 64] time major
static bool pipeline_encode(Yue2Pipeline *       p,
                            const float *        planar,
                            int                  T,
                            int                  sr,
                            std::vector<float> * latents,
                            int *                T_lat) {
    int                T_audio = T;
    std::vector<float> channels[2];
    for (int c = 0; c < 2; c++) {
        if (sr == YUE2_SAMPLE_RATE) {
            channels[c].assign(planar + (size_t) c * T, planar + (size_t) (c + 1) * T);
            continue;
        }
        float * rs = audio_resample(planar + (size_t) c * T, T, sr, YUE2_SAMPLE_RATE, 1, &T_audio);
        if (!rs) {
            return false;
        }
        channels[c].assign(rs, rs + T_audio);
        free(rs);
    }
    std::vector<float> interleaved((size_t) 2 * T_audio);
    for (int t = 0; t < T_audio; t++) {
        interleaved[(size_t) 2 * t]     = channels[0][(size_t) t];
        interleaved[(size_t) 2 * t + 1] = channels[1][(size_t) t];
    }
    VAEEncoder * enc = require_vae_enc(p);
    if (!enc) {
        return false;
    }
    ModelHandle hold(p->store, enc);
    int         max_T_lat = T_audio / YUE2_HOP + 1;
    latents->assign((size_t) max_T_lat * YUE2_LATENT_DIM, 0.0f);
    *T_lat = vae_enc_encode_tiled(enc, interleaved.data(), T_audio, latents->data(), max_T_lat, p->params.vae_core,
                                  p->params.vae_halo);
    if (*T_lat < 0) {
        return false;
    }
    latents->resize((size_t) *T_lat * YUE2_LATENT_DIM);
    return true;
}

static AudioTokenizer * require_atok(Yue2Pipeline * p) {
    ModelKey         k = { MODEL_ATOK, p->tokenizer_path, {} };
    AudioTokenizer * m = store_require_atok(p->store, k);
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
    }
    return m;
}

static SheetSage2 * require_ss2(Yue2Pipeline * p) {
    ModelKey     k = { MODEL_SS2, p->transcriber_path, {} };
    SheetSage2 * m = store_require_ss2(p->store, k);
    if (m) {
        m->use_flash_attn = m->use_flash_attn && !p->params.no_fa;
    }
    return m;
}

// A recording to its ABC score, the chord symbols dropped when only the
// melody is wanted. The transcriber holds the GPU for the call and steps
// aside after it like the other stages.
static bool pipeline_transcribe(Yue2Pipeline * p,
                                const float *  audio,
                                int            n_samples,
                                bool           melody_only,
                                std::string *  abc,
                                std::string *  error) {
    SheetSage2 * m = require_ss2(p);
    if (!m) {
        *error = "transcriber unavailable";
        return false;
    }
    ModelHandle hold(p->store, m);
    return ss2_transcribe(m, audio, n_samples, melody_only, abc, error, &p->dumper);
}

// Size the cache for a stage that prefills from position 0. The capacity is
// padded like the attention window, so every padded read spans what it did
// over the full context and the output does not change.
static void pipeline_kv_capacity(Yue2Pipeline * p, int need) {
    int padded = (int) GGML_PAD(need, 256);
    qw3lm_kv_capacity(&p->kv, padded < p->context ? padded : p->context);
}

// A recording to its semantic codes, the stream a replay renders. The
// tokenizer holds the GPU for the call and steps aside after it.
static bool pipeline_tokenize(Yue2Pipeline *     p,
                              const float *      audio,
                              int                n_samples,
                              std::vector<int> * codes,
                              std::string *      error) {
    AudioTokenizer * m = require_atok(p);
    if (!m) {
        *error = "audio tokenizer unavailable";
        return false;
    }
    ModelHandle hold(p->store, m);
    if (!atok_tokenize(m, audio, n_samples, codes, &p->dumper)) {
        *error = "tokenization failed";
        return false;
    }
    return true;
}

// The cache of one generate: the stages grow it to the sets they need, a
// replay to the one set its prefill fills. Freed on every exit under the
// strict policy, kept under the other.
struct KvScope {
    Yue2Pipeline * p;

    ~KvScope() {
        if (store_policy(p->store) == EVICT_STRICT) {
            qw3lm_kv_free(&p->kv);
        }
    }
};

// The codes of a continuation: the section [source_start, source_end) of
// the source stream opens the song, the AR writes on behind the prompt and
// it until the requested length or its end token. The whole song is then
// rendered like a generated one, the section included.
static bool pipeline_continue_codes(Yue2Pipeline *           p,
                                    Qwen3LM *                lm,
                                    const Yue2Request &      r,
                                    const std::vector<int> & prompt,
                                    const std::vector<int> * negative,
                                    float                    guidance,
                                    Yue2Generation *         codes,
                                    bool (*cancelled)(void *),
                                    void * cancel_data) {
    std::vector<int> values;
    if (!pipeline_parse_tokens(r.source_tokens, &values)) {
        return false;
    }
    const int T_src = (int) values.size();
    const int a     = std::clamp((int) lroundf(r.source_start * YUE2_FRAME_RATE), 0, T_src);
    const int b     = r.source_end < 0.0f ? T_src : std::clamp((int) lroundf(r.source_end * YUE2_FRAME_RATE), 0, T_src);
    if (b <= a) {
        fprintf(stderr, "[Continue] FATAL: empty source section %.2f s .. %.2f s\n", (double) r.source_start,
                (double) r.source_end);
        return false;
    }

    // The requested length counts the section, the stage keeps its own cap
    Yue2Sampling sampling = r.semantic_sampling;
    int          budget   = sampling.max_tokens - (b - a);
    if (r.duration > 0.0f) {
        budget = std::min(budget, (int) (r.duration * (float) YUE2_FRAME_RATE) - (b - a));
    }
    if (budget < 1) {
        fprintf(stderr, "[Continue] FATAL: nothing left to write after the %d frames of the section\n", b - a);
        return false;
    }
    sampling.max_tokens = budget;
    sampling.min_tokens = std::min(sampling.min_tokens, budget);
    fprintf(stderr, "[Continue] Source %d frames, section [%d, %d), budget %d\n", T_src, a, b, budget);

    std::vector<int> section((size_t) (b - a));
    for (int f = a; f < b; f++) {
        section[(size_t) (f - a)] = values[(size_t) f] + YUE2_CODEC_OFFSET;
    }
    std::vector<std::vector<int>> prefixes(1, prompt), negatives;
    prefixes[0].insert(prefixes[0].end(), section.begin(), section.end());
    if (negative) {
        negatives.assign(1, *negative);
        negatives[0].insert(negatives[0].end(), section.begin(), section.end());
    }
    pipeline_kv_capacity(p, (int) prompt.size() + 2 * ((b - a) + budget) + 3);
    std::vector<Yue2Generation> drawn;
    if (!yue2_generate(lm, &p->kv, prefixes, negatives, guidance, sampling, r.lm_seed, YUE2_PHASE_SEMANTIC, &drawn,
                       cancelled, cancel_data)) {
        return false;
    }
    codes->tokens = section;
    codes->tokens.insert(codes->tokens.end(), drawn[0].tokens.begin(), drawn[0].tokens.end());
    codes->truncated = drawn[0].truncated;
    return true;
}

// Byte offset of codepoint cp in UTF-8 text, or -1 past its end.
static int64_t pipeline_cp_to_byte(const std::string & text, int64_t cp) {
    int64_t n = 0;
    size_t  i = 0;
    while (n < cp && i < text.size()) {
        const unsigned char c = (unsigned char) text[i];
        i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        n++;
    }
    return n == cp && i <= text.size() ? (int64_t) i : -1;
}

// The prompt rows of every scheduled lyric section. The prompt opens with EOD,
// then the request text, whose lyrics end one newline before its end; a token's
// bytes come from decoding it alone, byte-level BPE making them add up to the text.
static bool pipeline_lyric_mask(const BPETokenizer * tok, const Yue2Request & r, Yue2Cot cot, Yue2PromptMask * out) {
    const Yue2LyricSchedule & sc   = r.lyric_schedule;
    const std::string         text = yue2_request_text(cot, r.style, r.lyrics);
    const std::vector<int>    ids  = bpe_encode(tok, text);
    std::vector<int64_t>      ends(ids.size());
    int64_t                   at = 0;
    for (size_t k = 0; k < ids.size(); k++) {
        at += (int64_t) bpe_decode(tok, { ids[k] }).size();
        ends[k] = at;
    }
    if (at != (int64_t) text.size()) {
        fprintf(stderr, "[Pipeline] FATAL: lyric_schedule: the prompt tokens do not add up to its text\n");
        return false;
    }
    const int64_t lyrics_at = (int64_t) (text.size() - r.lyrics.size() - 1);
    out->start_sec.clear();
    out->rows.clear();
    for (size_t s = 0; s < sc.sections.size(); s++) {
        const int64_t b0 = pipeline_cp_to_byte(r.lyrics, sc.sections[s].lyric_c0);
        const int64_t b1 = pipeline_cp_to_byte(r.lyrics, sc.sections[s].lyric_c1);
        if (b0 < 0 || b1 <= b0) {
            fprintf(stderr, "[Pipeline] FATAL: lyric_schedule: section %zu lies outside the lyrics\n", s);
            return false;
        }
        int64_t first = -1, last = -1, begin = 0;
        for (size_t k = 0; k < ids.size(); k++) {
            if (begin < lyrics_at + b1 && ends[k] > lyrics_at + b0) {
                if (first < 0) {
                    first = (int64_t) k;
                }
                last = (int64_t) k;
            }
            begin = ends[k];
        }
        out->start_sec.push_back(sc.sections[s].start_sec);
        out->rows.push_back(first < 0 ? std::make_pair<int64_t, int64_t>(1, 1) : std::make_pair(first + 1, last + 2));
        fprintf(stderr, "[Pipeline] Lyric schedule: section %zu from %.2f s, prompt rows [%lld, %lld)\n", s,
                sc.sections[s].start_sec, (long long) out->rows.back().first, (long long) out->rows.back().second);
    }
    out->bias      = sc.bias;
    out->lead_sec  = sc.lead_sec;
    out->behind    = sc.behind;
    out->frame_sec = 1.0 / (double) YUE2_FRAME_RATE;
    return true;
}

// Renders lm_batch_size songs times synth_batch_size variations, song-major:
// track song * M + variation. Song i draws its tokens with lm_seed + i in
// KV set i, variation j draws its noise with seed + j, and the M variations
// of a song solve in one NAR graph over the set the AR left complete. With
// source_tokens, the song opens on the section of the source the request
// names and the AR writes on from it.
// `track_ready` is told of each track as soon as its audio stands, song by song, while the songs after it are still
// being made; it may take the track's audio and latents for itself.
static bool pipeline_generate(Yue2Pipeline *          p,
                              const Yue2Request &     r,
                              std::vector<Yue2Song> * songs,
                              bool (*cancelled)(void *)                       = nullptr,
                              void * cancel_data                              = nullptr,
                              void (*track_ready)(void *, size_t, Yue2Song &) = nullptr,
                              void * track_data                               = nullptr) {
    Timer   total_timer;
    Yue2Cot cot;
    if (!yue2_cot_parse(r.cot, &cot)) {
        fprintf(stderr, "[Pipeline] FATAL: cot must be full, melody or off\n");
        return false;
    }
    if (r.steps < 1 || r.lm_batch_size < 1 || r.synth_batch_size < 1) {
        fprintf(stderr, "[Pipeline] FATAL: steps and batch sizes must be positive\n");
        return false;
    }
    if (!yue2_sampling_valid(r.abc_sampling, "abc") || !yue2_sampling_valid(r.semantic_sampling, "semantic")) {
        return false;
    }
    if (r.plan_retries < 0 || r.plan_retries > 8) {
        fprintf(stderr, "[Pipeline] FATAL: plan_retries must be between 0 and 8\n");
        return false;
    }
    Yue2Solver solver;
    if (!yue2_solver_parse(r.solver, &solver)) {
        fprintf(stderr, "[Pipeline] FATAL: solver must be \"midpoint\" or \"ab2\", not \"%s\"\n", r.solver.c_str());
        return false;
    }
    if (r.abc_continue && (r.abc.empty() || r.cot == "off")) {
        fprintf(stderr, "[Pipeline] FATAL: abc_continue takes the opening of a score in melody or full mode\n");
        return false;
    }
    std::string adapter_error;
    if (!pipeline_resolve_adapters(p, r, &p->ar_adapters, &p->nar_adapters, &adapter_error)) {
        fprintf(stderr, "[Pipeline] FATAL: %s\n", adapter_error.c_str());
        return false;
    }

    KvScope kv_scope = { p };

    BPETokenizer * tok    = store_bpe(p->store, p->model_path.c_str());
    auto           encode = [tok](const std::string & text) {
        return bpe_encode(tok, text);
    };

    // A supplied stream is one song, the batch counter has nothing to draw:
    // rendered as it is, carried on from where it stops, or a source section
    // continued
    bool resume    = !r.semantic_tokens.empty() && r.continue_semantic_tokens;
    bool replay    = !r.semantic_tokens.empty() && !resume;
    bool continued = !r.source_tokens.empty();
    if (!r.semantic_tokens.empty() && continued) {
        fprintf(stderr, "[Pipeline] FATAL: semantic_tokens and source_tokens are exclusive\n");
        return false;
    }
    if ((replay || resume || continued) && r.lm_batch_size > 1) {
        fprintf(stderr, "[Pipeline] Supplied stream: lm_batch_size ignored\n");
    }
    const int B = replay || resume || continued ? 1 : r.lm_batch_size;
    const int M = r.synth_batch_size;

    // A supplied stream with no score renders without one, whatever the
    // mode: a score planned now is not the one the codes follow
    if ((replay || continued) && r.abc.empty()) {
        cot = YUE2_COT_OFF;
    }

    // Score per song: supplied by the caller, planned by the model, or absent
    std::vector<std::vector<int>> abc_ids(B);
    std::vector<std::string>      scores(B);
    std::vector<bool>             truncated(B, false);
    bool                          has_score = cot != YUE2_COT_OFF;
    bool                          planned   = has_score && (r.abc.empty() || r.abc_continue);

    // The AR half holds the GPU for the plan and the semantic stage, then
    // steps aside for the synthesis
    std::optional<ModelHandle> lm_hold;
    Qwen3LM *                  lm = nullptr;
    if (planned || !replay) {
        lm = require_lm(p);
        if (!lm) {
            return false;
        }
        lm_hold.emplace(p->store, lm);
    }
    if (has_score && !planned) {
        abc_ids.assign(B, encode(r.abc));
        scores.assign(B, r.abc);
    } else if (has_score) {
        std::vector<int> open = yue2_build_prompt_ids(encode, cot, r.style, r.lyrics, nullptr);
        // an opening to continue goes in after ABC_START, its end token left out
        std::vector<int> opening;
        if (r.abc_continue) {
            std::string text = r.abc;
            if (text.back() != '\n') {
                text += '\n';
            }
            opening = encode(text);
            open.insert(open.end(), opening.begin(), opening.end());
            fprintf(stderr, "[Pipeline] Score continues from an opening of %zu tokens\n", opening.size());
        }
        // A song carried on past the end of the score it was sung from: the
        // score goes on for the seconds asked for, at the pace it was sung
        Yue2Sampling abc_sampling = r.abc_sampling;
        if (resume && r.abc_continue) {
            std::vector<int> values;
            if (!pipeline_parse_tokens(r.semantic_tokens, &values)) {
                return false;
            }
            double sung  = (double) values.size() / (double) YUE2_FRAME_RATE;
            double extra = (double) r.duration - sung;
            if (sung > 0.0 && extra > 0.0) {
                int more                = (int) ((double) opening.size() / sung * extra) + 1;
                abc_sampling.min_tokens = std::max(abc_sampling.min_tokens, (int) opening.size() + more * 3 / 4);
                abc_sampling.max_tokens = std::max(abc_sampling.max_tokens, (int) opening.size() + more * 2);
                fprintf(stderr, "[Pipeline] Continue: the score goes on for %.1f s, %d to %d tokens\n", extra,
                        abc_sampling.min_tokens, abc_sampling.max_tokens);
            }
        }
        std::vector<Yue2Generation> plans;
        pipeline_kv_capacity(p, (int) open.size() + abc_sampling.max_tokens + 1);
        std::vector<std::string> texts;
        Yue2HarmonyPlan          harmony;
        if (r.harmony.active()) {
            texts   = bpe_decode_each(tok, YUE2_EOD);
            harmony = yue2_harmony_plan(r.harmony, &texts, YUE2_ABC_END);
            fprintf(stderr,
                    "[Harmony] %s strength=%.2f window=%d hold=%d outside=%.2f/%.2f section=%.2f/%d follow=%zu "
                    "chords=%zu\n",
                    r.harmony.by_root ? "root" : "spelling", (double) r.harmony.strength, r.harmony.window,
                    r.harmony.hold_limit, (double) r.harmony.outside_bonus, (double) r.harmony.outside_limit,
                    (double) r.harmony.section_strength, r.harmony.section_open, r.harmony.follow.size(),
                    r.harmony.progressions.size());
        }
        if (!yue2_generate(lm, &p->kv, std::vector<std::vector<int>>(B, open), {}, 1.0f, abc_sampling, r.lm_seed,
                           YUE2_PHASE_ABC, &plans, cancelled, cancel_data, nullptr, r.abc_continue ? &opening : nullptr,
                           r.harmony.active() ? &harmony : nullptr)) {
            return false;
        }
        for (int i = 0; i < B; i++) {
            abc_ids[i]          = plans[i].tokens;
            scores[i]           = bpe_decode(tok, abc_ids[i]);
            truncated[i]        = plans[i].truncated;
            // a plan nothing can be sung from is planned again on seeds no
            // other song of the batch draws, and stops the song before the
            // long stage once the retries are spent
            std::string problem = yue2_score_problem(scores[i]);
            for (int attempt = 1; !problem.empty() && attempt <= r.plan_retries; attempt++) {
                const int64_t seed = r.lm_seed + i + (int64_t) attempt * B;
                fprintf(stderr,
                        "[Pipeline] score of song %d cannot be sung: %s; planning it again with lm_seed %lld "
                        "(%d of %d)\n",
                        i + 1, problem.c_str(), (long long) seed, attempt, r.plan_retries);
                std::vector<Yue2Generation> again;
                if (!yue2_generate(lm, &p->kv, { open }, {}, 1.0f, abc_sampling, seed, YUE2_PHASE_ABC, &again,
                                   cancelled, cancel_data, nullptr, r.abc_continue ? &opening : nullptr,
                                   r.harmony.active() ? &harmony : nullptr)) {
                    return false;
                }
                abc_ids[i]   = again[0].tokens;
                scores[i]    = bpe_decode(tok, abc_ids[i]);
                truncated[i] = again[0].truncated;
                problem      = yue2_score_problem(scores[i]);
            }
            if (!problem.empty()) {
                // A plan the model simply would not give a header is salvaged by
                // writing the trained defaults in, rather than thrown away once
                // the retries are spent; a plan wrong in other ways still fails.
                std::string repaired = yue2_score_fill_header(scores[i]);
                if (repaired != scores[i]) {
                    // with the header filled in, what is still wrong is the reason, not the header
                    std::string left = yue2_score_problem(repaired);
                    if (left.empty()) {
                        fprintf(stderr,
                                "[Pipeline] score of song %d had no usable header; filled in M:/L:/K: defaults and "
                                "keeping it\n",
                                i + 1);
                        scores[i]  = repaired;
                        abc_ids[i] = bpe_encode(tok, repaired);
                    }
                    problem = left;
                }
            }
            if (!problem.empty()) {
                fprintf(stderr, "[Pipeline] score of song %d as written:\n%s\n", i + 1,
                        yue2_score_excerpt(scores[i], 800).c_str());
                fprintf(stderr, "[Pipeline] FATAL: the score the model wrote for song %d cannot be sung: %s. %s\n",
                        i + 1, problem.c_str(),
                        r.adapters.empty() ? "Draw another seed." :
                                             "Adapters past their limits on the score half do this: lower their "
                                             "strengths or draw another seed.");
                return false;
            }
            std::string quiet = yue2_score_silence_unsung(scores[i], r.lyrics);
            if (quiet != scores[i]) {
                fprintf(stderr, "[Pipeline] song %d: sections the lyrics leave without words keep the vocal voice resting\n",
                        i + 1);
                scores[i]  = quiet;
                abc_ids[i] = bpe_encode(tok, quiet);
            }
        }
    }

    std::vector<std::vector<int>> prefixes(B);
    for (int i = 0; i < B; i++) {
        prefixes[i] = yue2_build_prompt_ids(encode, cot, r.style, r.lyrics, has_score ? &abc_ids[i] : nullptr);
    }
    fprintf(stderr, "[Prompt] cot=%s, songs=%d, variations=%d, %zu tracks\n", has_score ? r.cot.c_str() : "off", B, M,
            (size_t) B * M);

    float                         guidance = r.cfg_scale < 0.0f ? yue2_default_guidance(cot) : r.cfg_scale;
    std::vector<std::vector<int>> negatives;
    if (guidance != 1.0f) {
        negatives.resize(B);
        for (int i = 0; i < B; i++) {
            negatives[i] = yue2_build_negative_ids(encode, cot, has_score ? &abc_ids[i] : nullptr);
        }
    }

    std::vector<Yue2Generation> codes(B);
    std::vector<int>            carried;
    if (resume) {
        std::vector<int> values;
        if (!pipeline_parse_tokens(r.semantic_tokens, &values)) {
            return false;
        }
        if (has_score && r.abc.empty()) {
            fprintf(stderr, "[Pipeline] FATAL: continuing a song needs the score it was sung from\n");
            return false;
        }
        carried.reserve(values.size());
        for (int value : values) {
            carried.push_back(value + YUE2_CODEC_OFFSET);
        }
        fprintf(stderr, "[Pipeline] Continue: %zu frames carried in (%.1f s)\n", carried.size(),
                (double) carried.size() / (double) YUE2_FRAME_RATE);
    }
    if (replay) {
        std::vector<int> values;
        if (!pipeline_parse_tokens(r.semantic_tokens, &values)) {
            return false;
        }
        codes[0].tokens.reserve(values.size());
        for (size_t i = 0; i < values.size(); i++) {
            codes[0].tokens.push_back(values[i] + YUE2_CODEC_OFFSET);
        }
        codes[0].truncated = false;
        fprintf(stderr, "[Pipeline] Replay: %zu frames supplied\n", codes[0].tokens.size());
        pipeline_kv_capacity(p, (int) prefixes[0].size() + 2 * (int) values.size() + 3);
    } else if (continued) {
        if (!pipeline_continue_codes(p, lm, r, prefixes[0], negatives.empty() ? nullptr : &negatives[0], guidance,
                                     &codes[0], cancelled, cancel_data)) {
            return false;
        }
    } else {
        // The requested length caps the budget of the stage, never raises it
        Yue2Sampling semantic = r.semantic_sampling;
        int          budget   = (int) (r.duration * (float) YUE2_FRAME_RATE);
        if (budget > 0 && budget < semantic.max_tokens) {
            fprintf(stderr, "[AR] Frame budget clamped to %d by the requested duration (%.1f s)\n", budget,
                    (double) r.duration);
            semantic.max_tokens = budget;
            if (semantic.min_tokens > semantic.max_tokens) {
                semantic.min_tokens = semantic.max_tokens;
            }
        }
        // A budget the context cannot hold after the prompt and the score
        // shrinks to the room left: the song ends there, truncated
        for (int i = 0; i < B; i++) {
            int longest = (int) prefixes[i].size();
            if (!negatives.empty() && (int) negatives[i].size() > longest) {
                longest = (int) negatives[i].size();
            }
            int room = p->context - longest - 1;
            if (room >= semantic.max_tokens) {
                continue;
            }
            if (room < std::max(1, semantic.min_tokens)) {
                fprintf(stderr,
                        "[Pipeline] FATAL: the prompt and the score take %d of the model's %d tokens, so a song can "
                        "last %.0f s and %.0f s were asked for\n",
                        longest, p->context, room > 0 ? room / (double) YUE2_FRAME_RATE : 0.0,
                        std::max(1, semantic.min_tokens) / (double) YUE2_FRAME_RATE);
                return false;
            }
            fprintf(stderr, "[AR] Frame budget clamped to %d by the KV cache (prompt %d tokens)\n", room, longest);
            semantic.max_tokens = room;
        }
        if (resume && (int) carried.size() >= semantic.max_tokens) {
            fprintf(stderr, "[Pipeline] FATAL: the song already has %zu frames, the length asked for holds %d\n",
                    carried.size(), semantic.max_tokens);
            return false;
        }
        // The sets outlive the stage: a song that fits takes its acoustic
        // chunk whole, the prefix, its frames twice over and three markers
        int need = 0;
        for (int i = 0; i < B; i++) {
            int longest = (int) prefixes[i].size();
            if (!negatives.empty() && (int) negatives[i].size() > longest) {
                longest = (int) negatives[i].size();
            }
            int semantic_need = longest + semantic.max_tokens + 1;
            int acoustic_need = (int) prefixes[i].size() + 2 * semantic.max_tokens + 3;
            need              = std::max(need, std::max(semantic_need, acoustic_need));
        }
        pipeline_kv_capacity(p, need);
        Yue2PromptMask lyric_mask;
        if (r.lyric_schedule.on) {
            const char * why = guidance != 1.0f            ? "needs cfg_scale 1" :
                               !has_score || r.abc.empty() ? "needs a supplied score" :
                                                             nullptr;
            if (why) {
                fprintf(stderr, "[Pipeline] FATAL: lyric_schedule %s\n", why);
                return false;
            }
            if (!pipeline_lyric_mask(tok, r, cot, &lyric_mask)) {
                return false;
            }
        }
        // a carried stream is prefilled behind the prompt on every set
        std::vector<std::vector<int>> ar_prefixes  = prefixes;
        std::vector<std::vector<int>> ar_negatives = negatives;
        for (auto & prefix : ar_prefixes) {
            prefix.insert(prefix.end(), carried.begin(), carried.end());
        }
        for (auto & negative : ar_negatives) {
            negative.insert(negative.end(), carried.begin(), carried.end());
        }
        if (!yue2_generate(lm, &p->kv, ar_prefixes, ar_negatives, guidance, semantic, r.lm_seed, YUE2_PHASE_SEMANTIC,
                           &codes, cancelled, cancel_data, r.lyric_schedule.on ? &lyric_mask : nullptr,
                           resume ? &carried : nullptr)) {
            return false;
        }
    }

    // Acoustic chunks: the context holds the prefix, the codes of the chunk
    // and their latent block twice over, once as tokens and once as frames
    const int context = p->kv.cfg.max_seq_len;
    int       row0, rows;
    yue2_phase_rows(YUE2_PHASE_SEMANTIC, &row0, &rows);
    std::vector<float> probe((size_t) rows);
    std::vector<int>   chunk_sizes(B);

    songs->assign((size_t) B * M, {});
    for (int i = 0; i < B; i++) {
        int T_lat = (int) codes[i].tokens.size();
        if (T_lat < 1) {
            fprintf(stderr, "[Pipeline] FATAL: empty semantic stream\n");
            return false;
        }
        chunk_sizes[i] = (context - (int) prefixes[i].size() - 3) / 2;
        if (chunk_sizes[i] < 1) {
            fprintf(stderr, "[Pipeline] FATAL: prefix %zu leaves no acoustic context in %d\n", prefixes[i].size(),
                    context);
            return false;
        }
        if (p->params.nar_chunk > 0 && chunk_sizes[i] > p->params.nar_chunk) {
            chunk_sizes[i] = p->params.nar_chunk;
        }
        for (int j = 0; j < M; j++) {
            Yue2Song & song = (*songs)[(size_t) i * M + j];
            song.score      = scores[i];
            song.T_lat      = T_lat;
            song.truncated  = truncated[i] || codes[i].truncated;
            song.tokens.reserve(codes[i].tokens.size());
            for (size_t k = 0; k < codes[i].tokens.size(); k++) {
                song.tokens.push_back(codes[i].tokens[k] - YUE2_CODEC_OFFSET);
            }
            // The noise of a variation is drawn once for the whole song, each
            // chunk taking its view
            song.latents.assign((size_t) T_lat * YUE2_LATENT_DIM, 0.0f);
            torch_cpu_randn((uint64_t) (r.seed + j), song.latents.data(), (int64_t) song.latents.size());
        }
    }

    // A generated song spanning several chunks has its first one sealed while
    // the AR half still holds the GPU: the set carries the whole stream, the
    // end token takes the row that closes the chunk
    if (!replay) {
        for (int i = 0; i < B; i++) {
            if ((int) codes[i].tokens.size() > chunk_sizes[i]) {
                int end = YUE2_MUSIC_END;
                qw3lm_kv_trim(&p->kv, i, (int) prefixes[i].size() + chunk_sizes[i]);
                qw3lm_forward(lm, &p->kv, &end, 1, i, probe.data(), row0, rows);
            }
        }
    }
    lm_hold.reset();

    std::vector<float> block;
    DebugDumper        quiet;
    debug_init(&quiet, nullptr);

    // The NAR stays resident across songs and chunks, and steps aside for
    // the prefill of a chunk
    std::optional<ModelHandle> nar_hold;
    Yue2NAR *                  nar = nullptr;
    if (!qw3lm_kv_sets(&p->kv, 1)) {
        return false;
    }
    float seconds = 0.0f;
    for (int i = 0; i < B; i++) {
        const int prefix_len = (int) prefixes[i].size();
        const int chunk_size = chunk_sizes[i];
        const int T_lat      = (int) codes[i].tokens.size();
        // A chunk after the first begins `overlap` frames before the one ahead of it ends, solves them again from
        // the same noise and fades into them, so the song does not break where one chunk meets the next
        const int overlap    = T_lat > chunk_size ? std::min(chunk_size / 4, 2 * YUE2_FRAME_RATE) : 0;
        // A halo lets a later chunk hear the song for longer before the fade: it solves `lead` frames that were
        // already solved, keeps only the last `overlap` of them for the fade and drops the rest
        const int lead       = T_lat > chunk_size ? std::max(overlap, std::min(p->params.nar_halo, chunk_size / 2)) : 0;
        const int stride     = chunk_size - lead;
        const int chunks     = T_lat <= chunk_size ? 1 : 1 + (T_lat - chunk_size + stride - 1) / stride;
        fprintf(stderr, "[NAR] Song %d: %d frames (%.1f s), prefix %d, %d chunk%s of %d, %d variation%s\n", i, T_lat,
                (float) T_lat / (float) YUE2_FRAME_RATE, prefix_len, chunks, chunks > 1 ? "s" : "", chunk_size, M,
                M > 1 ? "s" : "");
        std::vector<std::vector<float>> noise;
        if (chunks > 1) {
            for (int j = 0; j < M; j++) {
                noise.push_back((*songs)[(size_t) i * M + j].latents);
            }
        }
        for (int chunk = 0, start = 0; chunk < chunks; chunk++, start += stride) {
            Timer chunk_timer;
            int   frames = T_lat - start < chunk_size ? T_lat - start : chunk_size;
            int   ar_len = prefix_len + frames + 1;

            // The chunk sequence is the prefix, the codes of the chunk and the
            // end token. Its head already sits in the set, the whole prefix
            // from the second chunk on and the sealed sequence of a generated
            // song for the first one, so only the tail is forwarded and its
            // logits go nowhere.
            std::vector<int> sequence = prefixes[i];
            sequence.insert(sequence.end(), codes[i].tokens.begin() + start, codes[i].tokens.begin() + start + frames);
            sequence.push_back(YUE2_MUSIC_END);
            const int kept = start > 0 ? prefix_len : (replay ? 0 : ar_len);
            if (kept < ar_len) {
                nar_hold.reset();
                nar                = nullptr;
                Qwen3LM * lm_chunk = require_lm(p);
                if (!lm_chunk) {
                    return false;
                }
                ModelHandle lm_chunk_hold(p->store, lm_chunk);
                qw3lm_kv_trim(&p->kv, i, kept);
                qw3lm_forward(lm_chunk, &p->kv, sequence.data() + kept, ar_len - kept, i, probe.data(), row0, rows);
            }
            if (!nar) {
                nar = require_nar(p);
                if (!nar) {
                    return false;
                }
                nar_hold.emplace(p->store, nar);
            }

            // The first chunk of the first song feeds the cossim harness: the
            // sequence the latent block attends to, then the solver probes
            const DebugDumper * dbg = i == 0 && start == 0 ? &p->dumper : &quiet;
            if (dbg->enabled) {
                std::vector<float> ids = debug_ids(sequence);
                debug_dump_1d(dbg, "ar_ids", ids.data(), (int) ids.size());
            }

            // The M variations of the chunk solve side by side
            size_t span = (size_t) frames * YUE2_LATENT_DIM;
            block.resize(span * M);
            for (int j = 0; j < M; j++) {
                const float * from =
                    chunks > 1 ? noise[(size_t) j].data() : (*songs)[(size_t) i * M + j].latents.data();
                memcpy(block.data() + span * j, from + (size_t) start * YUE2_LATENT_DIM, span * sizeof(float));
            }
            if (!nar_solve(nar, &p->kv, block.data(), frames, M, ar_len, i, r.steps, dbg, cancelled, cancel_data,
                           solver)) {
                return false;
            }
            const int fade    = chunk > 0 ? overlap : 0;
            const int dropped = chunk > 0 ? lead - overlap : 0;
            for (int j = 0; j < M; j++) {
                float * to = (*songs)[(size_t) i * M + j].latents.data() + (size_t) (start + dropped) * YUE2_LATENT_DIM;
                const float * solved = block.data() + span * j + (size_t) dropped * YUE2_LATENT_DIM;
                for (int t = 0; t < fade; t++) {
                    const float w = ((float) t + 0.5f) / (float) fade;
                    for (int d = 0; d < YUE2_LATENT_DIM; d++) {
                        const size_t k = (size_t) t * YUE2_LATENT_DIM + d;
                        to[k]          = (1.0f - w) * to[k] + w * solved[k];
                    }
                }
                memcpy(to + (size_t) fade * YUE2_LATENT_DIM, solved + (size_t) fade * YUE2_LATENT_DIM,
                       (size_t) (frames - dropped - fade) * YUE2_LATENT_DIM * sizeof(float));
            }
            fprintf(stderr, "[NAR] Song %d chunk %d/%d: %d frames, cache %d rows, %d forwarded, %.1f s\n", i, chunk + 1,
                    chunks, frames, ar_len, ar_len - kept, chunk_timer.ms() / 1000.0);
        }

        // A song is decoded as soon as its latents stand, so the first of several is heard while the rest are made.
        // The NAR lets go first: where the store keeps one group on the card, the VAE takes its place.
        nar_hold.reset();
        nar           = nullptr;
        VAEGGML * vae = require_vae(p);
        if (!vae) {
            return false;
        }
        ModelHandle vae_hold(p->store, vae);
        for (int j = 0; j < M; j++) {
            const size_t t    = (size_t) i * M + j;
            Yue2Song &   song = (*songs)[t];
            fprintf(stderr, "[VAE] Track %zu/%zu: song %d variation %d\n", t + 1, songs->size(), i, j);
            float_stats_print("[NAR] Check", "song latents after the chunks",
                              float_stats(song.latents.data(), song.latents.size()));
            if (!pipeline_decode(p, vae, song.latents.data(), song.T_lat, &song.audio, &song.T_audio, cancelled,
                                 cancel_data)) {
                return false;
            }
            if (t == 0 && p->dumper.enabled) {
                // Interleaved [T_audio, 2] like the torch reference dump
                std::vector<float> interleaved((size_t) 2 * song.T_audio);
                for (int k = 0; k < song.T_audio; k++) {
                    interleaved[(size_t) 2 * k]     = song.audio[(size_t) k];
                    interleaved[(size_t) 2 * k + 1] = song.audio[(size_t) song.T_audio + k];
                }
                debug_dump_2d(&p->dumper, "vae_audio", interleaved.data(), song.T_audio, 2);
            }
            seconds += (float) song.T_audio / (float) YUE2_SAMPLE_RATE;
            if (track_ready) {
                track_ready(track_data, t, song);
            }
        }
    }

    fprintf(stderr, "[Pipeline] Done: %zu tracks, %.1f s of audio in %.1f s (%.1fx realtime)\n", songs->size(), seconds,
            total_timer.ms() / 1000.0, seconds / (float) (total_timer.ms() / 1000.0));
    return true;
}
