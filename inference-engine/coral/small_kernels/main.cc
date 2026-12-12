// The whole model: prefill the mailbox's prompt in blocks of kBlockTokens,
// then greedy decode, one token per step. mcycle is read after every kernel
// (7 per layer, 1 per embedding, 2 per lm_head step).
//
// E2E_PROMPT / E2E_NEW_TOKENS set the mailbox's default request.
// E2E_START_POS=N skips prefill and decodes at position N, as if the KV cache
// already held N positions.

#include "common.hpp"

using namespace npu;

#ifndef E2E_PROMPT
#define E2E_PROMPT 32
#endif
#ifndef E2E_NEW_TOKENS
#define E2E_NEW_TOKENS 8
#endif
// E2E_START_POS: decode at this position with no prefill, as if a prompt of
// that length were already in the KV cache (the timing does not depend on what
// the cache holds). 0: prefill the prompt first.
#ifndef E2E_START_POS
#define E2E_START_POS 0
#endif
// Early exit (decode steps only). E2E_EXIT_LAYER=N runs an exit head (ln_f
// and lm_head) after layer N. With E2E_EXIT_TAKEN=1 the token leaves there:
// the remaining layers only compute K and V from the exit hidden state and
// append them to their KV caches, so later tokens can still attend to it.
// With 0 the exit head runs and the token goes on through every layer (the
// cost of checking without exiting).
#ifndef E2E_EXIT_LAYER
#define E2E_EXIT_LAYER 0
#endif
#ifndef E2E_EXIT_TAKEN
#define E2E_EXIT_TAKEN 1
#endif
static_assert(E2E_EXIT_LAYER < E2E_LAYERS, "exit before the last layer");
constexpr uint32_t kMailboxTokens = 64;
static_assert(E2E_START_POS || E2E_PROMPT + E2E_NEW_TOKENS <= kMailboxTokens,
              "mailbox too small");
static_assert((E2E_START_POS ? E2E_START_POS : E2E_PROMPT) + E2E_NEW_TOKENS <=
                  kMaxContext,
              "KV cache too small");
static_assert(E2E_PROMPT + E2E_NEW_TOKENS <= kMaxContext, "KV cache too small");

// The host writes the prompt here before releasing the core and reads the
// generated tokens back. cycles[] holds mcycle at each phase boundary.
struct Mailbox {
    uint32_t prompt_length;
    uint32_t new_tokens;
    uint32_t status;
    uint32_t tokens[kMailboxTokens];
};
__attribute__((section(".mailbox"), used)) Mailbox mailbox = {
    E2E_START_POS ? E2E_START_POS : E2E_PROMPT, E2E_NEW_TOKENS, 0, {}};

Dtcm npu::dtcm;

namespace {

// A layer linear: one matrix, or with E2E_RANK x -> V x -> U (V x).
void layer_linear(uint32_t weights, uint32_t in_dim, uint32_t out_dim,
                  const int8_t* act, uint32_t tokens, Mode mode, int8_t* out) {
#if E2E_RANK
    linear(weights, in_dim, kRank, act, tokens, kFeatureMajor, dtcm.low_rank);
    linear(weights + linear_bytes(in_dim, kRank), kRank, out_dim, dtcm.low_rank,
           tokens, mode, out);
#else
    linear(weights, in_dim, out_dim, act, tokens, mode, out);
#endif
}

void key_value(uint32_t base, uint32_t tokens) {
    layer_linear(base + kKeyOffset, kHidden, kHidden, dtcm.normed, tokens,
                 kFeatureMajor, dtcm.shared.attn.key);
    layer_linear(base + kValueOffset, kHidden, kHidden, dtcm.normed, tokens,
                 kValueRows, reinterpret_cast<int8_t*>(dtcm.shared.attn.value));
}

uint32_t next_token(uint32_t token_col);
bool exited = false; // this step's token left at the exit head
uint32_t exit_token = 0;

void layers(uint32_t tokens, uint32_t start_pos) {
    exited = false;
    for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
        const uint32_t base = kLayersBase + layer * kLayerBytes;
        if (E2E_EXIT_LAYER && tokens == 1 && layer == E2E_EXIT_LAYER) {
            exit_token = next_token(0); // exit head
            if (E2E_EXIT_TAKEN) {
                for (; layer < kNumLayers; ++layer) { // K, V only
                    const uint32_t skip = kLayersBase + layer * kLayerBytes;
                    layernorm(skip + kNormOffset);
                    key_value(skip, 1);
                    kv_append(layer, start_pos);
                    mark(); // skipped layer
                }
                exited = true;
                return;
            }
        }
        layernorm(base + kNormOffset);
        mark(); // ln1
        layer_linear(base + kQueryOffset, kHidden, kHidden, dtcm.normed, tokens,
                     kFeatureMajor, dtcm.shared.attn.query);
        key_value(base, tokens);
        mark(); // qkv
        attention(layer, tokens, start_pos);
        mark(); // attention
        layer_linear(base + kOutOffset, kHidden, kHidden, dtcm.normed, tokens,
                     kResidual, dtcm.residual);
        mark(); // attn_out + residual
        layernorm(base + kNormOffset + 2 * kHidden);
        mark(); // ln2
        layer_linear(base + kFc1Offset, kHidden, kMlpDim, dtcm.normed, tokens,
                     kGelu, dtcm.shared.mlp);
        mark(); // fc1 + gelu
        layer_linear(base + kFc2Offset, kMlpDim, kHidden, dtcm.shared.mlp,
                     tokens, kResidual, dtcm.residual);
        mark(); // fc2 + residual
    }
}

// ln_f, then lm_head on token column token_col.
uint32_t next_token(uint32_t token_col) {
    layernorm(kFinalNorm);
    mark(); // ln_f
    const uint32_t token = lm_head(token_col);
    mark(); // lm_head
    return token;
}

} // namespace

int main() {
    init_tables();
    Mailbox& box = mailbox;
    mark(); // ROI start
    const uint32_t prompt = box.prompt_length;
    uint32_t next = 0;
    if (!E2E_START_POS) {
        uint32_t tokens = kBlockTokens;
        for (uint32_t start_pos = 0; start_pos < prompt;
             start_pos += kBlockTokens) {
            tokens = prompt - start_pos < kBlockTokens ? prompt - start_pos
                                                       : kBlockTokens;
            embed(box.tokens + start_pos, tokens, start_pos);
            mark(); // embedding
            layers(tokens, start_pos);
        }
        next = next_token(tokens - 1);
    }
    for (uint32_t step = 0; step < box.new_tokens; ++step) {
        const uint32_t pos = prompt + step;
        box.tokens[(E2E_START_POS ? step : pos) % kMailboxTokens] = next;
        if (E2E_START_POS || step + 1 < box.new_tokens) {
            embed(&next, 1, pos);
            mark(); // embedding
            layers(1, pos);
            next = exited ? exit_token : next_token(0);
        }
    }
    box.status = 1;
    return 0;
}
