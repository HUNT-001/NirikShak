// Resident Llama process for Nirikshak (ExecuTorch v1.6.0 TextLLMRunner).
//
// llama_main loads the 766 MB model for every prompt. This process loads it once and serves prompts from stdin.
// The fixed part of a prompt (system message) stays in the KV cache, so only the new part is computed per request.
//
// Protocol (binary safe):
//   request : "GEN <max_new_tokens> <prefix_bytes> <suffix_bytes>\n" + prefix + suffix
//   reply   : "OK <text_bytes> <stats json>\n" + text    or    "ERR <message>\n"
//   at start: "READY\n" once the model is loaded
// stdout carries only the protocol; ExecuTorch's own prints are redirected to stderr.
#include <executorch/examples/models/llama/runner/runner.h>
#include <gflags/gflags.h>
#include <unistd.h>

#include <cstdio>
#include <iostream>
#include <memory>
#include <string>

#if defined(ET_USE_THREADPOOL)
#include <executorch/extension/threadpool/threadpool.h>
#endif

DEFINE_string(model_path, "llama3_2_1b.pte", "Model (.pte).");
DEFINE_string(tokenizer_path, "tokenizer.model", "Tokenizer.");
DEFINE_int32(cpu_threads, 2, "CPU threads.");

namespace llm = ::executorch::extension::llm;
using ::executorch::runtime::Error;

// TextLLMRunner has no "rewind to position" call, only reset() to 0. Rewinding is safe because generation overwrites
// the KV cache from the current position on. Its position is a private member, reached here through an explicit
// template instantiation (allowed by the standard) rather than by patching ExecuTorch.
template <typename Tag, typename Tag::type M>
struct Access {
  friend typename Tag::type member(Tag) {
    return M;
  }
};
struct Pos {
  typedef int64_t llm::TextLLMRunner::*type;
  friend type member(Pos);
};
template struct Access<Pos, &llm::TextLLMRunner::pos_>;

static void send(FILE* out, const std::string& head, const std::string& body = "") {
  fwrite(head.data(), 1, head.size(), out);
  fputc('\n', out);
  fwrite(body.data(), 1, body.size(), out);
  fflush(out);
}

int main(int argc, char** argv) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  FILE* out = fdopen(dup(STDOUT_FILENO), "w");
  dup2(STDERR_FILENO, STDOUT_FILENO);

#if defined(ET_USE_THREADPOOL)
  if (FLAGS_cpu_threads > 0) {
    ::executorch::extension::threadpool::get_threadpool()->_unsafe_reset_threadpool(FLAGS_cpu_threads);
  }
#endif
  auto runner = example::create_llama_runner(
      FLAGS_model_path, FLAGS_tokenizer_path, std::vector<std::string>{}, /*temperature=*/0.0f);
  if (!runner || runner->load() != Error::Ok) {
    send(out, "ERR cannot load the model or tokenizer");
    return 1;
  }
  int64_t& pos = (*runner).*member(Pos());
  std::string cached;
  int64_t cached_pos = 0;
  send(out, "READY");

  std::string line;
  while (std::getline(std::cin, line)) {
    int max_new = 0;
    size_t n_prefix = 0, n_suffix = 0;
    if (sscanf(line.c_str(), "GEN %d %zu %zu", &max_new, &n_prefix, &n_suffix) != 3 || max_new <= 0 ||
        n_suffix == 0 || n_prefix + n_suffix > (1u << 20)) {
      send(out, "ERR bad request");
      return 2;  // the byte stream can no longer be trusted
    }
    std::string prefix(n_prefix, '\0'), suffix(n_suffix, '\0');
    std::cin.read(&prefix[0], n_prefix);
    std::cin.read(&suffix[0], n_suffix);
    if (!std::cin) {
      return 2;
    }

    runner->reset();
    const bool hit = !prefix.empty() && prefix == cached;
    if (hit) {
      pos = cached_pos;
    } else if (!prefix.empty()) {
      cached.clear();
      if (!runner->prefill(prefix, /*num_bos=*/1, /*num_eos=*/0).ok()) {
        send(out, "ERR prefix prefill failed");
        continue;
      }
      cached = prefix;
      cached_pos = pos;
    } else {
      cached.clear();  // the prompt below overwrites the cache from position 0
    }

    llm::GenerationConfig cfg;
    cfg.echo = false;
    cfg.max_new_tokens = max_new;
    cfg.temperature = 0.0f;
    cfg.num_bos = prefix.empty() ? 1 : 0;
    std::string text, stats;
    const Error err = runner->generate(
        suffix, cfg, [&](const std::string& piece) { text += piece; },
        [&](const llm::Stats& s) { stats = llm::stats_to_json_string(s); });
    if (err != Error::Ok) {
      send(out, "ERR generation failed, code " + std::to_string(static_cast<int>(err)));
      continue;
    }
    if (!stats.empty() && stats.back() == '}') {
      stats.pop_back();
      stats += ",\"prefix_cached\":" + std::string(hit ? "true" : "false") +
          ",\"prefix_tokens\":" + std::to_string(prefix.empty() ? 0 : cached_pos) + "}";
    }
    send(out, "OK " + std::to_string(text.size()) + " " + stats, text);
  }
  return 0;
}
