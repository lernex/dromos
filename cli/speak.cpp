// Optional local speech synthesis. Python and PyTorch stay off the Metis path.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "platform/platform.h"

namespace {
namespace fs = std::filesystem;
using lx::platform::run_process;

constexpr char kWheel[] =
    "https://huggingface.co/Lernex/Aura-1.0-Teacher/resolve/main/lernex_aura-1.0.0-py3-none-any.whl"
    "#sha256=3da4e52f59019aa53d37c041487dc595696253cc35e8ef0b6f60bc02f33d760b";

void help() {
  std::puts("usage: dromos speak (--ref voice.wav | --voice voice.safetensors) --text TEXT [--out speech.wav]\n"
            "       dromos speak --ref voice.wav --save-voice voice.safetensors\n"
            "Aura 1.0 Teacher generates a 44.1 kHz WAV locally. Use a voice with permission.\n"
            "  --ref FILE          1-12 seconds of speech at 44.1 or 48 kHz (WAV or FLAC)\n"
            "  --save-voice FILE   save reusable FP32 latents from --ref\n"
            "  --voice FILE        reuse saved latents instead of the reference recording\n"
            "  --device auto|cpu|cuda   --steps 24   --guidance 1.8   --seed 0   --speed 1.0\n"
            "  --model-dir DIR     read the three weight files from DIR\n"
            "  --offline           require installed runtime and local weights, no downloads\n"
            "  --force             replace existing output files\n"
            "First use needs Python 3.10+ with venv and downloads PyTorch and Aura (~2.32 GB of weights).\n"
            "Set DROMOS_AURA_PYTHON to a Python executable with lernex-aura installed to use your own environment.");
}

std::string runtime(bool offline) {
  const char* custom = std::getenv("DROMOS_AURA_PYTHON");
  if (custom && *custom) return custom;

  const auto root = lx::platform::cache_root() / "speech" / "aura-1.0.0";
#if defined(_WIN32)
  const auto python = root / "Scripts" / "python.exe";
  const char* bootstrap = "python.exe";
#else
  const auto python = root / "bin" / "python";
  const char* bootstrap = "python3";
#endif
  const auto ready = root / ".installed";
  if (fs::is_regular_file(python) && fs::is_regular_file(ready)) return python.string();
  if (offline) {
    std::fputs("dromos speak: Aura is not installed. Run once online or set DROMOS_AURA_PYTHON.\n", stderr);
    return {};
  }

  std::fprintf(stderr, "Setting up Aura and PyTorch in %s. Synthesis downloads 2.32 GB of weights on first use.\n",
               lx::platform::display(root).c_str());
  if (run_process({bootstrap, "-I", "-m", "venv", root.string()}) != 0) {
    std::fprintf(stderr, "dromos speak: need %s (Python 3.10+ with venv) on PATH or set DROMOS_AURA_PYTHON.\n",
                 bootstrap);
    return {};
  }
  if (run_process({python.string(), "-I", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
                   kWheel}) != 0) {
    std::fputs("dromos speak: Aura installation failed. Check Python 3.10+ and the connection, then retry.\n", stderr);
    return {};
  }
  std::ofstream(ready) << kWheel << '\n';
  return python.string();
}
}  // namespace

int cmd_speak(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  bool offline = false, source = false, output = false;
  for (const auto& arg : args) {
    if (arg == "-h" || arg == "--help") {
      help();
      return 0;
    }
    const auto key = arg.substr(0, arg.find('='));
    offline |= key == "--offline";
    source |= key == "--ref" || key == "--voice";
    output |= key == "--text" || key == "--save-voice";
  }
  if (!source || !output) {
    help();
    return 2;
  }
  const auto python = runtime(offline);
  if (python.empty()) return 1;
  // Keep text, tags and paths as individual arguments. Never interpret them as shell input.
  std::vector<std::string> command{python, "-I", "-m", "aura.cli"};
  command.insert(command.end(), args.begin(), args.end());
  int status = run_process(command);
  if (status == -1 || status == 127) {
    std::fputs("dromos speak: could not launch Aura. Check DROMOS_AURA_PYTHON.\n", stderr);
    return 1;
  }
  return status;
}
