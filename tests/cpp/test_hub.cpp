#include <doctest/doctest.h>

#include <stdexcept>

#include "core/hub.h"

using lx::hub::resolve;

TEST_CASE("aliases resolve to their repositories, bf16 by default") {
  CHECK(resolve("praxis").repo == "Lernex/Metis-1.6-Praxis");
  CHECK(resolve("praxis").format == "bf16");
  CHECK(resolve("Logos").repo == "Lernex/Metis-1.6-Logos");
  CHECK(resolve("logos:bf16").repo == "Lernex/Metis-1.6-Logos");
}

TEST_CASE("the format suffix picks the repository") {
  CHECK(resolve("logos:fp8").repo == "Lernex/Metis-1.6-Logos-FP8");
  CHECK(resolve("praxis:fp8").repo == "Lernex/Metis-1.6-Praxis-FP8");
  CHECK(resolve("praxis:nvfp4").repo == "Lernex/Metis-1.6-Praxis-NVFP4");
  CHECK(resolve("praxis:nvfp4").alias == "praxis");
}

TEST_CASE("metis-1.7-logos-research-preview names the public repositories, with the same formats as the others") {
  CHECK(resolve("metis-1.7-logos-research-preview").repo == "Lernex/Metis-1.7-Logos-Research-Preview");
  CHECK(resolve("metis-1.7-logos-research-preview").alias == "metis-1.7-logos-research-preview");
  CHECK(resolve("metis-1.7-logos-research-preview").format == "bf16");
  CHECK(resolve("Metis-1.7-Logos-Research-Preview:fp8").repo == "Lernex/Metis-1.7-Logos-Research-Preview-FP8");
  CHECK(resolve("metis-1.7-logos-research-preview:nvfp4").repo == "Lernex/Metis-1.7-Logos-Research-Preview-NVFP4");
  CHECK(resolve("metis-1.7-logos-research-preview:nvfp4").alias == "metis-1.7-logos-research-preview");
  CHECK(resolve("metis-1.7-logos-research-preview:nvfp4").format == "nvfp4");
  CHECK_THROWS_AS(resolve("metis-1.7-logos-research-preview:q4"), std::invalid_argument);
}

TEST_CASE("metis-1.7-preview still names the repositories Studio installed it from, and is no longer offered") {
  CHECK(resolve("metis-1.7-preview").repo == "Lernex/Metis-1.7-Preview");
  CHECK(resolve("metis-1.7-preview").alias == "metis-1.7-preview");
  CHECK(resolve("Metis-1.7-Preview:fp8").repo == "Lernex/Metis-1.7-Preview-FP8");
  CHECK(resolve("metis-1.7-preview:nvfp4").repo == "Lernex/Metis-1.7-Preview-NVFP4");
  CHECK(lx::hub::install_dir(resolve("metis-1.7-preview:nvfp4").repo) ==
        lx::hub::cache_root() / "Lernex" / "Metis-1.7-Preview-NVFP4");
  int listed = 0, unlisted = 0;
  for (const lx::hub::Alias& a : lx::hub::aliases()) {
    if (a.name == "metis-1.7-preview") unlisted += a.listed ? 0 : 1;
    if (a.name == "metis-1.7-logos-research-preview") listed += a.listed ? 1 : 0;
  }
  CHECK(listed == 1);
  CHECK(unlisted == 1);
  // An unknown name is answered with the aliases on offer: the public one, not the old one.
  std::string offered;
  try {
    resolve("metis");
  } catch (const std::invalid_argument& e) {
    offered = e.what();
  }
  CHECK(offered.find("metis-1.7-logos-research-preview") != std::string::npos);
  CHECK(offered.find("metis-1.7-preview") == std::string::npos);
}

TEST_CASE("an owner/name repository is taken as it is") {
  auto ref = resolve("someone/their-model");
  CHECK(ref.repo == "someone/their-model");
  CHECK(ref.alias.empty());
}

TEST_CASE("unknown names and formats are refused with a reason") {
  CHECK_THROWS_AS(resolve("gpt"), std::invalid_argument);
  CHECK_THROWS_AS(resolve("praxis:q4"), std::invalid_argument);
  CHECK_THROWS_AS(resolve("a/b/c"), std::invalid_argument);
  CHECK_THROWS_AS(resolve("someone/model:fp8"), std::invalid_argument);
}

TEST_CASE("a needed file is a weight shard or a config at the top level") {
  CHECK(lx::hub::needed_file("model.safetensors"));
  CHECK(lx::hub::needed_file("model-00001-of-00002.safetensors"));
  CHECK(lx::hub::needed_file("model.safetensors.index.json"));
  CHECK(lx::hub::needed_file("tokenizer.json"));
  CHECK(lx::hub::needed_file("chat_template.jinja"));
  CHECK_FALSE(lx::hub::needed_file("modeling_metis16.py"));
  CHECK_FALSE(lx::hub::needed_file("NGRAM_CANONICAL_IDS.uint16"));
  CHECK(lx::hub::needed_file("ngram_memory.safetensors"));
  CHECK(lx::hub::needed_file("NGRAM_CANONICAL_IDS.uint32"));
  CHECK_FALSE(lx::hub::needed_file("NGRAM_CANONICAL_IDS.json"));
  CHECK_FALSE(lx::hub::needed_file("conversion_receipt.json"));
  CHECK_FALSE(lx::hub::needed_file("sub/model.safetensors"));
}
