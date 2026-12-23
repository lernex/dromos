# Homebrew formula for Dromos, Lernex's inference engine on Apple silicon. It belongs in the lernex/homebrew-tap repository
# as Formula/dromos.rb, so `brew install lernex/tap/dromos` finds it. The asset is the darwin-arm64 tarball of
# docs/RELEASE.md: bin/dromos, lib/libdromos_metal.dylib, share/dromos/channel, LICENSE and NOTICE (Homebrew keeps those in the
# prefix itself), and the third-party licenses in share/dromos/licenses.
# packaging/homebrew-tap/bump-formula.sh moves version, url and sha256 to a release.
class Dromos < Formula
  desc "Local Metis inference and Aura speech on Apple silicon"
  homepage "https://github.com/lernex/dromos"
  url "https://github.com/lernex/dromos/releases/download/v0.4.1/dromos-darwin-arm64.tar.gz"
  version "0.4.1"
  sha256 "71e68a1bd85f924e89e61df81ba5bed704af5dcd9889d319e11654818eb022c5"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :sonoma
  depends_on "webp"

  def install
    bin.install "bin/dromos"
    lib.install Dir["lib/*.dylib"]
    # The tuning tables and the channel file the tarball ships. The channel names this install path, so
    # `dromos update` and the daily notice point at brew upgrade dromos.
    pkgshare.install Dir["share/dromos/*"] if Dir.exist?("share/dromos")
    (pkgshare/"channel").atomic_write "homebrew\n"
    prefix.install "LICENSE" if File.exist?("LICENSE")
  end

  def caveats
    <<~EOS
      Metis models are downloaded on first use into ~/.cache/dromos/models.
        dromos run praxis      chat in the terminal
        dromos serve praxis    the OpenAI API on this Mac

      Aura speech needs Python 3.10+ with venv. The first render downloads the runtime and weights.
        dromos speak --text "Hello."
    EOS
  end

  test do
    ENV["DROMOS_NO_UPDATE_CHECK"] = "1"
    assert_match "dromos #{version}", shell_output("#{bin}/dromos --version")
    assert_match "evelyn", shell_output("#{bin}/dromos speak --list-voices")
    doctor = shell_output("#{bin}/dromos doctor")
    assert_match "Metal", doctor
    assert_equal "homebrew\n", (pkgshare/"channel").read
  end
end
