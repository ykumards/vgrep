class Vgrep < Formula
  desc "Local semantic image search CLI and MCP server powered by SigLIP 2 and TinyCLIP"
  homepage "https://github.com/ykumards/vgrep"
  url "https://github.com/ykumards/vgrep/archive/refs/tags/v0.2.0.tar.gz"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "MIT"
  head "https://github.com/ykumards/vgrep.git", branch: "main"

  depends_on "rust" => :build

  on_linux do
    depends_on "openblas"
    depends_on "pkgconf" => :build
  end

  def install
    system "cargo", "install", "--locked", "--root", prefix, "--path", "crates/vgrep-cli"
    system "cargo", "install", "--locked", "--root", prefix, "--path", "crates/vgrep-mcp"
    (pkgshare/"skills/vgrep").install "skills/vgrep/SKILL.md"
  end

  def caveats
    <<~EOS
      vgrep never downloads model weights without your permission.
      Fetch a model before your first search:
        vgrep --fetch-model                  # SigLIP 2 Base (~1.53 GB, best quality & OCR)
        vgrep --model tinyclip --fetch-model # TinyCLIP ViT-40M/32 (~323 MB, fast & light)

      Models and SQLite caches live under ~/.cache/vgrep (override with VGREP_HOME).
      An agent skill file is installed at:
        #{pkgshare}/skills/vgrep/SKILL.md
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/vgrep --version")
    assert_match "siglip2", shell_output("#{bin}/vgrep --list-models")
    init = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}'
    assert_match "vgrep-mcp", pipe_output("#{bin}/vgrep-mcp", "#{init}\n")
  end
end
