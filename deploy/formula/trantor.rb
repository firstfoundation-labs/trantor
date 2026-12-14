# typed: false
# frozen_string_literal: true

# Formula for installing trantor from prebuilt releases.
class Trantor < Formula
  desc "Trantor: single-binary local AI inference runtime and agent kernel"
  homepage "https://github.com/firstfoundation-labs/trantor"
  version "0.1.2"
  license "Apache-2.0"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/firstfoundation-labs/trantor/releases/download/v0.1.2/trantor_0.1.2_darwin_arm64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    else
      url "https://github.com/firstfoundation-labs/trantor/releases/download/v0.1.2/trantor_0.1.2_darwin_amd64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/firstfoundation-labs/trantor/releases/download/v0.1.2/trantor_0.1.2_linux_arm64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    else
      url "https://github.com/firstfoundation-labs/trantor/releases/download/v0.1.2/trantor_0.1.2_linux_amd64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000"
    end
  end

  def install
    bin.install "trantor"
    generate_completions_from_executable(bin/"trantor", "completion")
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/trantor version")
  end
end
