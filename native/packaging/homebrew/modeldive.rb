# TEMPLATE: the REPLACE_WITH_... values and the version are filled in for each release. Do not install
# from this file; use the stamped copy attached to the release:
# https://github.com/AbdullahAfifyKhalil/ModelDive/releases/latest
# Homebrew Cask for ModelDive (Universal macOS: Apple Silicon & Intel).
# Auto-stamped with release version and SHA-256 during GitHub Release publishing.
#
# Homebrew installs casks from a tap only, so put the downloaded file into one of your own:
#   brew tap-new --no-git local/modeldive
#   mkdir -p "$(brew --repository local/modeldive)/Casks"
#   cp modeldive.rb "$(brew --repository local/modeldive)/Casks/"
#   brew install --cask local/modeldive/modeldive

cask "modeldive" do
  version "0.3.13"
  sha256 "REPLACE_WITH_MACOS_DMG_SHA256"

  url "https://github.com/AbdullahAfifyKhalil/ModelDive/releases/download/v#{version}/ModelDive-#{version}-macos-universal.dmg"
  name "ModelDive"
  desc "Zero-dependency native AI model inspector, interpretability lab, and local runtime"
  homepage "https://github.com/AbdullahAfifyKhalil/ModelDive"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :monterey"

  app "ModelDive.app"
  binary "#{appdir}/ModelDive.app/Contents/MacOS/modeldive"

  zap trash: [
    "~/Library/Application Support/ModelDive",
    "~/Library/Preferences/com.afify.modeldive.plist",
    "~/Library/Saved Application State/com.afify.modeldive.savedState",
  ]
end
