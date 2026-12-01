#!/bin/bash
# Cloud environment Setup script for RUSTAnaconda: paste it into the environment's Setup script box.
# The Setup script runs as root after the repository is cloned, from the folder that holds the checkout, and before
# Claude starts, so the kit's plugins and MCP servers load in the first session. It cannot read the environment's
# variables, so it finds the kit by the checkout's folder name. It never fails: a non-zero Setup script stops
# sessions from starting. Its log: /tmp/claude-kit-setup.log
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/claude-code/bin:/opt/node22/bin:$PATH"
for repo in rustanaconda RUSTAnaconda; do
  if [ -f "$repo/tools/claude-kit/install-all.sh" ]; then
    KIT_DIR=$(cd "$repo/tools/claude-kit" && pwd) bash "$repo/tools/claude-kit/install-all.sh" > /tmp/claude-kit-setup.log 2>&1
    break
  fi
done
exit 0
