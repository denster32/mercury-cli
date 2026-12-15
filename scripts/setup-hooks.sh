#!/bin/sh
set -eu

repo_root="$(git rev-parse --show-toplevel)"

git -C "$repo_root" config core.hooksPath .githooks
chmod +x \
  "$repo_root/.githooks/pre-commit" \
  "$repo_root/.githooks/pre-push" \
  "$repo_root/scripts/ci-check.sh" \
  "$repo_root/scripts/setup-hooks.sh"

printf 'Configured git core.hooksPath to .githooks\n'
