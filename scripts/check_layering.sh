#!/usr/bin/env bash
# Cheap structural check — fails loudly when a future edit accidentally
# couples layers. Run from repo root:  bash scripts/check_layering.sh

set -e

# Domain layer must not depend on infrastructure libraries or sibling adapters.
if grep -rE 'from (torchvision|PIL|rich|mnist\.(data|sources|persistence|reporting|preprocessing|architectures|training|inference))' mnist/domain/; then
    echo "FAIL: mnist/domain/ depends on infrastructure" >&2
    exit 1
fi

# Application services must not depend on adapters; they take them by injection.
if grep -rE 'from mnist\.(data|sources|persistence|reporting)' mnist/training/ mnist/inference/; then
    echo "FAIL: application layer depends on adapters" >&2
    exit 1
fi

echo "Layering OK."
exit 0
