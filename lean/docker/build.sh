#!/usr/bin/env bash
# Build the K3-Q Lean image. Nothing lands on the host but the image.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
podman build -t k3q-lean "${here}"
