#!/usr/bin/env bash
# Downloads the RAGTruth files used in the experiment, pinned to one commit.
set -euo pipefail

COMMIT=c103204b9ce28d6bbad859304bf30de72b8ed8fe
BASE_URL=https://raw.githubusercontent.com/ParticleMedia/RAGTruth/$COMMIT/dataset

cd "$(dirname "$0")"
mkdir -p raw/ragtruth
for file in response.jsonl source_info.jsonl; do
  curl --fail --location --silent --show-error "$BASE_URL/$file" --output "raw/ragtruth/$file"
done
sha256sum --check raw.sha256
