#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/raw/plantdoc"
COMMIT="5467f6012d78d1c446145d5f582da6096f852ae8"
ARCHIVE="$DEST/plantdoc-dataset-$COMMIT.tar.gz"
SOURCE="$DEST/source"
DOWNLOAD_TMP=""
EXTRACT_TMP=""

cleanup() {
  if [[ -n "$DOWNLOAD_TMP" && -f "$DOWNLOAD_TMP" ]]; then
    rm -- "$DOWNLOAD_TMP"
  fi
  if [[ -n "$EXTRACT_TMP" && -d "$EXTRACT_TMP" ]]; then
    rm -rf -- "$EXTRACT_TMP"
  fi
}
trap cleanup EXIT

mkdir -p -- "$DEST"

if [[ ! -s "$ARCHIVE" ]]; then
  DOWNLOAD_TMP="$(mktemp "$DEST/.plantdoc-download.XXXXXX")"
  curl --fail --location --retry 3 --progress-bar \
    "https://github.com/pratikkayal/PlantDoc-Dataset/archive/$COMMIT.tar.gz" \
    --output "$DOWNLOAD_TMP"
  gzip -t -- "$DOWNLOAD_TMP"
  mv -- "$DOWNLOAD_TMP" "$ARCHIVE"
  DOWNLOAD_TMP=""
else
  gzip -t -- "$ARCHIVE"
fi

if [[ ! -d "$SOURCE" ]]; then
  EXTRACT_TMP="$(mktemp -d "$DEST/.plantdoc-extract.XXXXXX")"
  tar -tzf "$ARCHIVE" | awk -v prefix="PlantDoc-Dataset-$COMMIT/" '
    index($0, prefix) != 1 || $0 ~ /(^|\/)\.\.(\/|$)/ {
      print "Unsafe or unexpected archive path: " $0 > "/dev/stderr"
      exit 1
    }
  '
  tar -xzf "$ARCHIVE" -C "$EXTRACT_TMP"
  mv -- "$EXTRACT_TMP/PlantDoc-Dataset-$COMMIT" "$SOURCE"
  rmdir -- "$EXTRACT_TMP"
  EXTRACT_TMP=""
else
  printf 'Preserving existing extracted source: %s\n' "$SOURCE"
fi

shasum -a 256 "$ARCHIVE" | tee "$ARCHIVE.sha256"
printf 'Dataset snapshot ready: %s\n' "$SOURCE"
