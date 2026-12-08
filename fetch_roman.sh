#!/bin/sh
# Download the four Roman WFI16 Trapezium exposures used in the paper (public on MAST since 8 Dec 2026).
set -e
mkdir -p "$(dirname "$0")/data/roman" && cd "$(dirname "$0")/data/roman"
for f in r0108303005001004007_0002_wfi16_f158 r0108303005001004007_0003_wfi16_f158 \
         r0108303005001001002_0002_wfi16_f213 r0108303005001001002_0003_wfi16_f213; do
  curl -L --fail -C - -o "${f}_cal.asdf" "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/${f}_cal.asdf"
done
