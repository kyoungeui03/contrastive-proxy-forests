#!/bin/bash
# Download NHANES 2003-2004 (C) and 2005-2006 (D) public files + the 2019 linked mortality files into
# $CPF_REALDATA/nhanes/raw (default data/realdata under the repository).  Public domain, no login, ~1.2 GB (two minute-level
# accelerometry zips ~0.9 GB).  Data only.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="${CPF_REALDATA:-$REPO/data/realdata}/nhanes/raw"
mkdir -p "$ROOT" && cd "$ROOT" || exit 1
B=https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public
get() {  # $1 = local name, $2.. = candidate URLs (first that returns a non-HTML file wins)
  local name=$1; shift
  [ -s "$name" ] && { echo "have $name"; return; }
  for u in "$@"; do
    # -f: HTTP errors fail; the exit status catches a dropped connection (a truncated file once got through)
    if curl -fsSL --retry 3 -o "$name.part" "$u" && [ -s "$name.part" ] && ! head -c 200 "$name.part" | grep -qi "<html\|<!doctype"; then mv "$name.part" "$name"; echo "ok $name $(wc -c < "$name") bytes <- $u"; return; fi
  done
  rm -f "$name.part"; echo "FAIL $name"
}
for ys in 2003:C 2005:D; do
  y=${ys%%:*}; s=${ys##*:}
  for f in DEMO RXQ_RX DR1IFF BMX SMQ MCQ DIQ BPQ HUQ PFQ; do get "${f}_${s}.xpt" "$B/$y/DataFiles/${f}_${s}.xpt" "$B/$y/DataFiles/${f}_${s}.XPT"; done
  get "DSQ1_${s}.xpt" "$B/$y/DataFiles/DSQ1_${s}.xpt" "$B/$y/DataFiles/DSQFILE1_${s}.xpt" "$B/$y/DataFiles/DSQ1_${s}.XPT"
  get "DSQ2_${s}.xpt" "$B/$y/DataFiles/DSQ2_${s}.xpt" "$B/$y/DataFiles/DSQFILE2_${s}.xpt" "$B/$y/DataFiles/DSQ2_${s}.XPT"
  get "PAXRAW_${s}.zip" "$B/$y/DataFiles/PAXRAW_${s}.zip" "$B/$y/DataFiles/PAXRAW_${s}.ZIP" "https://wwwn.cdc.gov/Nchs/Nhanes/$y-$((y+1))/PAXRAW_${s}.ZIP"
done
M=https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality
get NHANES_2003_2004_MORT_2019_PUBLIC.dat "$M/NHANES_2003_2004_MORT_2019_PUBLIC.dat"
get NHANES_2005_2006_MORT_2019_PUBLIC.dat "$M/NHANES_2005_2006_MORT_2019_PUBLIC.dat"
echo "done -> python scripts/realdata/prepare.py nhanes_supp nhanes_statin nhanes_supp_tab nhanes_statin_tab"
