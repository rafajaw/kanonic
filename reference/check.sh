#!/bin/sh
# Run every independent reference in this directory, from the repository root:
#   sh reference/check.sh
#
# - each generator writes its vector file into a temporary directory, and the file must be BYTE-IDENTICAL to the one in
#   spec/ (the machine's tests read spec/; this shows those files are the references' own output);
# - reference/lut_vectors.py recomputes every entry of the eight tables in spec/luts/ (exit 0: all agree);
# - reference/blake3_check.py checks every BLAKE3 copy here against the BLAKE3 team's official vectors.
#
# Not run here: reference/tokenizer_vectors.py and reference/tokenizer_unicode.py, which need the model's tokenizer
# files and the Unicode data (the tokenizer's conformance is an opt-in test, docs/limits.md).
#
# Prints one line per reference and a last line `REFERENCES: N run, F failed`; exits 1 if any failed. Python 3,
# standard library only, each run isolated (`python3 -I`).
set -u
cd "$(dirname "$0")/.." || exit 2
tmp=$(mktemp -d) || exit 2
trap 'rm -rf "$tmp"' EXIT
run=0
failed=0
for pair in \
  commit_vectors.py:commit_vectors.json decision_vectors.py:decision_vectors.json decode_vectors.py:decode_vectors.txt \
  dsa_vectors.py:dsa_vectors.txt kf19_vectors.py:kf19_vectors.txt posts_vectors.py:posts_vectors.json \
  request_vectors.py:request_vectors.json router_vectors.py:router_vectors.txt sampler_vectors.py:sampler_vectors.txt \
  state_vectors.py:state_vectors.json trace_vectors.py:trace_vectors.json tree_vectors.py:tree_vectors.json
do
  gen=${pair%%:*}
  out=${pair#*:}
  run=$((run + 1))
  if python3 -I "reference/$gen" "$tmp/$out" > "$tmp/$gen.log" 2>&1 && cmp -s "$tmp/$out" "spec/$out"; then
    echo "OK    reference/$gen -> spec/$out byte-identical"
  else
    failed=$((failed + 1))
    echo "FAIL  reference/$gen -> spec/$out (the run's log: $(tail -1 "$tmp/$gen.log"))"
  fi
done
for check in lut_vectors.py blake3_check.py; do
  run=$((run + 1))
  if python3 -I "reference/$check" > "$tmp/$check.log" 2>&1; then
    echo "OK    reference/$check ($(tail -1 "$tmp/$check.log"))"
  else
    failed=$((failed + 1))
    echo "FAIL  reference/$check ($(tail -1 "$tmp/$check.log"))"
  fi
done
echo "REFERENCES: $run run, $failed failed"
[ "$failed" -eq 0 ]
