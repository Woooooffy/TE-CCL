#!/usr/bin/env bash
# Solve sample inputs with one checkout and keep the schedules, for scripts/compare_schedules.py.
#
#   scripts/regress_schedules.sh <checkout> <outdir> <timeout_s> <input.json ...>
#
# Inputs are names under <checkout>/teccl/examples/sample_inputs/. Each run happens in
# <outdir>/run (a `teccl` symlink makes the inputs' relative topo_file paths resolve), with the
# input's schedule_output_file pointed at <outdir>/<name>.out.json, so nothing lands in the
# checkout. <outdir>/summary.txt gets "<exit status> <seconds>s <name>" per input (124 = timed out).
#
# Typical use, comparing a branch against main on the same machine:
#   scripts/regress_schedules.sh ~/TE-CCL-main      /tmp/reg_main 1800 hetero_hier_allgather_milp_holder.json ...
#   scripts/regress_schedules.sh ~/TE-CCL-branch    /tmp/reg_br   1800 hetero_hier_allgather_milp_holder.json ...
#   python3 scripts/compare_schedules.py /tmp/reg_main /tmp/reg_br
set -u
tree=$(cd "$1" && pwd); out=$2; limit=$3; shift 3
mkdir -p "$out/run" && out=$(cd "$out" && pwd)
ln -sfn "$tree/teccl" "$out/run/teccl"
cd "$out/run"
for f in "$@"; do
  name=$(basename "$f" .json)
  python3 - "$tree/teccl/examples/sample_inputs/$f" "$out/$name.input.json" "$out/$name.out.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["InstanceParams"]["schedule_output_file"] = sys.argv[3]
json.dump(d, open(sys.argv[2], "w"), indent=1)
PY
  start=$(date +%s)
  # A fixed hash seed: several schedule sections are built from sets of strings, whose iteration
  # order -- and so the JSON's list order -- otherwise changes from process to process.
  PYTHONHASHSEED=0 PYTHONPATH="$tree" timeout "$limit" python -m teccl solve -i "$out/$name.input.json" \
      > "$out/$name.log" 2>&1
  echo "$? $(( $(date +%s) - start ))s $name" >> "$out/summary.txt"
done
