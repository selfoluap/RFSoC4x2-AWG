#!/usr/bin/env bash
# Run tb_SerrodyneGen in Vivado's simulator, with and without -debug (xsim can schedule
# differently in the two modes; both must pass). Vectors come from the bit-exact Python model.
#   PYTHON="uv run --no-project --with numpy --with scipy python" hdl/run_tb_serrodyne.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SIM=${SIM_DIR:-$HERE/sim_serrodyne}
PY=${PYTHON:-python3}
rm -rf "$SIM"; mkdir -p "$SIM"; cd "$SIM"
$PY "$HERE/model/serrodyne_vectors.py" .
xvlog "$HERE/../fpga/src/rtl/SerrodyneGen.v" "$HERE/tb_SerrodyneGen.v" > xvlog.log
for dbg in typical off; do
  echo "--- xsim -debug $dbg"
  xelab tb_SerrodyneGen -debug $dbg -s tb_$dbg > xelab_$dbg.log
  xsim tb_$dbg -R > xsim_$dbg.log
  grep -E "PASS|FAIL|ERROR|case|delay|checked|reads back|beat|first" xsim_$dbg.log || true
done
grep -q "^PASS" xsim_typical.log && grep -q "^PASS" xsim_off.log
