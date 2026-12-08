#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Usage: replay.sh NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
mkdir -- "$1"
output=$(cd -- "$1" && pwd)
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd -- "$root"

mkdir "$output/independent"
export LC_ALL=C PYTHONOPTIMIZE=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python=${PYTHON:-python3}
(ulimit -t 120 && "$python" verify.py) > "$output/lead.json"
(ulimit -t 120 && "$python" independent/reproduce.py) > "$output/independent/results.json"
(cd -- "$output" && shasum -a 256 -c -) <<'CHECKSUMS'
8283eae3ace51d1e713c976834fc89bf6b88603e2bfb4cc6b65141d9ce27becc  lead.json
36c95f65bb7e36f3a7ebdb7e5c357dab5915173b942be090d42913d2919370cb  independent/results.json
CHECKSUMS

"$python" -B - "$output" <<'PY'
from decimal import Decimal as D
from fractions import Fraction as F
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
lead = json.loads((root / "lead.json").read_text())
peer = json.loads((root / "independent/results.json").read_text())
assert lead["sparsemax"]["volume"] == peer["sparsemax"]["contrast"] == "-1/8"
assert tuple(lead["sparsemax"]["grid_counts"].values()) == (17,289)
assert list(lead["sparsemax"]["corners"].values()) == peer["sparsemax"]["corners"]
assert all(int(n)*count == peer["sparsemax"]["probabilities"][n]
           for n,count in lead["sparsemax"]["grid_counts"].items())
assert lead["quartic_interior"]["compositions"] == peer["interior"]["compositions"] == 455
assert F(lead["quartic_interior"]["minimum"]) == 2*F(peer["interior"]["minimum_P"])
assert len(lead["positive_cdf_grids"]) == len(peer["positive_grids"]) == 6
assert sum(row["cells"] for row in lead["positive_cdf_grids"]) == sum(
    row["boxes"] for row in peer["positive_grids"].values()
) == 2448
assert all(abs(float(row["total"])-1) < 1e-12 and float(row["minimum"]) >= -1e-10
           for row in peer["positive_grids"].values())

bounds = {F(row["r"]):row for row in peer["boundary"]}
assert len(lead["negative_boxes"]) == len(bounds) == 10
for row in lead["negative_boxes"]:
    check = bounds[F(row["r"])]
    assert row["rivals"] == check["rivals"]
    assert abs(D(row["limit"])-D(check["limit"])) < D("1e-12")
    assert row["powers"] == [point["bits"] for point in check["scales"]]
    for value, point in zip(row["normalized"],check["scales"]):
        assert abs(D(value)-D(point["scaled"])) < D("1e-12")
assert all(value == peer["softmax_by_rivals"][str(i)]
           for i,value in enumerate(lead["softmax_rectangles"],1))
print("Matched exact sparsemax witness, positive box controls and forty high-precision scales.")
PY
