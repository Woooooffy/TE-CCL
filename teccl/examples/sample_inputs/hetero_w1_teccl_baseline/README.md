# TE-CCL baseline inputs for W1 (AllGatherV) on the heterogeneous setups

21 inputs for the **original** TE-CCL model, not for this fork's solver. The fork's MILP times switch hops
differently, so a schedule solved with it is not the TE-CCL baseline. These files give its CLI a topology it does
not know (`"name": "JSON"`), so it stops with an error.

`<setup>_<net>_c<chunks>.json`: `chunks` is how many chunks the smallest and the largest shard are cut into.
2b32 is setup 2b without its two RTX PRO servers. ReduceScatterV needs no solve; it is the reversed AllGatherV.

## Setup, once, from this directory

`original-te-ccl.patch` adds JSON topologies, a chunk count per source, and a fix to how a schedule's senders are
written when switches do not copy. The model is unchanged.

    P=$PWD/original-te-ccl.patch
    git clone https://github.com/microsoft/TE-CCL ~/te-ccl-original
    git -C ~/te-ccl-original checkout c128bf2
    git -C ~/te-ccl-original apply "$P"

## Solve, from this directory

One at a time, since each holds a Gurobi licence session. Paths in the inputs are relative to this directory.

    echo "Threads 32" > gurobi.env
    for i in {1a_*_c4-9,1c_*_c2,2a_*_c3-7,2b32_*_c1-2,2b32_*_c2-4,2b_*_c1-2,2b_*_c2-4}.json; do
        [ -e "Schedules/$i" ] || PYTHONPATH=~/te-ccl-original python -m teccl solve -i "$i" > "${i%.json}.log" 2>&1
    done

Each solve stops after 30 minutes, plus the time to build the model, and writes the best schedule it has to
`Schedules/<same name>.json`. A rerun skips the ones already there. If none was found, the log ends with
"No schedule found".
