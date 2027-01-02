"""ReduceScatter(V) under partial participation through ncclize: passive GPUs that relay partials.

A passive GPU owns no shard and contributes nothing, but on an idle machine the solver may route
partials through it -- and merge the ones that meet there, which halves the bytes after it. ncclize
lowers such a GPU as a data-less rank: no input, no output, scratch only. The first partial of a
shard to reach it is a plain recv (copied into scratch); only later ones are rrc. An rrc first would
add the partial to uninitialised memory, which verify_ncclize's executor now reports as a read of a
slot nothing has written.

Gurobi (tiny MILPs, seconds each), on two four-GPU topologies whose passive GPU 1 is forced to relay:
  STAR  n1 is the hub of n0, n2, n3: every partial crosses it, partials of one shard merge there
  LINE  n0 - n1 - n2 - n3: n1 only copies partials through; n2 relays as a contributor (rrc)
For each: ReduceScatter, ReduceScatterV (skewed shard sizes, one empty), and ReduceScatterV from
the saved AllGatherV. Each is lowered with the real topology (GPU ids kept) and without (dense ranks),
and checked: GPU 1 is data-less and receives with a plain recv first, every owner ends with every
contributor's partial exactly once, no write race, depid and FIFO integrity, and for the
v-collectives the layout postcondition. A fixed-size schedule with "0-Participants" removed lowers
the same (participants fall back to the shard owners, not every leg's sender).

Run from the repo root:
    PYTHONPATH=. conda run -n teccl python -m teccl.ncclize.tests.reduce_scatter_partial_test
"""
import contextlib
import io
import json
import os
import sys
import tempfile

from lxml import etree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # teccl/ncclize
if HERE not in sys.path:
    sys.path.insert(0, HERE)

TOPOS = {
    'star': ['n0 n1', 'n2 n1', 'n3 n1'],
    'line': ['n0 n1', 'n1 n2', 'n2 n3'],
}
PASSIVE = [1]
SKEWED = [2, 1, 0]          # ReduceScatterV shard sizes of participants 0, 2, 3


def _topo_file(d, name):
    path = os.path.join(d, f'{name}.topo')
    links = '\n'.join(f'    link {pair} bandwidth=25[GBps] latency=700[ns];' for pair in TOPOS[name])
    with open(path, 'w') as f:
        f.write('module main(){\n    for i in (0, 3){\n        node n{i} type=gpu;\n    }\n'
                f'{links}\n}}\n')
    return path


def _solve(topo, ask, out, dual=None):
    """`ask`: a Collective over the GPUs that are not PASSIVE, or a DemandRequest."""
    from teccl.input_data import (Collective, EpochType, Formulation, ObjectiveType, TopologyParams,
                                  UserInputParams)
    from teccl.scheduler import TECCLSolver
    from teccl.solvers.demand import write_demand

    ui = UserInputParams()
    ui.topology = TopologyParams(topo_file=topo, name=os.path.basename(topo), chassis=1,
                                 chunk_size=1)
    ui.gurobi.time_limit = 60
    ui.gurobi.log_file = ""
    ui.gurobi.log_to_console = 0
    i = ui.instance
    if isinstance(ask, Collective):
        i.collective = ask
        ui.topology.passive_node_indices = PASSIVE
    else:
        i.demand_file = out + '.demand.json'
        write_demand(i.demand_file, ask)
    i.formulation = Formulation.MILP
    i.switch_copy, i.num_chunks = False, 1
    i.epoch_type, i.epoch_duration, i.epoch_multiplier, i.num_epochs = (
        EpochType.USER_INPUT, 0.08, 1, 16)
    i.alpha_threshold, i.switch_pipeline, i.symmetry = 0.1, True, True
    i.objective_type, i.hierarchical = ObjectiveType.LEXICOGRAPHIC, False
    i.schedule_output_file = out
    if dual is not None:
        i.dual_schedule_file = dual
    with contextlib.redirect_stdout(io.StringIO()):
        TECCLSolver(ui).solve()
    with open(out) as f:
        return json.load(f)


def _lower_and_check(path, topo):
    from verify_ncclize import (check_connection_fifo, check_depid_deps, check_layout,
                                check_reduction, check_write_races, generate)

    with contextlib.redirect_stdout(io.StringIO()):
        xml, algo, schedule = generate(path, topology=topo)
    root = ET.fromstring(xml.encode('utf-8'))
    errors = (check_depid_deps(root) + check_connection_fifo(root) + check_write_races(root)
              + check_reduction(root))
    if '12-Demand' in schedule:
        errors += check_layout(root, algo.demand_layout, algo.xml_rank_of, algo.xml_subdivision,
                               reducing=True)
    assert not errors, errors[:5]
    gpus = {int(g.get('id')): g for g in root.findall('gpu')}
    relay = gpus[1]       # dense ranks keep id 1 too: GPU 1 is between 0 and 2 either way
    assert int(relay.get('i_chunks')) == 0 and int(relay.get('o_chunks')) == 0, \
        'the passive GPU has no input or output'
    firsts = {}
    for tb in relay.findall('tb'):
        for st in tb.findall('step'):
            if st.get('type') in ('r', 'rrc') and st.get('dstbuf') == 's':
                off = int(st.get('dstoff'))
                for slot in range(off, off + int(st.get('cnt'))):
                    firsts.setdefault(slot, set()).add(st.get('type'))
    assert firsts, 'the passive GPU relays nothing'
    assert all('r' in kinds for kinds in firsts.values()), \
        f'a relay scratch slot is only ever reduced into, never initialised: {firsts}'
    merged = sum(1 for kinds in firsts.values() if 'rrc' in kinds)
    return root, merged


def test_topology(d, name):
    from teccl.demand_gen.basic import from_counts
    from teccl.input_data import Collective

    shards = [c * 10 ** 9 for c in SKEWED]
    rsv, agv_request = (from_counts(shards, [0, 2, 3], op) for op in ('reduce', 'copy'))
    topo = _topo_file(d, name)
    cases = []
    p = os.path.join(d, f'{name}_rs.json')
    s = _solve(topo, Collective.REDUCE_SCATTER, p)
    assert s.get('0-Participants') == [0, 2, 3], s.get('0-Participants')
    assert any(r['receiver'] == 1 for r in s['11-Reduces']), 'the solve did not relay through 1'
    cases.append(('ReduceScatter', p))
    stripped = os.path.join(d, f'{name}_rs_noparts.json')
    with open(stripped, 'w') as f:
        json.dump({k: v for k, v in s.items() if k != '0-Participants'}, f)
    cases.append(('ReduceScatter without 0-Participants', stripped))
    p = os.path.join(d, f'{name}_rsv.json')
    _solve(topo, rsv, p)
    cases.append(('ReduceScatterV', p))
    agv = os.path.join(d, f'{name}_agv.json')
    _solve(topo, agv_request, agv)
    p = os.path.join(d, f'{name}_rsv_reused.json')
    _solve(topo, rsv, p, dual=agv)
    cases.append(('ReduceScatterV from the AllGatherV', p))

    xmls = {}
    for label, path in cases:
        for with_topo in (topo, None):
            root, merged = _lower_and_check(path, with_topo)
            xmls[(label, with_topo is not None)] = ET.tostring(root)
        print(f'  [{name}] {label}: GPU 1 relays with a plain recv first, merges into '
              f'{merged} of its slots; every owner gets each contributor once')
    for with_topo in (True, False):
        assert (xmls[('ReduceScatter', with_topo)]
                == xmls[('ReduceScatter without 0-Participants', with_topo)])


if __name__ == '__main__':
    print('ReduceScatter(V) with passive relays through ncclize')
    with tempfile.TemporaryDirectory() as tmp:
        for name in TOPOS:
            test_topology(tmp, name)
    print('reduce_scatter partial tests OK')
