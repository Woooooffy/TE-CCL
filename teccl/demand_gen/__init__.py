"""Writes demand files (teccl/solvers/demand.py): test patterns and application traffic.

    python -m teccl.demand_gen <generator> ... -o teccl/demands/<name>.json

  basic.py          sizes you already have: a byte matrix, or one count per GPU
  patterns.py       nccl-tests' and rccl-tests' patterns; random sizes, pairs and participants
  applications.py   FSDP shards
  moe_sample.py     MoE dispatch / combine, one sampled batch
  moe_fit.py        each GPU's expert preferences from a routing trace, for moe_sample
  upgrade.py        converts schedules saved before demand files existed

A generator is a function that returns a DemandRequest; __main__.py gives each one a command line and
records it in the file (`generated_by`). The dependency goes one way: the solver reads the files and
never imports this package, so a new application is a new function here and nothing else.
"""
