# MoE workloads: the generator, real routing traces, and experiments to run

Written 2026-12-27. Covers the AllToAllV traffic of mixture-of-experts (MoE) layers.

* §1-§3: where the traffic comes from and how `moe-sample` generates it.
* §4: how the generated traffic compares with real routing.
* §5-§6: public routing traces, and what other papers evaluate on.
* §7: experiments worth running, and what each still needs.

**In short**
* The generator gets the busiest GPU right when it is given measured expert shares (within 5 %). With
  a Zipf popularity it overstates it, by up to 41 % on 16 GPUs and 71 % on 32.
* With one popularity for all GPUs it makes the senders too alike: real GPU pairs differ from a smooth matrix by 9-27 % (18-35 %
  when each GPU serves one domain), sampled ones by 2-5 %.
  Preferences taken from a trace (§2.1) fix both: 1-2 % of the traffic lands on another pair.
* Real skew is mostly a hot GPU, not a hot host, and grows with the group. On 16 GPUs the busiest GPU
  receives 1.3-1.8x the mean and the busiest host at most 1.08x; on 64 GPUs 2.0-3.8x and 1.1-1.4x.
  That gap is what relaying through host-mates can win.
* Popular experts stay popular: from one batch to the next only 2-7 % of the traffic goes to a
  different expert, so a schedule computed in advance is reasonable.

## 1. From a token to the AllToAllV matrix

1. Every GPU holds its own batch of tokens.
2. The router, on that GPU, picks `k` different experts for each token.
3. A fixed table says which GPU holds which expert.
4. **Dispatch** sends the token's vector to each picked expert. **Combine** sends each expert's
   output back, and the token's GPU adds them up.

```
n[s][t]     = picks by the tokens on GPU s of the experts on GPU t
dispatch    s -> t   n[s][t] x bytes per vector
combine     t -> s   the same picks: the transpose
```

The diagonal stays on the GPU. A row sums to tokens x k, so uneven token counts skew the senders. A
column is all the picks of one GPU's experts, so popular experts skew the receivers.

| | training | prefill | decode |
|---|---|---|---|
| tokens per GPU | batch x sequence length, equal | prompt tokens in the batch, uneven | about one per active request |
| AllToAllVs per MoE layer | 4: the backward pass repeats both | 2 | 2 |
| group size, DeepSeek-V3 / R1 | 64 GPUs (V3) | 32 GPUs | 144 GPUs |
| limited by | bandwidth | bandwidth | latency |

Sources: DeepSeek's [inference overview][day6] (32 and 144) and [2612.10301] (64, 32, 144).

## 2. The generator

`python -m teccl.demand_gen moe-sample` (`teccl/demand_gen/moe_sample.py`) makes the traffic the way §1
does: it picks the experts of every token and counts.

```
python -m teccl.demand_gen moe-sample --groups 0-63 64-127 128-191 192-255 --tokens-per-gpu 4096 \
    --experts-per-group 256 --k 8 --popularity 0.4 --token-bytes 7168 --phase dispatch --seed 0 \
    -o teccl/demands/<name>.json
```

| input | meaning |
|---|---|
| `groups` | The GPUs each copy of the experts is spread over. `16-31:0-15` puts the tokens on 16-31 and the experts on 0-15 |
| `tokens-per-gpu` | One number, or one per token GPU |
| `experts-per-group` | The layer's experts. Every group holds all of them, the same number on each GPU |
| `k` | Experts each token picks |
| `popularity` | A Zipf exponent (0 = even), or one weight per expert |
| `token-bytes` | Bytes of one vector. DeepSeek: 7168 for dispatch (FP8), 14336 for combine (BF16) |
| `phase` | `dispatch` or `combine`. The same seed gives exact transposes |
| `seed` | Fixes which GPU each expert is on, and the picks |

**What a call does**
1. Give every expert a weight, and shuffle the experts over the GPUs.
2. For every token, draw `k` different experts in proportion to the weights.
3. Count the picks per GPU pair, and multiply by `token-bytes`.

Several groups become one matrix with nothing between groups, so they need no union demand. They are
copies of one model: same weights, same placement, their own tokens.

It prints the busiest sender and receiver over the mean. Record them with every result: they describe
the workload better than the popularity does.

**Not modelled**
* One copy per host (§7, experiment 6). A token whose experts share a host is sent once per expert.
* Copies of popular experts (EPLB).
* Which experts one token picks together. That does not change the matrix.
* GPUs that prefer different experts, unless the preferences come from a trace (§2.1).

### 2.1 Preferences from a trace

```
trace  --moe-fit-->  preference file  --moe-sample-->  demand file
(GBs, not in git)    (30 KB, in git)
```

```
python -m teccl.demand_gen moe-fit --trace traces/qwen3moe_v1.npz --layer 24 --gpus 64 --tokens-per-gpu 4096 \
    --assign mixed --seed 0 --source "<where from, licence>" -o teccl/demand_gen/preferences/<name>.json
python -m teccl.demand_gen moe-sample --groups 0-63 --preferences teccl/demand_gen/preferences/<name>.json \
    --token-bytes 2048 --phase dispatch --seed 0 -o teccl/demands/<name>.json
```

Two commands, so that a demand file can be regenerated without the trace.

| `moe-sample` input | with `--preferences` |
|---|---|
| `popularity` | From the trace: one list of weights **per GPU** |
| `experts-per-group`, `k` | From the trace |
| `tokens-per-gpu` | Set in `moe-fit`: it is also how many trace tokens each GPU gets |
| `groups`, `token-bytes`, `phase`, `seed` | As before. Use the traced model's vector size: 2048 for Qwen3-30B in FP8 |

**`moe-fit`** (`teccl/demand_gen/moe_fit.py`) puts requests on GPUs, then counts how often each GPU's tokens
picked each expert:

| `--assign` | each GPU gets |
|---|---|
| `mixed` | whole requests in random order; the last is cut to fit and its rest dropped |
| `domain` | the same, from one domain per GPU, the domains in turn |
| `long` | consecutive tokens from the middle of one long request |

`--copies 4` makes four groups, each dealing the requests out anew. A trace that is too short is refused.

**Counts to weights.** If a share `s` of a GPU's tokens picked an expert, its weight is `-ln(1 - s)`. The counts
themselves would make hot experts too cold (busiest GPU 3.27x for 3.50x), because one token picks `k` different
experts.

**Tokens are fixed by the fit** because preferences measured on few tokens are too extreme: measured on 1,024
and drawn 4,096 times, pair spread rose from 36 % to 63 % (Qwen3-30B).

**Traces.** `moe-fit` reads the whitebadlabs layout. `teccl/examples/moe_trace_import.py` fetches the needed part of
FLAME-MoE or the agent traces and writes that layout.

**Checked.** `demand_gen_test` samples every file in `teccl/demand_gen/preferences` and compares it with the
trace's own counts: under 3 % of traffic moved, busiest GPU within 3 %. By hand, busiest GPU in the trace / sampled:

| trace, layer | GPUs, assignment | trace | sampled | traffic moved |
|---|---|---|---|---|
| gpt-oss-120b, 18 | 4 x 64, mixed | 4.24 | 4.31 | 2.1 % |
| Qwen3-30B agents, 24 | 64, long | 3.07 | 3.08 | 1.6 % |
| DeepSeek-V4-Pro, 30 | 16, mixed, 1,024 tokens | 1.35 | 1.36 | 1.9 % |
| FLAME-MoE 1.7B final, 10 | 64, mixed | 1.09 | 1.10 | 2.0 % |

**The three 64-GPU cases** (dispatch, 4,096 tokens per GPU, 2,048 bytes per vector, seed 0):

| `teccl/demands/moe_..._dispatch.json` | busiest GPU | busiest host | pair spread | total |
|---|---|---|---|---|
| `flame_1.7b_final_layer18`: pretraining | 1.18 | 1.03 | 19 % | 3.22 GB |
| `qwen3_30b_layer24`: chat, math and code prompts | 2.87 | 1.23 | 36 % | 4.29 GB |
| `qwen3_30b_agents_layer24`: one long prompt per GPU | 3.08 | 1.19 | 40 % | 4.29 GB |

FLAME-MoE sends less because k = 6, not 8. It was trained with its experts over 8 GPUs; 64 is our choice, one
expert per GPU. Layer 18 is near the average of the five layers read. The traces behind the last and first:

```
python -m teccl.examples.moe_trace_import agent --requests 64 --tokens 4096 -o traces/qwen3_30b_agents.npz
python -m teccl.examples.moe_trace_import flame --model 1.7b --iteration 11029 --layers 2 10 18 \
    -o traces/flame_1.7b_final.npz
```

### 2.2 Solver inputs for the three cases

```
PYTHONPATH=. python -m teccl.examples.moe_trace_inputs_gen          # writes the six inputs
python -m teccl solve -i teccl/examples/sample_inputs/<cluster>_hierarchical_moe_<load>_dispatch.json
```

One 64-GPU group on GPUs 0-63, the other 192 GPUs idle. All six were solved on 2026-12-27. Every schedule
delivers all its data, sends nothing before it has arrived, and overloads no link. Times in ms:

| cluster | load | bound: host's NICs shared | schedule | bound: direct sends only |
|---|---|---|---|---|
| `pod256` (50 GB/s per GPU) | `flame_1.7b_final_layer18` | 0.912 | 1.008 | 1.034 |
| | `qwen3_30b_layer24` | 1.447 | 1.523 | 3.494 |
| | `qwen3_30b_agents_layer24` | 1.392 | 1.511 | 3.630 |
| `rail256dp` (2 x 50 GB/s per GPU) | `flame_1.7b_final_layer18` | 0.456 | 0.514 | 0.517 |
| | `qwen3_30b_layer24` | 0.724 | 0.778 | 1.747 |
| | `qwen3_30b_agents_layer24` | 0.696 | 0.765 | 1.815 |

No time here includes latency: 0.7 us per link is small against an epoch, so the solver counts it as zero. The
schedules include the padding to 64 KiB chunks, 3-4 %; the bounds do not.
"Direct sends only" is the busiest GPU's own NICs, a lower bound and not a simulated baseline.

* **pod256's taper is not used.** GPUs 0-63 are one pod, and the fabric inside a pod is non-blocking.
* **Changing an input can make it unsolvable.** The lowering needs the root LP's flows in whole chunks or simple
  fractions, and which fractions come back depends on the epoch length and horizon. `ROOT_EPOCHS` in the script
  holds pairs that work. If a new load fails with "coarse solution is off the declared grid" or "sub-chunk
  refinement", try other pairs.

## 3. Decisions

| decision | why |
|---|---|
| Sample one batch, not the expected matrix | Simpler, and a matrix that could occur. Popularity 0 is then not perfectly even (about 1 %); use the uniform AllToAll as the even control |
| Skew is an output, not an input | One ratio does not fix the distribution: one hot GPU and one hot host both give 1.5, but relaying helps only the first |
| Experts placed evenly and at random | The default in training and serving is by expert number, and in the traces of §4 the two give the same skew within 7 % |
| `experts-per-group`, not per cluster | A token must reach every expert inside its group |

**The archived generator.** `moe` wrote the expected matrix with the hot experts placed by rule. It is
in `demand_gen/archive/moe_expected.py`. Both pick every expert equally often. Its placements were the
problem (64 experts, 16 GPUs, popularity 1.2; the new one over 60 seeds):

| | busiest GPU | busiest host | |
|---|---|---|---|
| `moe-sample` | 2.76 (90 %: 2.18-3.86) | 1.13 (1.02-1.31) | |
| old `spread` | 2.34 | 1.41 | the 8 hottest experts all on the first host |
| old `packed` | 5.82 | 1.72 | about 1 random placement in 50,000 |

## 4. Against real routing

**Data.** [whitebadlabs/moe-routing-traces][wb] (CC-BY-4.0): the expert ids of every token and layer
on math (GSM8K), chat (WildChat) and code prompts. DeepSeek-V4-Pro is 16,384 tokens of mixed text.

**Method.** `teccl/examples/moe_trace_compare.py` packs whole requests onto GPUs until each holds 4096
prompt tokens (1024 for DeepSeek-V4-Pro), places the experts evenly, and builds the dispatch matrix.
Figures are means over 8 layers, up to 5 batches and 20 random placements.

```
PYTHONPATH=. python -m teccl.examples.moe_trace_compare <dir>/qwen3moe_v1.npz --gpus 16
```

### 4.1 How skewed real traffic is (16 GPUs, 2 hosts)

| model | experts, k | hottest expert / mean | busiest GPU / mean (by layer) | busiest host / mean |
|---|---|---|---|---|
| DeepSeek-V2-Lite | 64, 6 | 2.0 | 1.29 (1.18-1.37) | 1.03 |
| Qwen3.6-35B-A3B | 256, 8 | 5.6 | 1.44 (1.18-1.57) | 1.04 |
| Qwen3-30B-A3B | 128, 8 | 4.2 | 1.63 (1.37-1.76) | 1.06 |
| DeepSeek-V4-Pro | 384, 6 | 19.9 | 1.80 (1.46-2.55) | 1.07 |
| gpt-oss-120b | 128, 4 | 6.3 | 1.82 (1.64-2.23) | 1.08 |

On 32 GPUs, with half as many experts on each, skew grows: 1.78 (Qwen3.6), 2.12 (Qwen3) and 2.52
(gpt-oss) for the busiest GPU, 1.11, 1.16 and 1.21 for the busiest host.

On 64 GPUs in 8 hosts, one batch each except where noted:

| model, prompts | busiest GPU / mean | busiest host / mean | pair spread | hosts per token |
|---|---|---|---|---|
| DeepSeek-V2-Lite, mixed | 1.98 | 1.14 | 20 % | 4.5 of 8 |
| Qwen3.6-35B-A3B, mixed | 2.42 | 1.23 | 29 % | 5.3 |
| Qwen3-30B-A3B, mixed | 2.93 | 1.33 | 37 % | 5.3 |
| Qwen3-30B-A3B fine-tune, coding agents ([agent traces][agent]) | 3.7 | 1.44 | 45 % | 5.4 |
| gpt-oss-120b, mixed (k = 4) | 3.82 | 1.44 | 38 % | 3.3 |

These have one to four experts per GPU, so one popular expert dominates its GPU. DeepSeek-R1 on 64 GPUs has
four. The agent row takes 4096 tokens from the middle of 64 trajectories.

**Pretraining is close to even.** FLAME-MoE 1.7B on 64 GPUs with one expert each (5 layers, 4 batches):
busiest GPU 1.26x at step 1100 and 1.14x at the end; busiest host 1.05x and 1.03x; pair spread 17 % and
15 %. It is a small model, traced on its own training data.

### 4.2 Which popularity input reproduces it

Zipf and lognormal are fitted per layer to how unevenly the experts are loaded (Gini). Busiest GPU /
mean, 16 GPUs:

| model | trace | Zipf (exponent) | lognormal (sigma) | measured shares |
|---|---|---|---|---|
| DeepSeek-V2-Lite | 1.29 | 1.27 (0.27) | 1.23 (0.25) | 1.26 |
| Qwen3.6-35B-A3B | 1.44 | 1.60 (0.60) | 1.40 (0.70) | 1.41 |
| Qwen3-30B-A3B | 1.63 | 2.01 (0.74) | 1.69 (0.83) | 1.58 |
| DeepSeek-V4-Pro | 1.80 | 1.98 (0.79) | 1.58 (1.02) | 1.71 |
| gpt-oss-120b | 1.82 | 2.56 (0.85) | 2.01 (1.03) | 1.78 |

* **Use measured shares when there is a trace.** They are already accepted: `--popularity` takes one
  weight per expert.
* **Zipf's hottest expert is too hot** (Qwen3: 9.2x the mean, 4.2x in the trace). Lognormal is within
  13 % for the busiest GPU in all five, but is not built in; pass its weights as a list.
* **With Zipf, 0.3-0.85 covers these models.** 1.2, used before, is above all of them.

### 4.3 What the generator misses: GPUs prefer different experts

In the generator every GPU shares one preference, so a pair's traffic is close to (sender's share) x
(receiver's share). "Pair spread" is the typical relative distance from that product.

| model, 16 GPUs | sampler | trace, any request on any GPU | trace, one domain per GPU |
|---|---|---|---|
| DeepSeek-V2-Lite | 2 % | 9 % | 18 % |
| Qwen3.6-35B-A3B | 2 % | 14 % | 25 % |
| Qwen3-30B-A3B | 2 % | 18 % | 35 % |
| gpt-oss-120b | 3 % | 19 % | 35 % |
| DeepSeek-V4-Pro | 5 % | 27 % | 28 % |

Real tokens arrive as requests, and one request's tokens favour the same experts. Preferences per GPU, taken
from a trace, fix this (§2.1). The receivers' totals are right either way.

### 4.4 Can the matrix be predicted

* Comparing one batch's expert loads with the mean of the others, 2-7 % of the traffic goes to a
  different expert (four models; same mix of requests).
* [2612.10301] fixes the order of its connections before routing: under 2 % slower for prefill and
  training, 83 % slower for decode.

So scheduling a predicted matrix is defensible for prefill and training, not for decode. A change in
the mix of requests was not tested.

### 4.5 Limits of this comparison

* Prompt tokens only, from short requests. Decode and long prompts were not analysed.
* 64 GPUs: one batch per model, so no batch-to-batch figure. No copies of popular experts (EPLB) anywhere.
* Training is one small model. No public trace of a large model's training was found.
* GLM-5.3-Flash, also in the dataset, has too few short requests to fill a batch.
* **A published figure disagrees.** [2605.20982] reports a per-rank Gini of 0.245 for DeepSeek-V2-Lite
  on Wikipedia text at 16 ranks; here it is 0.07 on other prompts. Its per-expert max / mean for that
  model (about 18.5) also exceeds 64 / 6 = 10.7, the most a token's 6 different picks allow. Its
  figures are not used here.

## 5. Public routing traces

About 50 searches of Hugging Face's index, plus GitHub, Zenodo and arXiv, 2026-12-27. "Read" means its ids
were loaded and checked here.

| trace | models | content | size, licence | for us |
|---|---|---|---|---|
| [core12345/MoE_expert_selection_trace][core] ([2510.05497]) | DeepSeek-R1, Kimi-K2-Thinking, Llama 4 Maverick, Qwen3-235B | Prefill and up to 128 generated tokens per request; benchmark questions | 118,009 requests, 199 GB ([count][joel]); none stated | **Large models, serving.** Used by [2612.10301]. Needs a login and accepting its terms, so not read. Prompts are short: median 12-110 tokens |
| [CMU-FLAME/FLAME-MoE-Traces][flame] | FLAME-MoE 290M, 721M, 1.7B | Picks and scores during **pretraining**, 11 checkpoints, 52 M tokens each | 296 GB; Apache-2.0 | **Training.** Read. 64 experts, k = 6 |
| [Qwen3-30B coding-agent traces][agent] | Qwen3-30B-A3B fine-tune | 2,000 whole agent trajectories, up to 61,000 tokens, 93 M in total | 143 GB; CC-BY-4.0 | **Long prompts.** Read. One domain |
| [whitebadlabs/moe-routing-traces][wb] | DeepSeek-V4-Pro, DeepSeek-V2-Lite, Qwen3-30B, Qwen3.6-35B, gpt-oss-120b, GLM-5.3-Flash | Prefill and decode, with each request's domain | 1.4 GB; CC-BY-4.0 | **Start here.** Read; §4 uses it |
| [pachi33/ExpertCacheBenchmark][pachi] | DeepSeek-V4-Flash | Decode only: 4,000 requests x 512 tokens; chat, math, agent, code | 1 GB; none stated | **Decode.** One file read |
| [FungAI-api/moe-expert-traces][fung] | DeepSeek-V4-Flash, Qwen3.5 35B and 122B, Nemotron 3 30B and 120B | Every forward pass with the requests batched in it; includes news articles | 51 GB; "other", follows the prompt sets | Mid-size models, real batches. One file read |
| [werty1248 MMLU][werty] | Qwen3-30B-A3B | 56,168 questions, English and Korean, with the text | 16 GB; none stated | Same questions in two languages |
| [capacity-law-serving][q235] ([2612.15529]) | Qwen3-235B | 4 domains x 2,048 prompt tokens | 6 MB; MIT | Ungated 235B, but only 8,192 tokens. One file read |
| [Qwen3.8-Flash-Next][qwen38], also [fnMR][fnmr] | Qwen3.8-Flash-Next (512 experts, k = 10) | Ids and logits; 1,800 questions in fnMR | 1.1 TB, CC-BY-4.0; fnMR 1.75 GB | 512 experts |

**Do not use**
* `GindaChen/moe-routing-profiling-b200`: expert ids up to 650 in a "235B" trace; Qwen3-235B has 128.
* `abmfy/eplb-openevolve`: in the steps read, 8 of 256 experts hold nearly all the load.
* Hot maps and activation counts (`whitebadlabs/moe-expert-hotmaps`, `tcclaviger/...`): totals per expert.
  They can feed `--popularity`, but say nothing about which GPU sends.

### 5.1 From a trace to a demand file, exactly

`moe-fit` (§2.1) is the usual way. These steps write the trace's own counts instead of sampling from them.

A trace is `ids[token, layer, k]`: the experts each token picked. It has no GPUs in it. We choose those.

1. **Check it.** Ids are below the expert count, and no token repeats an expert.
2. **Take one layer.** Every layer is its own AllToAllV. Averaging layers hides the skew.
3. **Choose the token's GPU.** Pack whole requests onto a GPU up to the token budget (4096). For
   training, two consecutive 2,048-token sequences per GPU. Never deal out single tokens: that removes the
   pair spread of §4.3.
4. **Choose the expert's GPU.** Blocks in expert order, or a random even placement.
5. **Count** `M[s][t]`: the picks by tokens on `s` of experts on `t`.
6. **Write it.** `matrix` reads integer counts; `--scale` is the bytes of one vector.

```python
E, P = 128, 64                                    # experts, GPUs; ids: [P, 4096, k], one layer
n = np.stack([np.bincount(g.ravel(), minlength=E) for g in ids])      # picks [GPU, expert]
M = n[:, np.random.default_rng(0).permutation(E)].reshape(P, P, E // P).sum(-1)
np.savetxt("counts.txt", M, fmt="%d")             # combine: save M.T
```
```
python -m teccl.demand_gen matrix counts.txt --scale 7168 --gpus 0-63 -o teccl/demands/<name>.json
```

Checked on the agent traces: the demand file equals counts x 7168 for all 4,096 pairs.

**Reading only what is needed.** FLAME-MoE: one parquet row group, column `indices`, is 1 M tokens
(pyarrow must be recent: old versions reject the float16 `scores`). Agent traces: the `.pt` is an uncompressed
zip whose `data/7` is int16 `[tokens, 48, 8]`, so an HTTP range fetches any span of tokens.

**Prior work with the same steps.** [moe-destination-overlap-analysis][joel] does steps 1-4 for core12345 and
FLAME-MoE on 8-128 GPUs, to count tokens with the same destination GPUs. Its parsers are a good reference;
it has no licence file, so do not copy the code.

**Mentioned but not found as a download**
* MixNet ([2501.03905]): production Mixtral 8x7B training on 128 GPUs, the only real cluster traffic
  matrices found. The paper points to mixnet-project.github.io.
* [2604.23150]: over 100,000 requests on Llama 4 Maverick, DeepSeek-V3 and Qwen3-235B.

**Recording our own.** SGLang's expert-distribution recorder logs the experts chosen for every token in
its [per-token mode][sglang]. That gives any model and prompt set, but needs GPUs that fit the model.

## 6. What other papers evaluate on

| paper | MoE traffic |
|---|---|
| FasterMoE, Tutel | Synthetic dispatch patterns, Zipf in Tutel (as described by [2605.20982]) |
| RailS ([2510.19262]) | Synthetic uniform, sparse and Zipf-skewed, plus MixNet's traces |
| Ofan ([2610.07230]) | One layer of Qwen3-235B on **synthetic tokens**, 128 GPUs: busiest GPU 1.48x, 1.13x with copies of popular experts |
| Photonic circuits ([2605.26845]) | Real routing of Mixtral 8x7B, 8x22B and DeepSeek-MoE-16B |
| Optical interconnects ([2612.10301]) | The core12345 and FLAME-MoE traces; 61 / 8192 / 4096 tokens per GPU for decode / prefill / training |
| RoutePack ([2608.12146]) | Routing recorded in RL training: busiest rank 1.64x and 2.35x in the worst layer, 8 ranks |

Synthetic skew is common and accepted, and recent network papers add public traces. A Zipf sweep plus
one trace replay would match current practice. [2612.10301] is the closest precedent for sizes.

## 7. Experiments to run

In the order I would run them. rail256 and pod256 take four 64-GPU groups.

| # | experiment | shows | needs |
|---|---|---|---|
| 1 | **Trace replay on 64-GPU groups** (§5.1): gpt-oss-120b mixed, Qwen3-30B agents, and FLAME-MoE as the near-even case. DeepSeek-R1 once core12345 is open | Results on real traffic, skewed and even | The Qwen3-30B and FLAME-MoE inputs are solved (§2.2); ns-3 runs are next. Access to core12345, and an importer for it, for DeepSeek-R1 |
| 2 | **Skew sweep.** Popularity 0, 0.4, 0.8, several seeds, 4096 and 8192 tokens | How the gain over direct sends grows with skew | Nothing. W3 has seed 0 |
| 3 | **Stale schedule.** Build it for one batch, run it on the next | Whether a schedule computed in advance holds up | Experiment 1, and a rule for data the schedule did not expect |
| 4 | **Uneven prompts.** Tokens per GPU from [Mooncake's trace][mooncake] | Sender skew together with receiver skew | Nothing: `--tokens-per-gpu` takes a list |
| 5 | **Training over time.** FLAME-MoE, an early and a late checkpoint | Whether skew changes during training | Experiment 1. About 5 MB per layer and checkpoint |
| 6 | **One copy per host,** as DeepEP sends | The comparison a reviewer will ask for | Multicast AllToAllV in ncclize, and reduction for combine |

**Baselines.** Direct sends are limited by the busiest GPU's own NIC. DeepEP-style dispatch already
lands data on host-mates' NICs and forwards it over NVLink, so compare with both.

**Why experiment 6 matters.** On 32 GPUs in 4 hosts a token's 8 experts sit on 3.6 hosts (measured,
Qwen3 and Qwen3.6). One copy per host therefore sends about 2.2x less than one copy per expert.

**Leave out decode.** Its messages are small, so latency decides, and its matrix is hard to predict.

## 8. Hetero Case 1 W3

`teccl/examples/hetero_case1_w3_gen.py` uses this generator since 2026-12-27: 64 experts on 16 GPUs,
k = 8, 4096 tokens, seed 0.

| load | busiest GPU | busiest host | compared with §4.1 |
|---|---|---|---|
| `even` | 1.01 | 1.00 | control |
| `pop04` | 1.59 | 1.03 | a typical layer |
| `pop08` | 2.37 | 1.05 | the most skewed layers |

It replaced `z12_spread` and `z12_packed`. Results for those are not comparable.

[day6]: https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md
[wb]: https://huggingface.co/datasets/whitebadlabs/moe-routing-traces
[core]: https://huggingface.co/datasets/core12345/MoE_expert_selection_trace
[flame]: https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces
[agent]: https://huggingface.co/datasets/hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces
[pachi]: https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark
[werty]: https://huggingface.co/datasets/werty1248/MoE-Router-Dataset-MMMLU-Qwen3-30B-A3B
[q235]: https://github.com/Shriniwas410/capacity-law-serving
[2612.15529]: https://arxiv.org/abs/2612.15529
[fnmr]: https://github.com/IvanPanzera/fnmr-qwen3.8-flash-next
[joel]: https://github.com/Joel-Y-18/moe-destination-overlap-analysis
[fung]: https://huggingface.co/datasets/FungAI-api/moe-expert-traces
[qwen38]: https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces
[sglang]: https://docs.nvidia.com/dynamo/archive/0.8.0/backends/sglang/expert-distribution-eplb.html
[mooncake]: https://github.com/kvcache-ai/Mooncake
[2501.03905]: https://arxiv.org/abs/2501.03905
[2510.05497]: https://arxiv.org/abs/2510.05497
[2510.19262]: https://arxiv.org/abs/2510.19262
[2604.23150]: https://arxiv.org/abs/2604.23150
[2605.20982]: https://arxiv.org/abs/2605.20982
[2605.26845]: https://arxiv.org/abs/2605.26845
[2608.12146]: https://arxiv.org/abs/2608.12146
[2610.07230]: https://arxiv.org/abs/2610.07230
[2612.10301]: https://arxiv.org/abs/2612.10301
