# Continuous Fréchet consensus

Both consensus entry points accept explicit `method="frechet"`. The default is
now `"exponential_mode"`, with `kernel_alpha=1.0` by default; use `"legacy"` explicitly
for the original algorithm. Fréchet consensus minimizes the expected **squared branch-length
distance** between a consensus attachment point and the input attachments.
Each logical query contributes equally after its placement weights are
normalized. Pendant lengths do not enter the objective. The answer can lie
inside any reference edge, including an edge with no input placements.

```python
from JEST import placement_consensus, subgenome_consensus

# One result per original placement record; preserves n or nm and multiplicities.
placements = placement_consensus("input.jplace", False, method="frechet")

# With no mapping, all names belong to one group named "consensus".
placements, retained = subgenome_consensus(
    "input.jplace", True, dest_path="results", method="frechet"
)

# Optional richer API result; ordinary return shapes stay unchanged.
result = subgenome_consensus(
    "input.jplace", False, method="frechet", return_diagnostics=True
)
print(result["diagnostics"][0]["mean_squared_distance"])
# result also contains placements and remaining_placements.
```

```bash
JEST placement-consensus -i input.jplace -w -o results --method frechet
JEST subgenome-consensus -i input.jplace -w -o results --method frechet \
    --genome-map '([^_]+)_(.+)' --num-threads 4 --get-error
```

When either `write_file=True` or `get_error=True`, the method also writes
`<input>_<placement|subgenome>_consensus.tsv`. Its columns are `query` (or `group`
for grouped consensus), `consensus_label`, `edge_num`, and `distal_length`.
Per-query output has one row per distinct name, including every name in `nm`;
grouped output has one row per group, in result order.

The consensus label is the original child-node label of the selected edge.
Unnamed nodes use `edge_<edge_num>` without modifying the reference tree.
Quoted Newick labels are decoded, and TSV quoting preserves tabs or other
special characters. Labels need not be unique; the original integer edge ID
and full-precision distal coordinate identify the attachment. At a vertex,
the label follows the canonical selected edge, not necessarily that vertex's
own label. `consensus_label` is also included in the returned diagnostics and
jplace metadata.

`get_error=True` writes `<input>_<placement|subgenome>_frechet.tsv`. Columns
include group identity, original edge number, distal coordinate, logical query
count, positive placement row count, mean squared distance, root mean squared
distance, and mean distance. MSE is the optimized score; mean distance is a
separate compatibility diagnostic. Diagnostics are also included in output
jplace metadata. `return_diagnostics=True` returns a dictionary containing
`placements` and `diagnostics`, plus `remaining_placements` for grouped
consensus. Without it, the existing list / pair-of-lists return shapes remain.

## Query identity and grouping

Each distinct name in `n` or `nm` is one logical query. A multi-name record
provides the same distribution to each name, and names are assigned to groups
independently. `nm` abundance does not affect the equal-query objective.
Duplicate names, including duplicates inside one record, are rejected.
Per-record consensus preserves the entire original name list and multiplicities;
it solves identical distributions once.

A mapping file contains exactly two tab-separated columns, `query` and `group`,
with no header. Every input name needs a mapping. Extra mapping names are
allowed; conflicting assignments are rejected. A regex must match the whole
name and capture the genome in group 1 and subgenome in group 2. Groups are
returned in first-seen order. With no mapping, all queries form one group.

With `multi_copy=True` (CLI `--multi-copy`), each represented marker gets
equal total weight in its genome. Its copies that pass pre-filtering split
that weight equally, and each copy distributes its share over its placements.
Use a TSV with header `query<TAB>genome<TAB>marker`, or a full-match regex
whose first two captures identify the genome and marker. Distinct query names
identify copies; jplace abundance is ignored. Outside multi-copy mode, an optional numeric third column gives the query weight (for example, contig length). Diagnostics report the copy and marker counts used for fitting.
`edge_error=True` reports `mean_edge_distance` along the consensus-to-placement
path, counting full edges as one and partial edges by their traversed fraction.
A placement on a zero-length edge uses its child endpoint in unit-edge geometry.

## Optional pre- and post-consensus filtering

Pre-filtering defaults on and post-filtering defaults off. The stages are separate and independently controlled on
`subgenome_consensus(method="frechet")`:

```python
result = subgenome_consensus(
    "input.jplace", True, dest_path="results", method="frechet",
    pre_filter=True, post_filter=True,
    pre_alpha=0.05, post_alpha=0.05,
    trials=1000, random_placements=10, random_seed=48,
    return_diagnostics=True,
)
print(result["filtering"]["pre_filtered_queries"])
print(result["filtering"]["post_filtered_queries"])
```

```bash
JEST subgenome-consensus -i input.jplace -w -o results --method frechet \
    --pre-filter --post-filter --pre-alpha 0.05 --post-alpha 0.05 \
    --trials 1000 --random-placements 10 --random-seed 48
```

1. **Pre-consensus dispersion:** compute each subgenome's own Fréchet attachment,
   then its normalized placement-weighted **mean distance** from that point.
   Compare this score with a null distribution computed by fitting a separate
   Fréchet point to every random trial. Remove flagged queries before the group
   consensus, then recalculate query counts and give every retained name equal
   total weight. This does not replace retained distributions with their centers.
2. **Post-consensus distance:** compute each retained query's normalized
   placement-weighted mean distance to its group's exact consensus attachment.
   Calibrate using the pooled centered null described below.
   Flag distant names and exclude them from the returned retained-query list.
   The already-computed consensus is **not refitted**. Its `query_count`, position,
   pendant convention, and objective describe the pre-filtered input population.

Mean distance is in branch-length units, distinct from the MSE optimized by
Fréchet consensus. Pendant lengths never affect filtering. Post-filter scores
use the entire placement distribution, not just its per-query center.

A null trial has `random_placements` equally weighted, independent attachments,
uniform with respect to total branch length, including a positive root stem.
This is a configurable reference population, not a null conditioned on each
query's particular row count or weight profile. Sampling occurs once before
parallel work. The two stages reuse the sampled attachments but compute
**different score distributions**: pre-filter trials fit their own centers,
whereas post-filter trials share random reference positions in blocks of 100. The seed
makes repeated runs deterministic with the same build, regardless of thread
count. A zero-length tree has a degenerate zero-score null and retains zero-score
queries. Pre-filtering requires at least two random placements; trials and
thread counts must be positive.

The reported `null_percentile` is the fraction of null scores **strictly less**
than the observed score. A query is filtered when that percentile exceeds the
stage's alpha. Ties are retained conservatively. This preserves the legacy
lower-tail selection direction, without its interpolation and label-distance
limitations. A smaller alpha is stricter: 0.05 retains only scores at or below
the lower 5% of the random reference population, not everything below its 95th
percentile. These ranks are not upper-tail significance p-values. Each alpha
must lie in [0, 1]; percentile resolution is 1 / trials. `pre_alpha` and
`post_alpha` independently default to the existing `alpha` argument (0.001).

`--no-pre-filter` and `--no-post-filter` disable their respective stages.
Use `--post-filter` in place of the former grouped `--filter` flag. Python
callers can still use `filter_queries=True` to enable the post-filter. With
both stages disabled, no null generation or filtering runs. Legacy-method calls
retain their prior behavior when explicitly selected. Pre-filtering also works
with `method="exponential_mode"` as independent Fréchet-based preprocessing;
post-filtering uses the selected method’s group consensus.

Pre-filtering writes `<input>_preconsensus_null.json` when `write_file` or
`get_error` is enabled. This versioned file contains the sorted null scores,
reference-tree SHA-256, statistic/sampling identifiers, and sampling settings.
The same payload is available as `filtering.pre_null_distribution` in Python
diagnostics and consensus metadata.

Reuse it with `random_dist_path="..._preconsensus_null.json"` in Python or
`--pre-null-path ..._preconsensus_null.json` (`-r`) on the CLI, with
`--pre-filter` enabled. Both Fréchet and exponential mode accept the same cache;
it is independent of query data, grouping, cutoff, and `kernel_alpha`.
The ordered topology, tip labels, branch lengths, and `trials`, `random_placements`, and `random_seed`
must match. Internal labels and edge IDs can differ. Older caches require the exact original tree. Missing, malformed, or incompatible caches raise an error.
Legacy text-score files remain incompatible.

For example (the second run can use different placements on the same tree):

```bash
JEST subgenome-consensus -i first.jplace -w --pre-filter -o results
JEST subgenome-consensus -i second.jplace -w --pre-filter \
  -r results/first_preconsensus_null.json -o results
```

Each enabled stage defaults to ceil(10 / its alpha) trials. An explicit `--trials` overrides both stages and is required for alpha zero. Each block of 100 trials shares
one branch-length-uniform reference r (the last block can be shorter). For
each trial, subtract m(r) from its mean distance to r before pooling. Here
m(r) is mean distance to 128 fixed branch-length-uniform pilot points.
At a group consensus c, rank the observed score minus m(c) against the
sorted pooled residuals, using the same pilot points. This approximates
the local null by adjusting its location. With file or diagnostic output,
the residuals are saved as `<input>_postconsensus_null.json`. Reuse with
`--post-filter --post-null-path FILE` (Python: `post_null_path`).
Both methods accept the same cache with matching tree and sampling settings.
To reuse a pre-filter cache generated with the old 1,000-trial default,
pass `--trials 1000`.

When `write_file` or `get_error` is enabled, each enabled stage writes
`<input>_preconsensus_filter.tsv` or `<input>_postconsensus_filter.tsv`. These
contain query and group names, mean distance, null percentile, alpha, the
filter decision, and the reference edge/coordinate. With `write_file=True`,
`<input>_preconsensus_filtered.jplace` and/or
`<input>_postconsensus_filtered.jplace` contain retained **input** placements
with their original field schema. The ordinary consensus jplace and
consensus-label TSV are also written as before.

`return_diagnostics=True` additionally returns `filtering` (configuration,
per-query scores, filtered name lists, and omitted groups) and
`preconsensus_placements`. `remaining_placements` reflects both enabled stages.
Without rich diagnostics, the usual `(consensus_placements, remaining_placements)`
pair is preserved. Filtering metadata is also saved in the output jplace.
Each name in `n` or `nm` is handled independently; multiplicities are preserved
when only part of a record remains. When every subgenome in a genome fails the pre-filter, JEST warns and restores
that genome’s inputs by default. The pre-filter report distinguishes
`failed_cutoff` from actual removal (`filtered`) and lists `restored_groups`.
With `--no-keep-all-if-empty` (Python: `keep_all_if_empty=False`), those
genomes are omitted and recorded in `omitted_groups`. Other genomes continue
normally, including when post-filtering is enabled.

All phases reuse one immutable tree index. Null generation uses O(trials ×
random_placements) buffers. Pre-filtering adds per-query Fréchet solves plus
trial Fréchet solves. Post-filtering computes pooled trial scores once and
evaluates 128 pilot distances per retained genome plus the observed distances.

## Coordinates, validation, and output

The parser retains original unsigned 64-bit edge IDs and reads lengths directly
as doubles. `fields` must uniquely name `edge_num`, `like_weight_ratio`, and
`distal_length`; their order is arbitrary. Distal length is measured from the
child endpoint. Finite negative distal and pendant lengths are clamped to zero.
A warning reports the number of affected rows for each field. Distal lengths
above the edge length are errors beyond a roundoff tolerance of
`32 * double epsilon * edge_length`. Nonfinite lengths, invalid weights,
empty distributions, unknown edges, and malformed rows are errors.

Zero-length connected components are contracted. Vertices use the smallest
original incident edge ID, including zero-length edges within their component.
A positive annotated root stem is represented by an edge to a synthetic parent;
a zero root annotation represents the root point. Positive unannotated root
stems are rejected. Quoted labels, including doubled quote escapes, and
multifurcations are supported. General Newick bracket comments are not supported
and are rejected. Parsing and traversal are iterative, including on deep combs.

The original annotated tree and nonconflicting top-level metadata are preserved.
Output fields are explicitly:

```text
edge_num, likelihood, like_weight_ratio, distal_length, pendant_length
```

There is one output row with weight 1. Coordinates use full double precision.
Likelihood is a documented zero placeholder, not an estimated sequence
likelihood. Pendant length is the equal-query mixture mean when the input has
that column, otherwise a documented zero placeholder. Input-specific extra
placement columns are dropped. Metadata under `frechet` describes these
conventions and contains the diagnostics.

Accumulated depths and moments use `long double` (whose precision is platform
dependent). Selection uses first-moment directional derivatives and nonnegative
complementary sums, avoiding cancellation in minimized second-moment values.
The final objective is independently recomputed at the serialized coordinate.
Interior placement segments use differences of distal coordinates on their own
edge, preserving separations smaller than the precision of absolute root depths.
Positive tree branches that collapse at root-depth precision and objectives
that exceed double range still fail explicitly.
This is floating-point computation, not arbitrary-precision arithmetic.

## Build and test

Rebuild the extension after pulling these sources; an older `_CTree.so` does not
contain the new solver. Python 3.12+ is needed by the existing Python source.
SWIG and a C++17 compiler with OpenMP are required.

```bash
# Linux; optional argument can override the Python include directory.
PYTHON=python3 SWIG=swig CXX=g++ bash JEST/compile_CTree.sh

# macOS / Apple clang, after installing libomp:
PYTHON=python3 SWIG=swig CXX=clang++ OPENMP_PREFIX="$(brew --prefix libomp)" \
    bash JEST/compile_CTree.sh

python -m pip install .
python -m pytest test/test_frechet.py test/test_frechet_filtering.py -q
PYTHONPATH=. python test/benchmark_tree_consensus.py --nodes 100000
```

The build generates `JEST/CTree.py` and `JEST/cbinder/CTree_wrap.cxx`; do not edit
those generated files. The package includes the compiled extension and generated
proxy, and wheels carry an interpreter/platform tag. As before, `setup.py` does
not itself compile the extension. Install the existing runtime dependencies
(`typer`, `treeswift`, `numpy`, `scipy`) and test dependency `pytest` as needed.

Tests cover the analytic examples, 2,000 seeded random-tree comparisons against
an exhaustive original-segment oracle, root/subdivision invariance, zero edges,
positive root stems, deep chains, arbitrary field order, large integer IDs,
sub-1e-4 coordinates, grouping, validation, serial/parallel agreement, API/CLI
routing, and legacy wrapper compatibility. Filtering tests cover independent
stage controls, analytic dispersion scores, stage-specific null calibration,
partial multi-name retention, omitted groups, index reuse, deterministic
parallel execution, CLI outputs, and disabled-filter bypass.

## Index lifetime and complexity

`JEST.CTree.TreeConsensusIndex(tree)` is immutable and can solve successive numeric
batches without rebuilding the index. `solve_batch` accepts integer edge IDs,
double distal coordinates, positive double weights, group offsets, query counts,
and a positive thread count. Callers of this low-level interface must normalize
each logical query themselves; the Python consensus wrapper handles this policy.
Offsets begin at 0 and end at the row count, with no empty groups. Empty batches
use offsets `[0]` and return no results. The index owns its state; make a new one
when the reference changes. Batches can be released independently of the index.

The shared Euler-tour RMQ and binary-ancestor index costs O(n log n) time and
memory. A group with k positive rows uses O(k) local memory and
O(k log(k+1) + log n) time, including one final original-edge lookup. There are no
per-group reference-tree traversals, reference-sized scratch resets, or tree
copies. OpenMP parallelizes independent groups, writes preallocated result
slots, and reports captured worker errors after the parallel region.

The optional last `solve_batch` argument `profile=True` enables timing fields
on each result for virtual-tree construction, moment solving, final edge lookup,
and direct objective verification. These are worker elapsed times; their sum
across parallel workers is not batch wall time. Profiling defaults to off.

## Measured performance

Measured on 2026-11-20 using macOS, x86_64 Python 3.12 under Rosetta,
Apple clang, `-O3`, and OpenMP. Each batch contains 1,000 groups. The reference
is a chain; the table uses observations spread over its entire length. Timings
include SWIG numeric-buffer conversion and optional per-group profiling, but
exclude Python jplace parsing/normalization. These are single-run measurements,
not universal throughput claims.

| Reference edges | Index (ms) | k | Serial batch (ms) | 4-thread batch (ms) | Serial groups/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 4.9 | 2 | 10.34 | 2.98 | 96,702 |
| 10,000 | 4.9 | 128 | 577.73 | 161.96 | 1,731 |
| 100,000 | 47.0 | 2 | 10.38 | 2.79 | 96,379 |
| 100,000 | 47.0 | 128 | 546.13 | 151.20 | 1,831 |
| 300,000 | 146.3 | 2 | 10.32 | 2.93 | 96,886 |
| 300,000 | 146.3 | 128 | 555.58 | 158.02 | 1,800 |

For the 300,000-edge reference with k=128, summed serial worker times in
milliseconds per 1,000 groups were:

| Virtual-tree construction | Moments and selection | Original-edge lookup | Objective verification |
| ---: | ---: | ---: | ---: |
| 94.86 | 335.46 | 0.61 | 96.14 |

Peak process RSS (including Python imports and retained batch buffers) was 136 MiB at 10,000 edges, 184 MiB at 100,000 edges, 320 MiB at 300,000 edges. Diagnostic JSON serialization took 1.9–3.7 ms per 1,000 results.

The solve times stay approximately flat as intervening path length grows at
fixed k; index construction and index memory grow with reference size. Raw
measurements, including clustered observations, both thread counts, phase
worker times, and RSS, are in [frechet_benchmark.jsonl](frechet_benchmark.jsonl).
The benchmark script can reproduce these measurements on other machines.

An alternative `method="exponential_mode"` maximizes expected exponential
proximity using the same index, grouping, and serialization. It uses `kernel_alpha=1.0` by default and supports both filtering stages. See
[exponential-mode documentation](exponential_mode.md) for its objective,
deterministic tie policy, API, and diagnostics.

### Shared code names and compatibility

The method-neutral implementation is `JEST/tree_consensus.py` and
`JEST/cbinder/tree_consensus.{h,cpp}`. Its shared public types are
`TreeConsensusIndex`, `ConsensusResult`, and `TreePoint` (`ConsensusResults` and
`TreePoints` for the SWIG vectors). `JEST.frechet.consensus` and
`JEST.frechet.run` remain compatible imports, and the old `FrechetTreeIndex`,
`FrechetResult`, `FrechetPoint`, and vector names remain Python aliases. C++
callers can still include `frechet_consensus.h` for the corresponding type aliases.
Use `test/benchmark_tree_consensus.py` for either method; the previous benchmark
script remains a forwarding entry point. Method selectors, output filenames,
metadata keys, and the existing `solve_batch` signature have not changed.
Fréchet-specific filtering stays in `frechet_filtering.py`.
