# JEST
The Jplace Evaluation and Scoring Tool (JEST) is a Python3-based tool for evaluating and summarizing placement results (saved in a JSON-format known as a jplace file) allowing for post-placement analysis.   

The tool consists of three main features:
- **placement uncertainty score**  
measures confidence of a query placement when compared to randomly placing on a tree. This is applicable when the algorithm provides multiple placements and the ground truth is unknown. This also includes removing queries that have high uncertainty scores, providing a jplace file with these queries excluded.
- **placement-based consensus**  
summarizes the placements of a given query to a single placement on the tree-- also known as the consensus placement.
Note that this algorithm handles each query independently of the other.
- **subgenome-based consensus**  
This works similarly to placement-based consensus but pools different queries, based on a mapping, into a single consensus. This is useful in cases where each query in the jplace file is a subgenome that belongs to some genome.

Other features include measuring the sum of distances between a true placement and the query's placements weighed by their likelihood ratio. 
For detialed documentation and tutorial, please refer to the [Wiki](https://github.com/AZA-2003/JEST/wiki)

While JEST is a Python library, its main implementations wrap around functions written in C++ to allow for speed and multi-threading-support. As such, [CompactTree](https://github.com/niemasd/CompactTree) is used for tree parsing and manipulation thereby only supporting the [Newick tree format](https://en.wikipedia.org/wiki/Newick_format) with no complex annotations (only node labels and edge lengths).

## Setup
JEST can be installed using `pip` under the name JEST-Phylo:  
```bash
pip install JEST-Phylo
```
While it is recommended to use `pip` for installation, it is possible to set up JEST by cloning the repository and running the following steps:
```bash
cd JEST/JEST/
bash compile_CTree.sh
export PYTHONPATH=$PYTHONPATH:<absolute path to github clone>
```
After setup, JEST can be used in any Python3 file by importing as follows:
```Python3
import JEST
```
To make use of JEST as a CLI command, install `typer` in your environment:
```bash
pip install typer
```
To test out the CLI:
```bash
JEST --help
```
## Usage (with a toy example)



## Continuous Fréchet consensus

Use `method="frechet"` in `placement_consensus` or `subgenome_consensus`, or
`--method frechet` in the CLI, to minimize expected squared attachment distance
with equal total weight per query. In version 0.4.0, the default is `exponential_mode` with
`--kernel-alpha 1` (Python: `kernel_alpha=1.0`) when the rate is omitted. Select
`--method legacy` explicitly to retain the original algorithm.

See [Fréchet consensus usage, conventions, and build instructions](docs/frechet_consensus.md).
Rebuild the SWIG extension before using the new method.

For optional subgenome preprocessing with either indexed method, use
`--pre-filter` (dispersion around each query's own Fréchet consensus).
`--post-filter` measures distance from the selected method’s group consensus.
Reuse its centered null with `--post-null-path <input>_postconsensus_null.json`. Pre-filtering defaults on (disable with `--no-pre-filter`); post-filtering defaults off. `--pre-alpha` and `--post-alpha` control
their separate null-percentile cutoffs (each defaults to 0.001). Each stage uses 10 divided by its cutoff, rounded up, for its trial count unless you supply `--trials`. See the usage guide for scoring and
retained-query output semantics.

For exponential proximity modes, use `--method exponential_mode --kernel-alpha A`
to override the default decay rate of 1 with a positive value. This method shares equal-query weighting
and the tree index with Fréchet consensus, but can return multiple numerical
modes (resolved deterministically) and has its own `kernel_score` diagnostic.
See [exponential-mode usage and numerical conventions](docs/exponential_mode.md).

To generate reusable nulls before scoring, supply the reference jplace file
(or its Newick tree, with or without internal labels or edge numbers) and use matching sampling settings:

```bash
JEST random-placement-uncertainty -t reference.jplace -o pre.json
JEST random-placement-dispersion -t reference.jplace -o post.json
JEST uncertainty-score -i sample.jplace -w --pre-null-path pre.json
JEST subgenome-consensus -i sample.jplace -w --pre-filter --pre-null-path pre.json --post-filter --post-null-path post.json
```

Use `random-placement-uncertainty --method legacy` with a Newick tree to
generate the text score file for legacy commands.

See the [changelog](CHANGELOG.md) for version history and changes to defaults.

For a genome with repeated marker genes, use `subgenome-consensus --multi-copy
--genome-map markers.tsv`. Supply a tab-separated header and one row per query:

```tsv
query	genome	marker
seq1	MAG17	rpoB
seq2	MAG17	rpoB
seq3	MAG17	recA
```

Each distinct jplace query name identifies one copy. Use its exact name in the
`query` column and repeat the same `genome` and `marker` values for sibling copies.
Copy numbers and abundance counts are unnecessary. Alternatively, supply a
full-match regex whose first two capture groups identify genome and marker.

If all three copies pass the pre-filter, their consensus weights are 1/4,
1/4, and 1/2. Both indexed methods use every retained copy’s placement distribution.

If all subgenomes of a genome fail the pre-filter, JEST warns and uses all of
them to fit that genome’s consensus. Other genomes keep their usual filtering.
Pass `--no-keep-all-if-empty` to omit such genomes instead. Optional
post-filtering still runs on the queries used for consensus.

To weight grouped consensus by contig length, pass a tab-separated genome map
with rows `query<TAB>genome<TAB>length` to `--genome-map`. The existing
headerless format works; an optional header is `query<TAB>genome<TAB>weight`.
Each retained query contributes in proportion to its finite positive weight.
Two-column rows have weight 1. For example, contigs of lengths 1,000 and 4,000
in one genome contribute 20% and 80%, respectively. This format applies to
both exponential and Fréchet consensus. In multi-copy mode the third column
continues to identify the marker.

The pre-filter TSV reports `mean_distance_to_genome_consensus` for every
input contig, including contigs excluded from fitting. It averages distances
from the contig’s placements to the fitted genome consensus using normalized
placement weights. The field is blank if the genome was omitted.
