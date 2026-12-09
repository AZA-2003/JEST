# JEST changelog

Changes on the consensus development branch since the 0.3.2 main branch.

## 0.4.13

- The pre-filter TSV now reports `mean_distance_to_genome_consensus` for every input contig, including those excluded from fitting. The field is blank when the genome has no consensus.

## 0.4.12

- Fixed a precision error in Fréchet and exponential consensus when placements on the same edge have nearly identical distal coordinates.

## 0.4.11

- Fréchet and exponential grouped consensus now accept a positive numeric third genome-map column to weight retained queries by contig length or another query weight.

## 0.4.10

- Grouped consensus now uses `--pre-alpha` and `--post-alpha`, each defaulting to 0.001. Use `--post-filter` in place of the former `--filter` flag. The Filtering help panel follows the order of the stages.
- Each enabled indexed stage defaults to `ceil(10 / alpha)` null trials. An explicit `--trials` overrides both counts. Legacy consensus sizes its shared null using the stricter enabled cutoff.

## 0.4.9

- Use `--pre-null-path` for the pre-filter cache. The CLI also accepts `--random-dist-path` and `-r`. Grouped consensus help lists both null paths together.

## 0.4.8

- Indexed commands clamp finite negative distal and pendant lengths to zero and warn once per input with a count for each field.


- Grouped consensus restores subgenomes by default when all copies in a genome fail the pre-filter. Use `--no-keep-all-if-empty` to omit the genome.
- Indexed methods accept finite negative input pendant lengths and clamp them to zero when summarizing consensus pendant length.

## 0.4.6

- Added marker-balanced multi-copy weighting to exponential and Fréchet consensus. Copies of the same marker in a genome split its vote after pre-filtering.

## 0.4.5

- Integrated the v0.3.3 legacy filtering fixes, including matching retained placements by query name. Grouped consensus accepts `--alpha-pre` and `--alpha-post` as aliases for `--pre-alpha` and `--post-alpha`.
- Declared Typer as a package dependency.

## 0.4.4

- **Grouped pre-filtering is now on by default** for exponential and Fréchet consensus. Use `--no-pre-filter` to disable it. Post-filtering remains opt-in. Supplying a stage-specific cutoff or cache for a disabled stage raises an error.
- Both indexed consensus commands read gzipped jplace files. Their `--edge-error` diagnostic measures path distance in unit edges, including fractional distances within edges.
- Both null generators accept plain Newick trees without internal labels or edge numbers. New caches match by ordered tree geometry and tip labels. Older caches still require their original jplace tree string.
- The generic benchmark defaults to exponential mode. The Fréchet-specific benchmark and Python entry points default to Fréchet. Legacy commands reject unsupported seed overrides.
- `JEST --version` prints the installed version. CLI commands also print their version to standard error at startup.

## 0.4.3

- Both consensus methods support post-filtering against a shared, centered null distribution. The cutoff adjusts to each genome’s consensus position using mean distance to 128 pilot points. The default trial count increased from 1,000 to 10,000.
- Generate pre-filter caches with `random-placement-uncertainty` and post-filter caches with `random-placement-dispersion`. Reuse them with `-r` and `--post-null-path`, respectively. The uncertainty generator retains legacy text output through `--method legacy`.

## 0.4.2

- `uncertainty-score` and the consensus pre-filter share indexed scoring around each subgenome’s own Fréchet mean. The standalone command accepts a pre-filter cache. Use `--method legacy` for its previous highest-likelihood-placement calculation.

## 0.4.1

- Pre-filtering can save and reload its null distribution. The same versioned JSON cache works with Fréchet and exponential consensus.

## 0.4.0

- Added continuous Fréchet mean and exponential kernel consensus on an indexed reference tree. **Exponential mode became the default**, with `kernel_alpha=1`. Select `--method frechet` for the Fréchet mean or `--method legacy` for the previous consensus algorithm.
- Added consensus-label TSV output with edge identifiers and positions, placement diagnostics, and equal-query weighting for grouped consensus.
- Added independent pre- and post-consensus filtering for Fréchet and Fréchet-based pre-filtering for exponential mode. Both stages were initially opt-in.
