"""Filtering tests use the rebuilt native index and independent distance checks."""
import csv
import json
import math
from copy import deepcopy

import pytest
from typer.testing import CliRunner
from JEST import subgenome_consensus
from JEST.JEST import app
from JEST.CTree import TreeConsensusIndex
from functools import partial
from JEST.tree_consensus import consensus as indexed_consensus

# These regression suites intentionally exercise the explicit Frechet method.
consensus = partial(indexed_consensus, method="frechet")
from JEST.frechet_filtering import filtered_consensus, _score


def document(rows, names=None):
    return {"tree": "(tip:10{9});", "fields": ["edge_num", "like_weight_ratio", "distal_length"],
            "placements": [{"n": [names[i] if names else f"q{i}"], "p": [[9, w, d] for d, w in row]}
                           for i, row in enumerate(rows)], "metadata": {"source": "test"}}


def filtered(doc, **kwargs):
    options = dict(method="frechet", genome_map="", num_threads=1, pre_filter=False, post_filter=False,
                   pre_alpha=.05, post_alpha=.05, trials=128, random_placements=10, random_seed=48)
    options.update(kwargs)
    return filtered_consensus(doc, **options)


def test_pre_filter_uses_own_center_then_equal_query_pooling():
    doc = document([[(0, 1)], [(10, 1)], [(0, 1), (10, 1)]])
    out, diagnostics, remaining, before, report = filtered(doc, pre_filter=True)
    assert [s["mean_distance"] for s in report["pre_scores"]] == [0, 0, 5]
    assert [s["reference_distal_length"] for s in report["pre_scores"]] == [0, 10, 5]
    assert report["pre_filtered_queries"] == ["q2"]
    assert [r["n"] for r in before] == [["q0"], ["q1"]]
    assert remaining == before
    assert diagnostics[0]["query_count"] == 2
    assert out["placements"][0]["p"][0][3] == 5
    expected, expected_diagnostics = consensus({**doc, "placements": before}, grouped=True)
    assert out["placements"] == expected["placements"]
    assert diagnostics == expected_diagnostics


def test_post_filter_is_point_aware_and_does_not_refit():
    doc = document([[(0, 1)], [(0, 1)], [(0, 1)], [(10, 1)]])
    out, diagnostics, remaining, before, report = filtered(doc, post_filter=True, post_alpha=.5)
    assert before == doc["placements"]
    assert out["placements"][0]["p"][0][3] == 2.5
    assert [s["mean_distance"] for s in report["post_scores"]] == [2.5, 2.5, 2.5, 7.5]
    assert report["post_filtered_queries"] == ["q3"]
    assert len(remaining) == 3
    assert diagnostics[0]["query_count"] == 4  # consensus still uses all pre-retained queries
    refit, _ = consensus({**doc, "placements": remaining}, grouped=True)
    assert refit["placements"] != out["placements"]
    assert report["pre_scores"] == []


def test_both_stages_renormalize_and_preserve_partial_nm():
    doc = document([[(0, 1)], [(0, 1)], [(0, 1)], [(10, 1)], [(0, 1), (10, 1)]],
                   ["A_1", "A_2", "A_3", "A_out", "A_diffuse"])
    doc["placements"][3] = {"nm": [["A_out", 100], ["B_good", 2]], "p": doc["placements"][3]["p"]}
    out, diagnostics, remaining, before, report = filtered(doc, pre_filter=True, post_filter=True,
                                                         genome_map=r"(.*)_(.*)", post_alpha=.5)
    assert report["pre_filtered_queries"] == ["A_diffuse"]
    assert report["post_filtered_queries"] == ["A_out"]
    assert before[3]["nm"] == [["A_out", 100], ["B_good", 2]]
    assert remaining[3]["nm"] == [["B_good", 2]]
    assert [d["query_count"] for d in diagnostics] == [4, 1]
    assert [p["n"] for p in out["placements"]] == [["A"], ["B"]]
    assert doc["placements"][3]["nm"][0][0] == "A_out"  # no mutation


def test_null_sampling_and_distance_primitives():
    index = TreeConsensusIndex("(a:1{1},b:3{2}):2{3};")
    assert list(index.random_points(0, 42)) == []
    with pytest.raises((OverflowError, TypeError)):
        index.random_points(-1, 42)
    a = [(p.edge_num, p.distal_length) for p in index.random_points(10000, 42)]
    b = [(p.edge_num, p.distal_length) for p in index.random_points(10000, 42)]
    assert a == b
    for edge, length in [(1, 1), (2, 3), (3, 2)]:
        selected = [d for e, d in a if e == edge]
        assert len(selected) / len(a) == pytest.approx(length / 6, abs=.02)
        assert all(0 <= d <= length for d in selected)
    # a's tip to b's tip is 4; a's tip to synthetic proximal root is 3.
    scores = index.mean_distance_batch([2, 3], [0, 2], [.25, .75], [0, 2], [1], [0], 4)
    assert list(scores) == [3.25]
    assert list(index.mean_distance_batch([], [], [], [0], [], [], 4)) == []
    for args in [([1], [0], [1], [0, 1], [1], [2], 1),
                 ([1], [0], [1], [0, 0], [1], [0], 1),
                 ([1], [0], [-1], [0, 1], [1], [0], 1)]:
        with pytest.raises(ValueError):
            index.mean_distance_batch(*args)


def test_seed_thread_reproducibility_and_stage_specific_calibration():
    doc = document([[(0, 1)], [(0, 1)], [(10, 1)], [(3, 1), (7, 1)]])
    first = filtered(doc, pre_filter=True, post_filter=True, pre_alpha=1, post_alpha=1)
    parallel = filtered(doc, pre_filter=True, post_filter=True, pre_alpha=1, post_alpha=1, num_threads=4)
    assert first == parallel
    report = first[-1]
    # Independently reconstruct each stage's null distribution.
    index = TreeConsensusIndex(doc["tree"])
    samples = list(index.random_points(1280, 48))
    pre_null, post_null = [], []
    center = first[1][0]["distal_length"]
    pilot = [p.distal_length for p in index.random_points(128, 49)]
    refs = list(index.random_points(2, 50))
    def correction(c):
        return math.fsum(abs(p-c) for p in pilot) / 128
    for i in range(128):
        ds = [p.distal_length for p in samples[i*10:(i+1)*10]]
        own = math.fsum(ds) / 10
        pre_null.append(math.fsum(abs(d-own) for d in ds) / 10)
        r = refs[i//100].distal_length
        post_null.append(math.fsum(abs(d-r) for d in ds) / 10 - correction(r) + correction(center))
    for stage, null in [("pre", pre_null), ("post", post_null)]:
        for score in report[f"{stage}_scores"]:
            expected = sum(x < score["mean_distance"] for x in null) / len(null)
            assert score["null_percentile"] == expected
    assert pre_null != post_null


def test_percentile_direction_and_ties():
    ref = {"edge_num": 9, "distal_length": 1}
    assert _score("q", "g", 0, [0, 0, 0], 0, ref)["filtered"] is False
    assert _score("q", "g", 2, [1, 2, 3, 4], .25, ref)["filtered"] is False
    assert _score("q", "g", 5, [1, 2, 3, 4], .25, ref)["filtered"] is True


def test_zero_tree_and_empty_groups(tmp_path):
    doc = document([[(0, 1)]])
    doc["tree"] = "(tip:0{9});"
    out, diag, remaining, before, report = filtered(doc, pre_filter=True, post_filter=True,
                                                  pre_alpha=0, post_alpha=0)
    assert len(remaining) == 1
    assert report["pre_scores"][0]["mean_distance"] == 0
    assert report["post_scores"][0]["null_percentile"] == 0
    doc = document([[(0, 1), (10, 1)]])
    path = tmp_path / "empty.jplace"
    path.write_text(json.dumps(doc))
    result = subgenome_consensus(str(path), True, str(tmp_path), method="frechet",
                                pre_filter=True, keep_all_if_empty=False, post_filter=True, trials=32, get_error=True,
                                return_diagnostics=True)
    assert result["placements"] == []
    assert result["remaining_placements"] == []
    assert result["filtering"]["omitted_groups"] == ["consensus"]
    assert result["filtering"]["post_scores"] == []
    for filename in ["empty_subgenome_consensus.tsv", "empty_subgenome_frechet.tsv", "empty_postconsensus_filter.tsv"]:
        assert len((tmp_path / filename).read_text().splitlines()) == 1
    assert json.loads((tmp_path / "empty_preconsensus_filtered.jplace").read_text())["placements"] == []


@pytest.mark.parametrize("options", [
    {"pre_alpha": -1}, {"pre_alpha": float("nan")}, {"post_alpha": 2},
    {"trials": 0}, {"random_placements": 1}, {"random_seed": -1},
    {"random_seed": 2**64}, {"random_dist_path": "legacy.txt"},
])
def test_filter_option_validation(options):
    with pytest.raises(ValueError):
        filtered(document([[(0, 1)]]), pre_filter=True, post_filter=True, **options)


def test_disabled_filters_and_alias_cli_outputs(tmp_path, monkeypatch):
    doc = document([[(0, 1)], [(0, 1)], [(0, 1)], [(10, 1)]])
    path = tmp_path / "input.jplace"
    path.write_text(json.dumps(doc))
    original = TreeConsensusIndex.random_points
    def forbidden(*args):
        raise AssertionError("Disabled filtering generated a null distribution")
    monkeypatch.setattr(TreeConsensusIndex, "random_points", forbidden)
    baseline = subgenome_consensus(str(path), False, method="frechet", trials=0, pre_filter=False)
    assert baseline[1] == doc["placements"]
    monkeypatch.setattr(TreeConsensusIndex, "random_points", original)
    aliased = subgenome_consensus(str(path), False, method="frechet", filter_queries=True, trials=32)
    explicit = subgenome_consensus(str(path), False, method="frechet", post_filter=True, trials=32)
    assert aliased == explicit
    cli = CliRunner().invoke(app, ["subgenome-consensus", "-i", str(path), "-w", "-o", str(tmp_path),
        "--method", "frechet", "--pre-filter", "--post-filter", "--pre-alpha", "0.1", "--post-alpha", "0.5", "--trials", "32"])
    assert cli.exit_code == 0, cli.output + str(cli.exception)
    for stage in ["pre", "post"]:
        with (tmp_path / f"input_{stage}consensus_filter.tsv").open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert len(rows) == 4
        assert all(r["alpha"] == ("0.1" if stage == "pre" else "0.5") for r in rows)
    saved = json.loads((tmp_path / "input_postconsensus_filtered.jplace").read_text())
    assert len(saved["placements"]) == 3
    assert saved["fields"] == doc["fields"]
    with pytest.raises(ValueError, match="Legacy consensus"):
        subgenome_consensus(str(path), False, method="legacy", pre_filter=False)


def test_index_reused_partial_empty_groups_mapping_and_weight_invariance(tmp_path, monkeypatch):
    import JEST.tree_consensus as module
    actual = module.TreeConsensusIndex
    constructed = []
    def counted(tree):
        constructed.append(tree)
        return actual(tree)
    monkeypatch.setattr(module, "TreeConsensusIndex", counted)
    doc = document([[(0, 1)], [(0, 1), (10, 1)]], ["good", "bad"])
    mapping = tmp_path / "map.tsv"
    mapping.write_text("good\tA\nbad\tB\n")
    first = filtered(doc, pre_filter=True, post_filter=True, keep_all_if_empty=False, genome_map=str(mapping))
    assert len(constructed) == 1
    assert first[-1]["omitted_groups"] == ["B"]
    assert first[0]["placements"][0]["n"] == ["A"]
    assert len(first[0]["placements"]) == 1
    doc["placements"][1]["p"] = [[9, 1e100, 0], [9, .5e100, 10], [9, .5e100, 10]]
    second = filtered(doc, pre_filter=True, post_filter=True, keep_all_if_empty=False, genome_map=str(mapping))
    assert first[-1] == second[-1]
    assert first[0]["placements"] == second[0]["placements"]
    assert len(constructed) == 2


def test_post_distance_uses_full_distribution_not_only_query_center():
    # Both queries have center 5, but the dispersed query is 5 units from it.
    doc = document([[(5, 1)], [(0, 1), (10, 1)]])
    out, _, _, _, report = filtered(doc, post_filter=True)
    assert out["placements"][0]["p"][0][3] == 5
    assert [s["mean_distance"] for s in report["post_scores"]] == [0, 5]
    assert report["post_filtered_queries"] == ["q1"]


@pytest.mark.parametrize("method", ["frechet", "exponential_mode"])
def test_pre_null_output_and_cross_method_reuse(tmp_path, monkeypatch, method):
    doc = document([[(0, 1)], [(10, 1)], [(0, 1), (10, 1)]])
    path = tmp_path / "input.jplace"
    path.write_text(json.dumps(doc))
    options = dict(pre_filter=True, trials=128, return_diagnostics=True)
    original = subgenome_consensus(str(path), True, dest_path=str(tmp_path), method=method, **options)
    cache_path = tmp_path / "input_preconsensus_null.json"
    cache = json.loads(cache_path.read_text())
    assert len(cache["scores"]) == 128
    assert cache == original["filtering"]["pre_null_distribution"]

    def no_sampling(*args):
        raise AssertionError("Cached pre-filtering must not generate random points")
    monkeypatch.setattr(TreeConsensusIndex, "random_points", no_sampling)
    other_method = "frechet" if method == "exponential_mode" else "exponential_mode"
    reused = subgenome_consensus(str(path), False, method=other_method,
                                random_dist_path=str(cache_path), **options)
    assert reused["filtering"]["pre_scores"] == original["filtering"]["pre_scores"]
    assert reused["remaining_placements"] == original["remaining_placements"]
    assert reused["filtering"]["pre_null_distribution"] == cache


@pytest.mark.parametrize("change", ["tree", "trials", "random_placements", "random_seed",
                                    "version", "statistic", "short", "negative", "nan", "legacy"])
def test_pre_null_cache_validation(tmp_path, change):
    doc = document([[(0, 1)]])
    cache = filtered(doc, pre_filter=True)[-1]["pre_null_distribution"]
    options = {}
    if change == "tree":
        doc["tree"] = "(tip:11{9});"
    elif change in ("trials", "random_placements", "random_seed"):
        options[change] = cache[change] + 1
    elif change in ("version", "statistic"):
        cache[change] = "unsupported"
    elif change == "short":
        cache["scores"].pop()
    elif change == "negative":
        cache["scores"][0] = -1
    elif change == "nan":
        cache["scores"][0] = float("nan")
    elif change == "legacy":
        cache = [1, 2, 3]
    path = tmp_path / "null.json"
    path.write_text(json.dumps(cache))
    with pytest.raises(ValueError):
        filtered(doc, pre_filter=True, random_dist_path=str(path), **options)


def test_cached_pre_null_with_post_filter(tmp_path):
    doc = document([[(0, 1)], [(0, 1)], [(10, 1)], [(0, 1), (10, 1)]])
    original = filtered(doc, pre_filter=True, post_filter=True)
    path = tmp_path / "null.json"
    path.write_text(json.dumps(original[-1]["pre_null_distribution"]))
    reused = filtered(doc, pre_filter=True, post_filter=True, random_dist_path=str(path))
    assert reused == original


def test_pre_null_cli_round_trip(tmp_path):
    path = tmp_path / "input.jplace"
    path.write_text(json.dumps(document([[(0, 1)], [(10, 1)]])))
    args = ["subgenome-consensus", "-i", str(path), "-w", "--pre-filter",
            "--trials", "32", "-o", str(tmp_path)]
    runner = CliRunner()
    generated = runner.invoke(app, args + ["--method", "frechet"])
    assert generated.exit_code == 0, generated.output
    cache = tmp_path / "input_preconsensus_null.json"
    before = cache.read_text()
    reused = runner.invoke(app, args + ["-r", str(cache)])
    assert reused.exit_code == 0, reused.output
    assert cache.read_text() == before


def test_standalone_uncertainty_matches_prefilter(tmp_path):
    from JEST import uncertainty_score
    doc = document([[(0, 3), (8, 1)], [(4, 1)]])
    path = tmp_path / "input.jplace"
    path.write_text(json.dumps(doc))
    report = filtered(doc, pre_filter=True)[-1]
    scores = uncertainty_score(str(path), False, dest_path=str(tmp_path), trials=128)
    assert scores == {row["query"]: row["null_percentile"] for row in report["pre_scores"]}
    rows = (tmp_path / "input_uncertainty.txt").read_text().splitlines()
    # Center at 2: weighted distance 3; best placement at 0 would give 2.
    assert float(rows[1].split("\t")[1]) == pytest.approx(3)


def test_standalone_generators_feed_cli_filters(tmp_path):
    doc = document([[(0, 1)], [(8, 1)]])
    path = tmp_path / "sample.jplace"
    path.write_text(json.dumps(doc))
    runner = CliRunner()
    settings = ["--trials", "103", "--random-seed", "14"]
    for command, cache in [("uncertainty", "pre"), ("dispersion", "post")]:
        result = runner.invoke(app, [f"random-placement-{command}", "-t", str(path),
                                     "-o", str(tmp_path / cache), *settings])
        assert result.exit_code == 0, result.exception
    common = ["-i", str(path), "-w", "-o", str(tmp_path), *settings]
    for command in [["uncertainty-score", "-r", str(tmp_path / "pre")],
                    ["subgenome-consensus", "--pre-filter", "-r", str(tmp_path / "pre"),
                     "--post-filter", "--post-null-path", str(tmp_path / "post")]]:
        result = runner.invoke(app, [*command, *common])
        assert result.exit_code == 0, result.exception


def test_plain_newick_cache_gzip_and_fractional_edge_error(tmp_path):
    import gzip
    from JEST import random_placement_dispersion, random_placement_uncertainty
    doc = document([[(2, 1)], [(8, 1)]])
    doc["tree"] = "(tip:10{9})Internal{7};"
    path = tmp_path / "input.jplace.gz"
    with gzip.open(path, "wt") as stream:
        json.dump(doc, stream)
    pre, post = tmp_path / "pre.json", tmp_path / "post.json"
    random_placement_uncertainty("(tip:10.0);", pre, trials=128)
    random_placement_dispersion("(tip:10);", post, trials=128)
    args = dict(method="frechet", trials=128, post_filter=True, return_diagnostics=True,
                edge_error=True, dest_path=str(tmp_path))
    expected = subgenome_consensus(str(path), False, **args)
    actual = subgenome_consensus(str(path), False, random_dist_path=pre, post_null_path=post, **args)
    assert actual == expected
    assert actual["filtering"]["pre_filter"]
    assert actual["diagnostics"][0]["mean_edge_distance"] == pytest.approx(.3)
    for options in [dict(pre_filter=False, random_dist_path=pre), dict(pre_filter=False, pre_alpha=.2),
                    dict(post_filter=False, post_alpha=.2)]:
        with pytest.raises(ValueError):
            subgenome_consensus(str(path), False, **options)


def test_merge_legacy_cutoff_aliases_and_record_order(tmp_path, monkeypatch):
    from JEST.JEST import CTree
    doc = document([[(0, 1)], [(8, 1)]], ["z", "a"])
    path = tmp_path / "legacy.jplace"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(CTree, "get_random_placements_uncertainty", lambda *args: [0, 1])
    monkeypatch.setattr(CTree, "get_uncertainty_pvalue", lambda *args: {"a": .1, "z": .8})
    def grouped(tree, plain, records, *args):
        assert records == doc["placements"][1:]
        return {"jplace": records, "consensus": [["g"], ["tip"]]}
    monkeypatch.setattr(CTree, "subgenome_consensus", grouped)
    monkeypatch.setattr(CTree, "placement_stat_subgenome", lambda *args: {"a": .4})
    run = CliRunner().invoke(app, ["subgenome-consensus", "-i", str(path), "-w", "-o", str(tmp_path),
                                   "--method", "legacy", "--post-filter", "--alpha-pre", ".2", "--alpha-post", ".5"])
    assert run.exit_code == 0, run.exception
    assert json.loads((tmp_path / "legacy_postconsensus_filtered_0.5.jplace").read_text())["placements"] == doc["placements"][1:]


@pytest.mark.parametrize("method", ["frechet", "exponential_mode"])
def test_multicopy_uses_retained_names_and_full_distributions(tmp_path, method):
    names = ["G_A_1", "G_A_2", "G_A_bad", "G_B_1", "H_A_1"]
    doc = document([[(0, 1)], [(8, 1)], [(0, 1), (10, 1)], [(10, 1)], [(0, 1)]], names)
    doc["fields"].append("pendant_length")
    for rec in doc["placements"]:
        for row in rec["p"]:
            row.append(row[2])
    path = tmp_path / "copies.jplace"
    path.write_text(json.dumps(doc))
    table = tmp_path / "mapping.tsv"
    table.write_text("query\tgenome\tmarker\n" + "".join(f"{n}\t{n[0]}\t{n[2]}\n" for n in names))
    args = dict(method=method, multi_copy=True, return_diagnostics=True, trials=128,
                post_filter=True, edge_error=True, dest_path=str(tmp_path))
    result = subgenome_consensus(str(path), True, genome_map=str(table), **args)
    assert result == subgenome_consensus(str(path), False, genome_map=r"(.)_(.)_.*", **args)
    assert result["filtering"]["pre_filtered_queries"] == ["G_A_bad"]
    g,h = result["diagnostics"]
    assert (g["copy_count"],g["marker_count"],h["copy_count"],h["marker_count"]) == (3,2,1,1)
    # G's retained point masses at 0, 8, 10 are 1/4, 1/4, 1/2.
    x = g["distal_length"]
    assert x == pytest.approx(7 if method == "frechet" else 10)
    mean = .25*abs(x) + .25*abs(x-8) + .5*abs(x-10)
    assert g["mean_distance"] == pytest.approx(mean)
    assert g["mean_edge_distance"] == pytest.approx(mean/10)
    assert result["placements"][0]["p"][0][4] == pytest.approx(7)


@pytest.mark.parametrize("method", ["frechet", "exponential_mode"])
def test_restore_only_fully_filtered_genomes(tmp_path, method):
    diffuse = [(0, 1), (10, 1)]
    doc = document([diffuse, diffuse, [(1, 1)], diffuse], ["A_1","A_2","B_1","B_2"])
    path = tmp_path / "sample.jplace"
    path.write_text(json.dumps(doc))
    with pytest.warns(UserWarning, match="for 'A'; using all"):
        result = subgenome_consensus(str(path), True, dest_path=str(tmp_path), method=method,
                                    genome_map=r"(.)_(.)", trials=32, return_diagnostics=True)
    assert [p["n"] for p in result["placements"]] == [["A"], ["B"]]
    assert [d["query_count"] for d in result["diagnostics"]] == [2, 1]
    report = result["filtering"]
    assert report["restored_groups"] == ["A"]
    assert report["pre_filtered_queries"] == ["B_2"]
    assert [s["query"] for s in report["pre_scores"] if s["failed_cutoff"]] == ["A_1","A_2","B_2"]


@pytest.mark.parametrize("trials,expected", [(None, (200, 34)), (77, (77, 77))])
def test_stage_trial_counts(trials, expected):
    report = filtered(document([[(1, 1)]]), pre_filter=True, post_filter=True,
                      pre_alpha=.05, post_alpha=.3, trials=trials)[-1]
    assert tuple(len(report[f"{stage}_null_distribution"]["scores"])
                 for stage in ("pre", "post")) == expected


@pytest.mark.parametrize("method,x", [("frechet", 8), ("exponential_mode", 10)])
def test_contig_length_weights_after_prefilter(tmp_path, method, x):
    doc = document([[(0, 1)], [(10, .5), (10, .5)], [(0, 1), (10, 1)]])
    path = tmp_path / "input.jplace"
    path.write_text(json.dumps(doc))
    mapping = tmp_path / "map.tsv"
    mapping.write_text("q0\tG\t1000\nq1\tG\t4000\nq2\tG\t9000\n")
    result = subgenome_consensus(str(path), False, method=method, genome_map=str(mapping),
                                dest_path=str(tmp_path), edge_error=True, trials=128,
                                return_diagnostics=True)
    assert result["filtering"]["pre_filtered_queries"] == ["q2"]
    d = result["diagnostics"][0]
    assert d["distal_length"] == pytest.approx(x)
    assert d["mean_edge_distance"] == pytest.approx((.2*x+.8*(10-x))/10)


@pytest.mark.parametrize("method", ["exponential_mode", "frechet"])
def test_pre_tsv_distance_includes_excluded_contigs(tmp_path, method):
    diffuse = [(0, .25), (10, .75)]
    path = tmp_path / "sample.jplace"
    path.write_text(json.dumps(document([[(0, 1)], diffuse, diffuse], ["A_good","A_bad","B_bad"])))
    with pytest.warns(UserWarning, match="omitting"):
        subgenome_consensus(str(path), True, dest_path=str(tmp_path), method=method,
                           genome_map=r"(.)_(.*)", post_filter=True, trials=128, keep_all_if_empty=False)
    with (tmp_path / "sample_preconsensus_filter.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [r["filtered"] for r in rows] == ["False", "True", "True"]
    assert [r["mean_distance_to_genome_consensus"] for r in rows] == ["0.0", "7.5", ""]
