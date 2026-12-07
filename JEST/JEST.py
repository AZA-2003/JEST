'''
JEST.py wraps around the Cpp-binded functions
in Python for better usability while maintaining performance.
'''

from . import __version__, _CTree as CTree
from .utils import label_internal_nodes,read_jplace, ERROR_FILTER, ERROR_RANDOM, ERROR_MAPPER, ERROR_ALPHA_RANDOM_MISMATCH
from functools import wraps
from inspect import signature
import json
import re
import os
import typer
from typing import Annotated
import math
from pathlib import Path 
import typer

app = typer.Typer(help="JEST library commands",no_args_is_help=True)


def _show_version(value: bool):
    if value:
        typer.echo(f"JEST {__version__}")
        raise typer.Exit()


@app.callback()
def cli(version: Annotated[bool, typer.Option("--version", callback=_show_version,
                                              is_eager=True, help="Show the JEST version and exit.")] = False):
    # Keep command output on stdout usable in pipelines.
    typer.echo(f"JEST {__version__}", err=True)


'''
Calculates uncertainty scores for a given jplace file while also providing filtering capabilities based on a hyperparameter.
Returns a modified jplace file with uncertain queries filtered out, a text file of the uncertainty scores of the queries and 
a list of queary names that were filtered out (if any).

Arguments:
    - jplace_path (Required): path to input jplace file.
    - write_file (Required): whether or not an output jplace file should be written.
    - dest_path (Optional, current path by default): directory path  where results are output (scores, 
                            filtered queries and modified jplace files).
    - filter_queries (Optional, False by default): whether to filter queries of high uncertainty.
    - alpha (Optional, 0.05 by default): uncertainty-value cutoff.
    - random_placements (Optional, 10 by default): number of placements per trial when calculating 
                                                  the uncertainty scores due to random placements.
    - trials (Optional, 10000 by default): number of random placements trials.
    - num_threads (Optional, 32  by default): number of parallel threads (for performance purposes)
    - random_path (Optional): unless a path to a null distribution is passed, the function will generate a null 
                            distribution for uncertainty scoring; to produce a file consisting of a null distribution 
                            based on a tree, refer to `random_placement_uncertainty`
Returns the uncertainty scores for each query as well as the remaining queries if filtering was done.
'''
@app.command()
def uncertainty_score(jplace_path: Annotated[str, typer.Option("-i","--in",help = "path to input jplace file.", show_default=False)],
                      write_file:  Annotated[bool, typer.Option("-w","--write-to-file", help = "whether or not an output jplace file should be written.", show_default = False)],
                      dest_path:  Annotated[str, typer.Option("-o","--out", help = "directory path  where results are output.", show_default = True)] = ".",
                      filter_queries: Annotated[bool, typer.Option("-f","--filter", rich_help_panel="Filtering", help = "whether to filter queries past an uncertainty threshold.", show_default = True)] = False,
                      alpha: Annotated[float, typer.Option("-a","--alpha", rich_help_panel="Filtering", help = "filter-value cutoff percentage.", show_default = True)] = 0.05,
                      random_placements: Annotated[int, typer.Option("-rp","--random-placements", rich_help_panel="Filtering", help = "number of placements per one trial of random placement.", show_default = True)] = 10,
                      trials:  Annotated[int, typer.Option("-t","--trials", rich_help_panel="Filtering", help = "number of random placements trials.", show_default = True)] = 10000,
                      num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes)", show_default = True)] = 1,
                      random_dist_path: Annotated[str, typer.Option("--pre-null-path", "--random-dist-path", "-r", rich_help_panel="Filtering", help = "Indexed pre-filter null JSON, or legacy text scores with --method legacy.", show_default = False)] = "",
                      method: Annotated[str, typer.Option("--method", help="Uncertainty method: frechet or legacy.")] = "frechet",
                      random_seed: Annotated[int, typer.Option("--random-seed", rich_help_panel="Filtering")] = 48):
    """Score each query by dispersion about its own Fréchet consensus."""
    if method == "frechet":
        from .frechet_filtering import standalone_uncertainty, _select_records
        document = read_jplace(str(jplace_path))
        if not document["placements"]:
            return {}
        scores, null = standalone_uncertainty(document, alpha, trials, random_placements,
                                              random_seed, num_threads, random_dist_path)
        mean = math.fsum(null) / len(null)
        scale = math.sqrt(math.fsum((v - mean)**2 for v in null) / len(null)) + 1e-8
        prefix = Path(jplace_path).name.split(".")[0]
        dest = Path(dest_path)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / f"{prefix}_uncertainty.txt").open("w") as stream:
            stream.write("name\tuncertainty raw score\tuncertainty normalized\tuncertainty p-value\n")
            for row in scores:
                raw = row["mean_distance"]
                stream.write(f"{row['query']}\t{raw}\t{(raw-mean)/scale}\t{row['null_percentile']}\n")
        results = {row["query"]: row["null_percentile"] for row in scores}
        if not filter_queries:
            return results
        kept = {row["query"] for row in scores if not row["filtered"]}
        remaining = _select_records(document["placements"], kept)
        if write_file:
            with (dest / f"{prefix}_filtered_{alpha}.jplace").open("w") as stream:
                json.dump({**document, "placements": remaining}, stream, indent=4)
            removed = [name for name in results if name not in kept]
            if removed:
                (dest / f"{prefix}_filtered_queries_{alpha}.txt").write_text("\n".join(removed))
        return results, remaining
    if method == "legacy" and random_seed != 48:
        raise ValueError("Legacy sampling does not support --random-seed")
    if method != "legacy":
        raise ValueError("uncertainty method must be frechet or legacy")
    if os.path.getsize(jplace_path) == 0:
        print(f"{jplace_path} appears to be empty, exiting now.")
    try:
        if (filter_queries == True) and ((alpha < 0.0) or (alpha > 1.0)):
            raise ValueError(ERROR_FILTER)
        if trials <= 0 or random_placements <= 0:
            raise ValueError(ERROR_RANDOM)
    except ValueError as E:
        print(f"Error with Argument Values: {E}.")
        raise

    #if filter_queries:
    #    trials = max(trials, int(10/alpha))
    try:
        jplace_file = read_jplace(jplace_path)
    except Exception as E:
        raise

    if len(jplace_file["placements"]) == 0:
        print(f"{jplace_path} appears to have no placements, exiting now.")
        return {}

    jplace_tree = jplace_file["tree"]
    jplace_tree = label_internal_nodes(jplace_tree)
    tree = re.sub(r"{[0-9]+}","",jplace_tree)
    is_tree_path = False
    
    # process the mean and std using python instead of numpy to avoid package bloat
    if os.path.isfile(random_dist_path) == False:
        print(f"No random distribution path found! Generating {trials} number of trials for Null distribution.")
        random_placements = list(CTree.get_random_placements_uncertainty(tree,trials,random_placements,num_threads,is_tree_path))
    else:
        print(f"Reading the null distribution from {random_dist_path}.")
        with open(random_dist_path, "r") as f:
            random_placements = [float(line.strip()) for line in f]
        if len(random_placements) * alpha < 1:
            raise ValueError(ERROR_ALPHA_RANDOM_MISMATCH)

    mean = sum(random_placements)/len(random_placements)
    std = math.sqrt(sum([(r-mean)*(r-mean) for r in random_placements])/len(random_placements) + 1e-8)
    print(f"Null Distribution generated with mean {mean} and standard deviation {std}") 
    #dest_file = dest_path +"/"+ jplace_path.split("/")[-1].split(".")[0] + "_uncertainty.txt"
    fields = jplace_file["fields"]
    lwr_idx = fields.index("like_weight_ratio")
    edge_num_idx = fields.index("edge_num")
    dest_file = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_uncertainty.txt"))
    print(f"Generating uncertainty scores and writing to {dest_file}.")
    results = CTree.get_uncertainty_pvalue(jplace_tree, tree, 
            jplace_file["placements"], random_placements, 
            num_threads, dest_file,
            fields, False)
    print("Done generating uncertainty scores!")
    ## in-place filtration
    if filter_queries == True:
        print(f"Filtering queries...")
        remaining_placements = []
        filtered_queries = []
        for idx,(name,score) in enumerate(results.items()):
            if score > alpha:
                filtered_queries.append(name)
            else:
                remaining_placements.append(next((p for p in jplace_file["placements"] if (lambda x:x["n"][0] == name )(p)), None))
        jplace_file["placements"] = remaining_placements
        if write_file:
            print("Writing to file...")
            new_jplace_path = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_filtered_{alpha}.jplace"))
            with open(new_jplace_path, "w") as f:
                json.dump(jplace_file, f, indent=4)
            if len(filtered_queries) > 0:
                filtered_queries_path = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_filtered_queries_{alpha}.txt"))
                with open(filtered_queries_path, "w") as f:
                    f.write('\n'.join(filtered_queries))

        return results, remaining_placements
    return results

'''
Summarizes multiple placements for a given query to a single placement on the tree.
Returns a modified jplace of the consensus placements as well as a text file with the weighted sum of distances 
between the consensus and the query's placements.

Arguments:
    - jplace_path (Required): path to input jplace file.
    - write_file (Required): whether or not an output jplace file should be written.
    - dest_path (Optional, current path by default): directory path  where results are output (errors, modified jplace files).
    - num_threads (Optional, 32 by default): number of parallel threads (for performance purposes).
    - get_error (Optional, False by default): whether to measure weighted distance of consensus placement to its constituents.
                                       will use the jplace tree if node is provided.
    - edge_error (Optional, False by default): whether to measure error in terms of number of edges or branch length;
                                            setting it to False means it will use branch length.
Returns he consensus results as a dictionary
'''
@app.command()
def placement_consensus(jplace_path: Annotated[str, typer.Option("-i", "--in",help = "path to input jplace file.", show_default = False)],
                        write_file: Annotated[bool, typer.Option("-w", "--write-to-file", help = "whether or not an output jplace file should be written.", show_default = False)],
                        dest_path:  Annotated[str, typer.Option("-o","--out", help = "directory path  where results are output.", show_default = True)] = ".",
                        num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes).", show_default = True)] = 1,
                        get_error: Annotated[bool, typer.Option("-e","--get-error", help = "whether to measure weighted distance of consensus to its constituents.", show_default = True)] = False,
                        edge_error: Annotated[bool, typer.Option("-ed", "--edge-error", help = "whether to measure error in terms of number of edges or branch lengths.", show_default = True)] = False,
                        method: Annotated[str, typer.Option("--method", help="Consensus method: exponential_mode (kernel-alpha defaults to 1), frechet, or legacy.")] = "exponential_mode",
                        return_diagnostics: Annotated[bool, typer.Option("--return-diagnostics", help="Return consensus diagnostics alongside placements (Python API).")] = False,
                        kernel_alpha: Annotated[float | None, typer.Option("--kernel-alpha", help="Positive decay rate for exponential_mode; defaults to 1 (inverse branch-length units).", show_default=False)] = None):

    """
    Summarizes multiple placements for a given query to a single placement on the tree.
    """
    if method not in ("legacy", "frechet", "exponential_mode"):
        raise ValueError("method must be 'legacy', 'frechet', or 'exponential_mode'")
    if method != "exponential_mode" and kernel_alpha is not None:
        raise ValueError("kernel_alpha is only supported with method='exponential_mode'")
    if method in ("frechet", "exponential_mode"):
        from .tree_consensus import run
        return run(jplace_path, grouped=False, write_file=write_file,
                   dest_path=dest_path, num_threads=num_threads, get_error=get_error,
                   edge_error=edge_error, return_diagnostics=return_diagnostics,
                   method=method, kernel_alpha=kernel_alpha)
    if return_diagnostics:
        raise ValueError("return_diagnostics requires an indexed consensus method")

    jplace_file = read_jplace(jplace_path)
    jplace_tree = jplace_file["tree"]
    jplace_tree = label_internal_nodes(jplace_tree)
    tree = re.sub(r"{[0-9]+}","",jplace_tree)
    fields = jplace_file["fields"]
    placements = jplace_file["placements"]
    dest_file = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_placement_error.txt"))
    results =  CTree.placement_consensus(jplace_tree, tree, placements, num_threads,dest_file, get_error, edge_error, fields)
    jplace_file["placements"] = results 
    if write_file:
        print("Writing to file...")
        new_jplace_path = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_placement_consensus.jplace"))
        with open(new_jplace_path, "w") as f:
            json.dump(jplace_file, f, indent=4)
    return results

'''
Summarizes multiple subgenome placements to a single placement on the tree. Multiple genomes with their own subgenomes can 
exist in the file provided a text file mapping the subgenomes to their belonging genomes or a regex pattern. Returns a modified 
jplace of the consensus placements as well as a text file with the weighted sum of distances between the consensus and the 
subgenomes.

Arguments:
    - jplace_path (Required): path to input jplace file.
    - write_file (Required): whether or not an output jplace file should be written.
    - dest_path (Optional, current path by default): directory path  where results are output (errors, modified jplace files).
    - filter_queries (Optional, False by default): whether to filter queries of high uncertainty.
    - num_threads (Optional, 32 by default): number of parallel threads (for performance purposes).
    - get_error (Optional, False by default): whether to measure distance of consensus placement to each of its constituents.
    - edge_error (Optional, False by default): whether to measure error in terms of number of edges or branch length;
                                            setting it to False means it will use branch length.
    - genome_map (Optional): a regex pattern or file that maps subgenomes to a genome. 
                            This is useful if there are many different genomes represented by the sub-genomes in the file. 
                            Passing nothing assumes that all the subgenomes belong to the same genome. Note that the regex
                            pattern should capture both subgenome and genome groups.
    - multi_copy (Optional, False by default): whether the subgenomes have copies or not; this affects consensus 
                                            calculations as the their contributions are equally split amongst each other.
Returns the consensus results as a dictionary and a list of remaining subgenomes
'''

def subgenome_consensus(jplace_path: Annotated[str, typer.Option("-i", "--in",help = "path to input jplace file.", show_default = False)],
                        write_file: Annotated[bool, typer.Option("-w", "--write-to-file", help = "whether or not an output jplace file should be written.", show_default = False)],
                        dest_path:  Annotated[str, typer.Option("-o","--out", help = "directory path  where results are output.", show_default = True)] = ".",
                      filter_queries: bool = False,
                        alpha: float = 0.001,
                        random_placements: Annotated[int, typer.Option("-rp","--random-placements", rich_help_panel="Filtering", help = "number of placements per one trial of random placement.", show_default = True)] = 10,
                        trials:  Annotated[int | None, typer.Option("-t","--trials", rich_help_panel="Filtering", help="Trials per stage (default: 10 / its alpha, rounded up).", show_default=False)] = None,
                        num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes)", show_default = True)] = 1,
                        random_dist_path: Annotated[str, typer.Option("--pre-null-path", "--random-dist-path", "-r", rich_help_panel="Filtering", help = "Saved pre-filter null JSON for indexed methods (requires --pre-filter); legacy uses a text score file.", show_default = False)] = "",
                        get_error: Annotated[bool, typer.Option("-e","--get-error", help = "whether to measure weighted distance of consensus to its constituents.", show_default = True)] = False,
                        edge_error: Annotated[bool, typer.Option("-ed", "--edge-error", help = "whether to measure error in terms of number of edges or branch lengths.", show_default = True)] = False,
                        genome_map: Annotated[str, typer.Option("-g", "--genome-map", help = "regex pattern or file that maps subgenomes to genomes.\n Passing nothing assumes that all subgenomes belong to the same genome.", show_default = True)]= "",
                        multi_copy: Annotated[bool, typer.Option("-m", "--multi-copy", "--multi", help = "Split each marker’s genome vote equally among its retained copies. Indexed methods require a query/genome/marker TSV or two-capture regex.")] = False,
                        method: Annotated[str, typer.Option("--method", help="Consensus method: exponential_mode (kernel-alpha defaults to 1), frechet, or legacy.")] = "exponential_mode",
                        return_diagnostics: Annotated[bool, typer.Option("--return-diagnostics", help="Return consensus diagnostics alongside placements (Python API).")] = False,
                        pre_filter: Annotated[bool, typer.Option("--pre-filter/--no-pre-filter", rich_help_panel="Filtering", help="Indexed methods: filter dispersion around each query's own Frechet consensus.")] = True,
                        post_filter: Annotated[bool, typer.Option("--post-filter/--no-post-filter", rich_help_panel="Filtering", help="Indexed methods: mark queries distant from group consensus, without refitting.")] = False,
                        pre_alpha: Annotated[float | None, typer.Option("--pre-alpha", "--alpha-pre", rich_help_panel="Filtering", help="Pre-filter null percentile cutoff (default 0.001).")] = None,
                        post_alpha: Annotated[float | None, typer.Option("--post-alpha", "--alpha-post", "-ap", rich_help_panel="Filtering", help="Post-filter null percentile cutoff (default 0.001).")] = None,
                        random_seed: Annotated[int, typer.Option("--random-seed", rich_help_panel="Filtering", help="Frechet filtering null-sampling seed.")] = 48,
                        kernel_alpha: Annotated[float | None, typer.Option("--kernel-alpha", help="Positive decay rate for exponential_mode; defaults to 1 (inverse branch-length units).", show_default=False)] = None,
                        post_null_path: Annotated[str, typer.Option("--post-null-path", rich_help_panel="Filtering", help="Saved centered post-filter null JSON.")] = "",
                        keep_all_if_empty: Annotated[bool, typer.Option("--keep-all-if-empty/--no-keep-all-if-empty", rich_help_panel="Filtering", help="Restore a genome’s subgenomes if all fail the pre-filter.")] = True):

    """
    Summarizes multiple subgenome (contigs, genes, etc..) placements to a single placement on the tree. 
    """
    if method not in ("legacy", "frechet", "exponential_mode"):
        raise ValueError("method must be 'legacy', 'frechet', or 'exponential_mode'")
    if method != "exponential_mode" and kernel_alpha is not None:
        raise ValueError("kernel_alpha is only supported with method='exponential_mode'")
    if method in ("frechet", "exponential_mode"):
        from .tree_consensus import run
        return run(jplace_path, grouped=True, write_file=write_file,
                   dest_path=dest_path, num_threads=num_threads, get_error=get_error,
                   edge_error=edge_error, return_diagnostics=return_diagnostics,
                   genome_map=genome_map, multi_copy=multi_copy, filter_queries=filter_queries,
                   pre_filter=pre_filter, post_filter=post_filter, pre_alpha=pre_alpha,
                   post_alpha=post_alpha, alpha=alpha, trials=trials,
                   random_placements=random_placements, random_seed=random_seed,
                   random_dist_path=random_dist_path, post_null_path=post_null_path, keep_all_if_empty=keep_all_if_empty, method=method, kernel_alpha=kernel_alpha)
    filter_queries = filter_queries or post_filter
    if post_null_path or not pre_filter or random_seed != 48:
        raise ValueError("Legacy consensus always pre-filters. Stage-specific controls require frechet or exponential_mode.")
    if return_diagnostics:
        raise ValueError("return_diagnostics requires an indexed consensus method")

    alpha_pre = alpha if pre_alpha is None else pre_alpha
    alpha_post = alpha if post_alpha is None else post_alpha
    if post_alpha is not None and not filter_queries:
        raise ValueError("Legacy post_alpha requires --post-filter")
    from .frechet_filtering import _trial_count
    # Legacy uses one null for both stages, sized for the stricter cutoff.
    trials = _trial_count(trials, min(alpha_pre, alpha_post) if filter_queries else alpha_pre)
    try:
        if genome_map != "":
            re.compile(genome_map)
    except re.error:
        if os.path.isfile(genome_map) == False:
            print(ERROR_MAPPER)
            exit()
   
    ## TODO add a section to perform random placements to save and reuse that random distribution for later
    jplace_file = read_jplace(jplace_path)
    jplace_tree = jplace_file["tree"]
    jplace_tree = label_internal_nodes(jplace_tree)
    tree = re.sub(r"{[0-9]+}","",jplace_tree)
    
    if os.path.isfile(random_dist_path) == False:
        print(f"No random distribution path found! Generating {trials} number of trials for Null distribution.")
        random_placements = list(CTree.get_random_placements_uncertainty(tree,trials,random_placements,num_threads,False))
    else:
        print(f"Reading the null distribution from {random_dist_path}.")
        with open(random_dist_path, "r") as f:
            random_placements = [float(line.strip()) for line in f]
        if (len(random_placements) * alpha_pre < 1) and (len(random_placements) * alpha_post < 1):
            raise ValueError(ERROR_ALPHA_RANDOM_MISMATCH)

    mean = sum(random_placements)/len(random_placements)
    std = math.sqrt(sum([(r-mean)*(r-mean) for r in random_placements])/len(random_placements) + 1e-8)
    print(f"Null Distribution generated with mean {mean} and standard deviation {std}") 
    fields = jplace_file["fields"]
    dest_file = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_preconsensus_uncertainty.txt"))
    print(f"Generating uncertainty scores and writing to {dest_file}.")
    results = CTree.get_uncertainty_pvalue(jplace_tree, tree, 
            jplace_file["placements"], random_placements, 
            num_threads, dest_file,
            fields, True)
    print("Done generating uncertainty scores!")
    ## in-place filtration
    print(f"Filtering subgenomes...")
    from .frechet_filtering import _handle_empty_groups
    names = [p["n"][0] for p in jplace_file["placements"]]
    if genome_map and os.path.isfile(genome_map):
        with open(genome_map) as stream:
            lookup = dict(line.rstrip("\n").split("\t")[:2] for line in stream)
        mapping = {name: lookup[name] for name in names}
    else:
        pattern = re.compile(genome_map or ".+")
        mapping = {}
        for name in names:
            match = pattern.fullmatch(name)
            mapping[name] = match[1] if match and pattern.groups else ""
    retained = {name for name, score in results.items() if score <= alpha_pre}
    _handle_empty_groups(mapping, retained, keep_all_if_empty)
    remaining_placements = [p for p in jplace_file["placements"] if p["n"][0] in retained]

    print(f"Filtered {len(jplace_file['placements']) - len(remaining_placements)} subgenomes out of {len(jplace_file['placements'])}!") 
    dest_file = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_subgenome_error.txt"))
    results = CTree.subgenome_consensus(jplace_tree, tree, remaining_placements,num_threads,dest_file, get_error, edge_error, fields, genome_map, multi_copy) if remaining_placements else {"jplace": [], "consensus": [[], []]}
     
    jplace_file["placements"] = results["jplace"]
    if write_file:
        print("Writing to file...")
        new_jplace_path = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_subgenome_consensus.jplace"))
        with open(new_jplace_path, "w") as f:
            json.dump(jplace_file, f, indent=4)
    
    if filter_queries: 
        print("Obtaining consensus statistics..")
        dest_file = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_subgenome_stats.txt"))
        subgenome_pvals = CTree.placement_stat_subgenome(jplace_tree, tree, remaining_placements, 
            dict(zip(results["consensus"][0], results["consensus"][1])), 
            num_threads, dest_file, fields, genome_map, 
            random_placements) if remaining_placements else {}
        #print(subgenome_pvals)
        print("Filtering subgenomes based on consensus statistics..")
        remaining_placements_post = []
        filtered_queries = []
        for idx,(name,score) in enumerate(subgenome_pvals.items()):
            if score > alpha_post:
                filtered_queries.append(name)
            else:
                remaining_placements_post.append(next((p for p in remaining_placements if (lambda x:x["n"][0] == name )(p)), None))
        print(f"Filtered {len(remaining_placements) - len(remaining_placements_post)} subgenomes out of {len(remaining_placements)}!") 
    
        jplace_file["placements"] = remaining_placements_post
        if write_file:
            print("Writing to file...")
            new_jplace_path = str(Path(dest_path).joinpath(f"{jplace_path.split('/')[-1].split('.')[0]}_postconsensus_filtered_{alpha_post}.jplace"))
            with open(new_jplace_path, "w") as f:
                json.dump(jplace_file, f, indent=4)
     
        return results["jplace"], remaining_placements_post
    return results["jplace"], remaining_placements

'''
Calculates placement error for queries in a given jplace file given a single or list of reference placement. 
Placement error consists of a weighted sum of distances between the reference placement and the query's placements.

Arguments:
    - jplace_path (Required): path to input jplace file.
    - dest_file (Required): file pathwhere results are placement errors are output.
    - placement_label (Required) placement label. Can be a single single placement or a file path for multiple placements.
    - tree_path (Optional): unless a path to newick tree is passed, the function uses the tree found in the jplace file.
                           This is useful when the ground truth is not part of the tree used in placement.
    - num_threads (Optional, 1  by default): number of parallel threads (for performance purposes)
'''
# Keep the historical Python parameters and positional order while exposing
# only the two stage-specific switches to Typer.
@wraps(subgenome_consensus)
def _subgenome_cli(**kwargs):
    return subgenome_consensus(**kwargs)


_api_signature = signature(subgenome_consensus)
_filter_help_order = (
    "pre_filter", "pre_alpha", "random_dist_path", "keep_all_if_empty",
    "post_filter", "post_alpha", "post_null_path",
    "trials", "random_placements", "random_seed",
)
_cli_parameters = dict(_api_signature.parameters)
for _name in ("filter_queries", "alpha"):
    del _cli_parameters[_name]
for _name in _filter_help_order:
    _cli_parameters[_name] = _cli_parameters.pop(_name)
_subgenome_cli.__signature__ = _api_signature.replace(parameters=_cli_parameters.values())
app.command("subgenome-consensus")(_subgenome_cli)


@app.command()
def placement_error(jplace_path: Annotated[str, typer.Option("-i", "--in",help = "path to input jplace file.", show_default = False)],
                    dest_file: Annotated[str, typer.Option("-o", "--out",help = "output file path", show_default = False)],
                    placement_label: Annotated[str, typer.Option("-p", "--placement-label", help = "placement label(s); can be a string or a file path")],
                    tree_path: Annotated[str, typer.Option("-t", "--tree-path", help = "path to newick tree. \n Passing nothing means that the function will use the tree in the jplace.",show_default = False)]= "",
                    edge_error: Annotated[bool, typer.Option("-ed", "--edge-error", help = "whether to measure error in terms of number of edges or branch lengths.", show_default = True)]= False,
                   num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes)", show_default = True)] = 1):

    """
    Calculates placement error for queries in a given jplace file given a reference placement. 
    """
    jplace_file = read_jplace(jplace_path)

    jplace_tree = jplace_file["tree"]
    if tree_path == "":
        jplace_tree = label_internal_nodes(jplace_tree)
        tree = re.sub(r"{[0-9]+}","",jplace_tree)
        is_tree_path = False
    else:
        is_tree_path = True
        tree = tree_path

    return CTree.placement_error(jplace_tree, tree, jplace_file["placements"], placement_label, num_threads, edge_error,  dest_path, is_tree_path)

@app.command()
def random_placement_dispersion(tree_path: Annotated[str, typer.Option("-t", "--tree-path", help = "Placement jplace file or Newick tree (file or string).", show_default = False)],
                    dest_file: Annotated[str, typer.Option("-o", "--out",help = "output file path", show_default = False)],
                    random_placements: Annotated[int, typer.Option("-rp","--random-placements", help = "number of placements per one trial of random placement.", show_default = True)] = 10,
                    trials:  Annotated[int, typer.Option("--trials", help = "number of random placements trials.", show_default = True)] = 10000,
                    num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes)", show_default = True)] = 1,
                    random_seed: Annotated[int, typer.Option("--random-seed")] = 48):
    """Write the centered post-consensus null for --post-null-path."""
    from .frechet_filtering import write_random_null
    return write_random_null(tree_path, dest_file, "post", trials, random_placements, random_seed, num_threads)


@app.command()
def random_placement_uncertainty(tree_path: Annotated[str, typer.Option("-t", "--tree-path", help = "Placement jplace file or Newick tree (file or string).", show_default = False)],
                    dest_file: Annotated[str, typer.Option("-o", "--out",help = "output file path", show_default = False)],
                    random_placements: Annotated[int, typer.Option("-rp","--random-placements", help = "number of placements per one trial of random placement.", show_default = True)] = 10,
                    trials:  Annotated[int, typer.Option("--trials", help = "number of random placements trials.", show_default = True)] = 10000,
                    num_threads:  Annotated[int, typer.Option("-n","--num-threads", help = "number of parallel threads (for performance purposes)", show_default = True)] = 1,
                    random_seed: Annotated[int, typer.Option("--random-seed")] = 48,
                    method: Annotated[str, typer.Option("--method", help="frechet (indexed cache) or legacy (text scores).")] = "frechet"):
    """Write the pre-consensus null for uncertainty-score and subgenome-consensus (-r)."""
    if method == "frechet":
        from .frechet_filtering import write_random_null
        return write_random_null(tree_path, dest_file, "pre", trials, random_placements, random_seed, num_threads)
    if method == "legacy" and random_seed != 48:
        raise ValueError("Legacy sampling does not support --random-seed")
    if method != "legacy":
        raise ValueError("method must be frechet or legacy")
    if os.path.isfile(tree_path) == True:
        is_tree_path = True
    else:
        is_tree_path = False
    
    # process the mean and std using numpy instead of numpy to avoid package bloat
    random_placements = list(CTree.get_random_placements_uncertainty(tree_path,trials,random_placements,num_threads,is_tree_path))
    mean = sum(random_placements)/len(random_placements)
    std = math.sqrt(sum([(r-mean)*(r-mean) for r in random_placements])/len(random_placements) + 1e-8)
    print(f"Random Placement Distribution generated with mean {mean} and standard deviation {std}") 
    with open(f"{dest_file}","w") as f:
        for rp in sorted(random_placements):
            f.write(f"{rp}\n")
    return random_placements 

'''
def multi_copy_consensus(jplace_path: str,
                         write_file: bool,
                         dest_path: str= ".",
                         alpha: float = 0.05,
                         random_placements: int = 100,
                         trials: int = 10000,
                         num_threads: int = 32, 
                         genome_mapper: str = ""):
    
    jplace_file = read_jplace(jplace_path)
    jplace_tree = jplace_file["tree"]
    fields = jplace_file["fields"]
    jplace_tree = label_internal_nodes(jplace_tree)
    tree = re.sub(r"{[0-9]+}","",jplace_tree)
    
    try:
        if ((alpha < 0.0) or (alpha > 1.0)):
            raise ValueError(ERROR_FILTER)
        if trials <= 0 or random_placements <= 0:
            raise ValueError(ERROR_RANDOM)
    except ValueError as E:
        print(f"Error with Argument Values: {E}")
        exit()
    consensus = list(CTree.get_subgenome_consensus(##TODO))    

    ## remove copies far away from consensus
    copy_consensus =  list(CTree.placement_consensus(jplace_tree, tree, placements, num_threads,dest_file, False, False, fields))


placements = uncertainty_score(jplace_path, 
                                write_file = True,
                                filter_queries = True,
                                alpha = alpha,
                                num_threads = num_threads,
                                random_placements = random_placements,
                                trials = trials)[1]
    
    fields = jplace_file["fields"]

'''
if __name__ == "__main__":
        app()
