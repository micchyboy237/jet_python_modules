# jet/adapters/turftopic/examples/advanced/missav/run_all_examples.py
import argparse

from jet.adapters.turftopic.examples.advanced.missav.clustering_recluster_example import (
    main as clustering_main,
)
from jet.adapters.turftopic.examples.advanced.missav.gmm_example import main as gmm_main
from jet.adapters.turftopic.examples.advanced.missav.hierarchy_example import (
    main as hierarchy_main,
)
from jet.adapters.turftopic.examples.advanced.missav.keynmf_example import (
    main as keynmf_main,
)
from jet.adapters.turftopic.examples.advanced.missav.s3_example import main as s3_main
from jet.adapters.turftopic.examples.advanced.missav.senstopic_example import (
    main as senstopic_main,
)
from jet.adapters.turftopic.examples.advanced.missav.shared_resources import (
    SharedResources,
)
from jet.adapters.turftopic.examples.advanced.missav.topeax_example import (
    main as topeax_main,
)


def parse_common_args():
    parser = argparse.ArgumentParser(
        description="Run all Turftopic Missav examples with shared resources"
    )
    parser.add_argument("code", type=str, help="Code for fetching corpus data")
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--n-reduce-to", type=int, default=5)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--n-subtopics", type=int, default=3)
    parser.add_argument("--sparsity", type=float, default=1.0)
    parser.add_argument("--perplexity", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_common_args()

    # Initialize shared resources
    shared_res = SharedResources(code=args.code)

    # Create a namespace object to pass specific args to each main function
    # We'll create a simple namespace for each call with the relevant args

    # 1. KeyNMF
    print("\n=== Running KeyNMF ===")
    keynmf_args = argparse.Namespace(
        code=args.code,
        n_components=args.n_components,
        top_n=args.top_n,
        random_state=args.random_state,
    )
    keynmf_main(shared_res, keynmf_args)

    # 2. Clustering
    print("\n=== Running Clustering ===")
    clustering_args = argparse.Namespace(
        code=args.code,
        n_reduce_to=args.n_reduce_to,
        min_cluster_size=args.min_cluster_size,
        random_state=args.random_state,
    )
    clustering_main(shared_res, clustering_args)

    # 3. GMM
    print("\n=== Running GMM ===")
    gmm_args = argparse.Namespace(
        code=args.code, n_components=args.n_components, random_state=args.random_state
    )
    gmm_main(shared_res, gmm_args)

    # 4. S3
    print("\n=== Running S3 ===")
    s3_args = argparse.Namespace(
        code=args.code, n_components=args.n_components, random_state=args.random_state
    )
    s3_main(shared_res, s3_args)

    # 5. SensTopic
    print("\n=== Running SensTopic ===")
    senstopic_args = argparse.Namespace(
        code=args.code, sparsity=args.sparsity, random_state=args.random_state
    )
    senstopic_main(shared_res, senstopic_args)

    # 6. Topeax
    print("\n=== Running Topeax ===")
    topeax_args = argparse.Namespace(
        code=args.code, perplexity=args.perplexity, random_state=args.random_state
    )
    topeax_main(shared_res, topeax_args)

    # 7. Hierarchy
    print("\n=== Running Hierarchy ===")
    hierarchy_args = argparse.Namespace(
        code=args.code,
        n_components=args.n_components,
        n_subtopics=args.n_subtopics,
        n_reduce_to=args.n_reduce_to,
        min_cluster_size=args.min_cluster_size,
        random_state=args.random_state,
    )
    hierarchy_main(shared_res, hierarchy_args)

    print("\nAll examples completed using shared embeddings!")


if __name__ == "__main__":
    main()
