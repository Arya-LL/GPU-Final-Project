import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def analyze_stencil_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "GridSize", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    ### Handling Bandwidth ###

    # The actual *.cu files can accept different numbers of gpus/simulated gpus,
    # but the results.csv we are analyzing here only uses num_gpus = sim_num_gpus = 2

    # Calculate bandwidth
    # For 2D heat distribution: N^2 cells, each iteration has shared tiling and 1 store per point -> 145/16 bytes * N per N
    # Using 20 as estimate including memory operations (similar to other benchmarks)
    avg_times["GBps"] = (
        1e-9 * avg_times.GridSize**2 * avg_times.Iters * (145 / 16)
    ) / avg_times.Time
    # Multi-gpu version does not use tiling, so have global transfers of 20 * N bytes per N
    # Adding d2d bandwidth for multi GPU
    # 4 bytes per float * 2 gpus = 8 floats per N per iteration device to device from halo exchange
    mask_multi = avg_times["Type"] == "Multi"
    avg_times.loc[mask_multi, "GBps"] = (
        avg_times.loc[mask_multi, "Iters"]
        * (
            (20 * avg_times.loc[mask_multi, "GridSize"] ** 2)
            + 8 * avg_times.loc[mask_multi, "GridSize"]
        )
        * 1e-9
        / avg_times.loc[mask_multi, "Time"]
    )

    # Calculate speedups
    single_times = avg_times[avg_times.Type == "Single"].sort_values(
        ["Iters", "GridSize"]
    )
    multi_times = avg_times[avg_times.Type == "Multi"].sort_values(
        ["Iters", "GridSize"]
    )

    merged = pd.merge(
        single_times,
        multi_times,
        on=["GridSize", "Iters"],
        suffixes=("_single", "_multi"),
    )
    merged["Speedup"] = merged["Time_single"] / merged["Time_multi"]

    speed = merged.pivot(
        index="GridSize", columns="Iters", values="Speedup"
    ).sort_index()

    N_vals = speed.index.values
    x = np.arange(len(N_vals), dtype=float)
    iters_list = speed.columns.values
    width = 0.8 / len(iters_list)

    plt.figure()
    for i, iters in enumerate(iters_list):
        subset = merged[merged.Iters == iters]

        offsets = (i - (len(iters_list) - 1) / 2.0) * width
        plt.bar(
            x + offsets,
            speed[iters].values,
            width,
            label=f"{iters} iters",
        )

    plt.xticks(x, [f"{int(n):,d}" for n in N_vals])
    plt.xlabel("Grid Size (N×N)")
    plt.ylabel("Speedup (Single / Multi)")
    plt.title("Speedup vs Problem Size and Iterations")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("stencil_speedup.png", dpi=300)
    plt.show()

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        x_labels = [f"{grid_size:,d}" for grid_size in subset.GridSize]
        x_pos = range(len(x_labels))
        width = 0.35

        plt.figure()
        plt.bar(
            [p - width / 2 for p in x_pos],
            subset.GFLOPS_single,
            width,
            label="Single GPU - Global",
            color="tab:green",
        )
        plt.bar(
            [p + width / 2 for p in x_pos],
            subset.GFLOPS_multi,
            width,
            label="Multi GPU - Global + D2D",
            color="tab:orange",
        )

        plt.xlabel("Grid Size (N×N)")
        plt.ylabel("Bandwidth (GB/s)")
        plt.title(f"Performance Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(f"stencil_bandwidth_comparison_{iters}_iters.pdf", format="pdf")
        plt.show()

    # Best iteration plot
    subset = merged[merged.Iters == highlighted_iter]

    plt.figure()
    plt.bar(
        [f"{bodies:,d}" for bodies in subset.GridSize],
        subset.Speedup,
        color="tab:blue",
    )

    plt.xlabel("Grid Size (N×N)")
    plt.ylabel("Speedup (Single / Multi)")
    plt.title(f"Speedup for {highlighted_iter} Iterations")
    plt.tight_layout()
    plt.savefig(f"stencil_speedup_{highlighted_iter}_iters.png", dpi=300)
    plt.show()


def main():
    print()
    file_path = "results.csv"
    analyze_stencil_results(file_path)


if __name__ == "__main__":
    main()
