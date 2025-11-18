import pandas as pd
import matplotlib.pyplot as plt


def analyze_stencil_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "GridSize", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    # Calculate GFLOPS
    # For 2D heat distribution: N^2 cells, each iteration does ~4-5 operations per cell
    # (4 additions + 1 division for averaging neighbors)
    # Using 20 as estimate including memory operations (similar to other benchmarks)
    avg_times["GFLOPS"] = (
        1e-9 * avg_times.GridSize**2 * avg_times.Iters * 20
    ) / avg_times.Time

    print(avg_times)
    print()

    # Calculate speedups
    single_times = avg_times[avg_times.Type == "Single"].sort_values(
        ["Iters", "GridSize"]
    )
    multi_times = avg_times[avg_times.Type == "Multi"].sort_values(["Iters", "GridSize"])

    merged = pd.merge(
        single_times,
        multi_times,
        on=["GridSize", "Iters"],
        suffixes=("_single", "_multi"),
    )
    merged["Speedup"] = merged["Time_single"] / merged["Time_multi"]

    print(merged[["GridSize", "Iters", "Speedup"]])

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        plt.figure()
        plt.bar(
            [f"{grid_size:,d}" for grid_size in subset.GridSize],
            subset.Speedup,
            color="tab:blue",
        )

        plt.xlabel("Grid Size (N×N)")
        plt.ylabel("Speedup (Single / Multi)")
        plt.title(f"Speedup for {iters} Iterations")
        plt.tight_layout()
        plt.savefig(f"stencil_speedup_{iters}_iters.pdf", format="pdf")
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
            label="Single GPU",
            color="tab:green",
        )
        plt.bar(
            [p + width / 2 for p in x_pos],
            subset.GFLOPS_multi,
            width,
            label="Multi GPU",
            color="tab:orange",
        )

        plt.xlabel("Grid Size (N×N)")
        plt.ylabel("GFLOP/s")
        plt.title(f"Performance Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"gflops_comparison_{iters}_iters.pdf", format="pdf")
        plt.show()


def main():
    print()
    file_path = "results.csv"
    analyze_stencil_results(file_path)


if __name__ == "__main__":
    main()

