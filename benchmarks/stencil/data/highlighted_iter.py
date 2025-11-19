import pandas as pd
import matplotlib.pyplot as plt


def get_highlited_speedup(file_path, highlighted_iter):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "GridSize", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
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
    highlighted_iter = 100
    file_path = "results.csv"
    get_highlited_speedup(file_path, highlighted_iter)


if __name__ == "__main__":
    main()
