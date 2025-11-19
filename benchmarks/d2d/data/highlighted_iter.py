import pandas as pd
import matplotlib.pyplot as plt


def get_highlited_speedup(file_path, highlighted_iter):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "Lengths", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    # Calculate speedups
    single_times = avg_times[avg_times.Type == "Single"].sort_values(
        ["Iters", "Lengths"]
    )
    multi_times = avg_times[avg_times.Type == "Multi"].sort_values(["Iters", "Lengths"])

    merged = pd.merge(
        single_times,
        multi_times,
        on=["Lengths", "Iters"],
        suffixes=("_single", "_multi"),
    )
    merged["Speedup"] = merged["Time_single"] / merged["Time_multi"]

    subset = merged[merged.Iters == highlighted_iter]

    plt.figure()
    plt.bar(
        [f"{bodies:,d}" for bodies in subset.Lengths],
        subset.Speedup,
        color="tab:blue",
    )

    plt.xlabel("Grid Length (N)")
    plt.ylabel("Speedup (Single / Multi)")
    plt.title(f"Speedup for {highlighted_iter} Iterations")
    plt.tight_layout()
    plt.savefig(f"d2d_speedup_{highlighted_iter}_iters.png", dpi=300)
    plt.show()


def main():
    print()
    highlighted_iter = 50
    file_path = "results.csv"
    get_highlited_speedup(file_path, highlighted_iter)


if __name__ == "__main__":
    main()
