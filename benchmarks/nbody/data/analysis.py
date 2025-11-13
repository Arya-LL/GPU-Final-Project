import pandas as pd
import matplotlib.pyplot as plt


def analyze_nbody_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "Bodies", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    # Calculate GFLOPS
    avg_times["GFLOPS"] = (1e-9 * avg_times.Bodies**2 * avg_times.Iters * 20) / avg_times.Time

    print(avg_times)
    print()

    # Calculate speedups
    single_times = avg_times[avg_times.Type == "Single"].sort_values(
        ["Iters", "Bodies"]
    )
    multi_times = avg_times[avg_times.Type == "Multi"].sort_values(["Iters", "Bodies"])

    merged = pd.merge(
        single_times,
        multi_times,
        on=["Bodies", "Iters"],
        suffixes=("_single", "_multi"),
    )
    merged["Speedup"] = merged["Time_single"] / merged["Time_multi"]

    print(merged[["Bodies", "Iters", "Speedup"]])

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        plt.figure()
        plt.bar(
            [f"{bodies:,d}" for bodies in subset.Bodies],
            subset.Speedup,
            color="tab:blue",
        )

        plt.xlabel("Number of Bodies")
        plt.ylabel("Speedup (Single / Multi)")
        plt.title(f"Speedup for {iters} Iterations")
        plt.tight_layout()
        plt.savefig(f"nbody_speedup_{iters}_iters.pdf", format='pdf')
        plt.show()

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        x_labels = [f"{bodies:,d}" for bodies in subset.Bodies]
        x_pos = range(len(x_labels))
        width = 0.35

        plt.figure()
        plt.bar(
            [p - width/2 for p in x_pos],
            subset.GFLOPS_single,
            width,
            label="Single GPU",
            color="tab:green",
        )
        plt.bar(
            [p + width/2 for p in x_pos],
            subset.GFLOPS_multi,
            width,
            label="Multi GPU",
            color="tab:orange",
        )

        plt.xlabel("Number of Bodies")
        plt.ylabel("GFLOP/s")
        plt.title(f"Performance Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"gflops_comparison_{iters}_iters.pdf", format='pdf')
        plt.show()



def main():
    print()
    file_path = "results.csv"
    analyze_nbody_results(file_path)

if __name__ == '__main__':
    main()