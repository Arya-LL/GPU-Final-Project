import pandas as pd
import matplotlib.pyplot as plt


def analyze_cg_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "Lengths", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    # Calculate bandwidth - 68 bytes per point from 17 float transfers
    avg_times["GBps"] = (
        1e-9 * avg_times.Lengths**3 * avg_times.Iters * 68
    ) / avg_times.Time

    print(avg_times)
    print()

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

    print(merged[["Lengths", "Iters", "Speedup"]])

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        plt.figure()
        plt.bar(
            [f"{lengths:,d}" for lengths in subset.Lengths],
            subset.Speedup,
            color="tab:blue",
        )

        plt.xlabel("Grid Length (N)")
        plt.ylabel("Speedup (Single / Multi)")
        plt.title(f"Speedup for {iters} Iterations")
        plt.tight_layout()
        plt.savefig(f"cg_speedup_{iters}_iters.pdf", format="pdf")
        # plt.show()

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        x_labels = [f"{lengths:,d}" for lengths in subset.Lengths]
        x_pos = range(len(x_labels))
        width = 0.35

        plt.figure()
        plt.bar(
            [p - width / 2 for p in x_pos],
            subset.GBps_single,
            width,
            label="Single GPU",
            color="tab:green",
        )
        plt.bar(
            [p + width / 2 for p in x_pos],
            subset.GBps_multi / 2,
            width,
            label="Multi GPU",
            color="tab:orange",
        )

        plt.xlabel("Grid Length (N)")
        plt.ylabel("Bandwidth (GB/s)")
        plt.title(f"Bandwidth Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"cg_bandwidth_comparison_{iters}_iters.pdf", format="pdf")
        # plt.show()


def main():
    print()
    file_path = "results.csv"
    analyze_cg_results(file_path)


if __name__ == "__main__":
    main()
