import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def analyze_nbody_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "Bodies", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    ### Handling Bandwidth ###

    # The actual *.cu files can accept different numbers of gpus/simulated gpus,
    # but the results.csv we are analyzing here only uses num_gpus = 2

    # Calculate Bandwidth
    # - Tiled loading so avg N/16 transfers per N
    # - 80 transfers per update per body
    # - 32 transfers for stores in force calc per N
    avg_times["GBps"] = (
        1e-9 * avg_times.Iters * (avg_times.Bodies**2 / 16 + avg_times.Bodies * 112)
    ) / avg_times.Time
    # Adding d2d bandwidth for multi GPU
    # 16 bytes per float4 per iteration
    mask_multi = avg_times["Type"] == "Multi"
    avg_times.loc[mask_multi, "GBps"] += (
        avg_times.loc[mask_multi, "Iters"]
        * avg_times.loc[mask_multi, "Bodies"]
        * 16
        * 1e-9
        / avg_times.loc[mask_multi, "Time"]
    )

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

    speed = merged.pivot(index="Bodies", columns="Iters", values="Speedup").sort_index()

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
    plt.xlabel("Number of Bodies")
    plt.ylabel("Speedup (Single / Multi)")
    plt.title("Speedup vs Problem Size and Iterations")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig("nbody_speedup.png", dpi=300)
    plt.show()

    for iters in merged.Iters.unique():
        subset = merged[merged.Iters == iters]

        x_labels = [f"{bodies:,d}" for bodies in subset.Bodies]
        x_pos = range(len(x_labels))
        width = 0.35

        plt.figure()
        plt.bar(
            [p - width / 2 for p in x_pos],
            subset.GBps_single,
            width,
            label="Single GPU - Global",
            color="tab:green",
        )
        plt.bar(
            [p + width / 2 for p in x_pos],
            subset.GBps_multi,
            width,
            label="Multi GPU - Global + D2D",
            color="tab:orange",
        )

        plt.xlabel("Number of Bodies")
        plt.ylabel("Bandwidth (GB/s)")
        plt.title(f"Bandwidth Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(f"nbody_bandwidth_comparison_{iters}_iters.pdf", format="pdf")
        plt.show()


def main():
    print()
    file_path = "results.csv"
    analyze_nbody_results(file_path)


if __name__ == "__main__":
    main()
