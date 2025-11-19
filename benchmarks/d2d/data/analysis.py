import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def analyze_d2d_results(file_path):
    # Load the data
    data = pd.read_csv(file_path)

    avg_times = (
        data.groupby(["Type", "Lengths", "Iters"])
        .mean()
        .reset_index()
        .drop(columns=["Run"])
    )

    ### Handling Bandwidth ###

    # The actual *.cu files can accept different numbers of gpus/simulated gpus,
    # but the results.csv we are analyzing here only uses num_gpus = sim_num_gpus = 2
    N_z = 4

    # Calculate bandwidth - 32 bytes per point from 8 float transfers
    avg_times["GBps"] = (
        1e-9 * avg_times.Lengths**2 * N_z * avg_times.Iters * 32
    ) / avg_times.Time
    # Adding D2D bandwidth for multi GPU
    # 4 bytes per float * 2 gpus = 8 floats per N per iteration
    mask_multi = avg_times["Type"] == "Multi"
    avg_times.loc[mask_multi, "GBps"] += (
        avg_times.loc[mask_multi, "Iters"]
        * (avg_times.loc[mask_multi, "Lengths"] ** 2)
        * 8
        * 1e-9
        / avg_times.loc[mask_multi, "Time"]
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

    speed = merged.pivot(
        index="Lengths", columns="Iters", values="Speedup"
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
    plt.xlabel("Grid Length (N)")
    plt.ylabel("Speedup (Single / Multi)")
    plt.title(f"Speedup for {iters} Iterations")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(f"d2d_speedup_{iters}_iters.pdf", format="pdf")
    plt.show()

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

        plt.xlabel("Grid Length (N)")
        plt.ylabel("Bandwidth (GB/s)")
        plt.title(f"Bandwidth Comparison for {iters} Iterations")
        plt.xticks(x_pos, x_labels)
        plt.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(f"d2d_bandwidth_comparison_{iters}_iters.pdf", format="pdf")
        plt.show()


def main():
    print()
    file_path = "results.csv"
    analyze_d2d_results(file_path)


if __name__ == "__main__":
    main()
