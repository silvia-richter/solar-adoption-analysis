import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from matplotlib.colors import LinearSegmentedColormap
from preprocessing import parse_date, POSTCODE_COL, SEIFA_SCORE_COL

# Default plotting constants
DEFAULT_MAX_KW_PER_PERSON = 5
DEFAULT_NUM_BINS = 10
DEFAULT_EXAMPLE_POSTCODES = [4069, 4114]


def plot_adoption_for_select_postcodes(
    data, postcode_col, date_columns_sorted, postcodes_to_plot=DEFAULT_EXAMPLE_POSTCODES
):
    """
    Plot the accumulated solar capacity over time for specified postcodes.

    Parameters:
    data: DataFrame - Accumulated solar capacity data
    postcode_col: str - Name of the postcode column
    date_columns_sorted: list - Sorted list of date column names
    postcodes_to_plot: list - List of postcode integers to plot (default: DEFAULT_EXAMPLE_POSTCODES)
    """
    # Filter data for these postcodes
    plot_data = data[data[postcode_col].isin(postcodes_to_plot)].copy()

    if not plot_data.empty:
        plt.figure(figsize=(14, 8))

        for _, row in plot_data.iterrows():
            postcode = row[postcode_col]
            # Prepare data for plotting
            dates = []
            values = []
            # Add monthly accumulated values
            for date_col in date_columns_sorted:
                date_obj = datetime.strptime(date_col, "%b %Y")
                value = pd.to_numeric(row[date_col], errors="coerce")
                if not pd.isna(value):
                    dates.append(date_obj)
                    values.append(value)

            plt.plot(
                dates,
                values,
                marker="o",
                label=f"Postcode {int(postcode)}",
                linewidth=2,
                markersize=3,
            )

        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Accumulated Solar Capacity (kW) per Person", fontsize=12)
        plt.title(
            "Accumulated Solar Capacity per Person for Select Postcodes",
            fontsize=14,
            fontweight="bold",
        )
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    else:
        print("No data found for the specified postcodes.")


def scatter_plot_seifa_vs_power_per_person(
    data, date_columns_sorted, date_str, seifa_score_col=SEIFA_SCORE_COL, max_kw_per_person=DEFAULT_MAX_KW_PER_PERSON
):
    """
    Plot scatter plot of SEIFA score vs power output per person for a given date.

    Parameters:
    data: DataFrame - Solar power per person data with SEIFA scores
    date_columns_sorted: list - Sorted list of date column names
    date_str: str - Date in format 'Jan 2021' (month abbreviation and year)
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    max_kw_per_person: float - Maximum kW per person to filter outliers (default: 10)
    """
    # Convert date string to column name format (e.g., 'Jan 2021' -> 'Jan 2021')
    date_col = date_str

    # Check if the date column exists in solar_per_person
    if date_col not in data.columns:
        print(f"Error: Date column '{date_col}' not found in solar_per_person dataframe.")
        print(f"Available date columns include: {date_columns_sorted[:5]}... (showing first 5)")
        return

    # Filter outliers for this specific date
    plot_data = data[data[date_col] < max_kw_per_person].copy()

    if plot_data.empty:
        print(f"No data available for date {date_str} after filtering.")
        return

    # Create the scatter plot
    plt.figure(figsize=(12, 8))
    plt.scatter(plot_data[seifa_score_col], plot_data[date_col], alpha=0.6, s=50)
    plt.xlabel("SEIFA Score (Socio-Economic Status)", fontsize=12)
    plt.ylabel("Total Power Output per Person (kW)", fontsize=12)
    plt.title(
        f"Relationship Between SEIFA Score and Solar Power Output per Person\n({date_str})",
        fontsize=14,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_binned_seifa_vs_power_per_person_snapshot(
    data,
    date_str,
    seifa_score_col=SEIFA_SCORE_COL,
    postcode_col=POSTCODE_COL,
    max_kw_per_person=DEFAULT_MAX_KW_PER_PERSON,
    num_bins=DEFAULT_NUM_BINS,
    print_summary=False,
):
    """
    Plot relationship between SEIFA score and power output per person for a given date.
    Uses bins to group SEIFA scores and shows average power output per person for each bin.

    Parameters:
    data: DataFrame - Solar power per person data with SEIFA scores
    date_str: str - Date in format 'Jan 2021' (month abbreviation and year)
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    postcode_col: str - Name of the postcode column (default: 'Postcode')
    max_kw_per_person: float - Maximum kW per person to filter outliers (default: 10)
    num_bins: int - Number of bins to create for SEIFA scores (default: 10)
    """
    # Column names created inside function
    seifa_bin_col = "SEIFA_Bin"
    count_col = "Count"
    power_per_person_col = "Power per Person (kW)"

    # Convert date string to column name format (e.g., 'Jan 2021' -> 'Jan 2021')
    date_col = date_str

    # Assert that all rows have SEIFA scores and the date column exists - we have cleaned the data before
    assert not data[seifa_score_col].isna().any(), "Some rows have missing SEIFA scores"
    assert date_col in data.columns, "Date column not found in solar_per_person dataframe"
    # Filter outliers for this specific date
    plot_data = data[data[date_col] < max_kw_per_person].copy()

    if plot_data.empty:
        print(f"No data available for date {date_str} after filtering.")
        return

    # Create bins for SEIFA scores
    plot_data[seifa_bin_col] = pd.cut(plot_data[seifa_score_col], bins=num_bins, precision=0)

    # Calculate average power output per person and count for each SEIFA score bin
    bin_stats = (
        plot_data.groupby(seifa_bin_col, observed=True)
        .agg(
            {
                date_col: "mean",
                seifa_score_col: "mean",  # Get the mean SEIFA score for each bin for labeling
                postcode_col: "count",  # Count the number of samples in each bin
            }
        )
        .reset_index()
    )
    bin_stats = bin_stats.rename(columns={date_col: power_per_person_col, postcode_col: count_col})

    # Create the bar plot
    plt.figure(figsize=(14, 8))

    # Use bar positions based on bin midpoints
    bin_centers = bin_stats[seifa_score_col].values
    bar_width = (bin_centers.max() - bin_centers.min()) / (num_bins * 1.5)

    bars = plt.bar(
        bin_centers, bin_stats[power_per_person_col], width=bar_width, alpha=0.7, edgecolor="black"
    )

    # Add text labels showing the number of samples in each bin
    for i, (bar, count) in enumerate(zip(bars, bin_stats[count_col])):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"n={int(count)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.xlabel("SEIFA Score (Socio-Economic Status)", fontsize=12)
    plt.ylabel("Average Power Output per Person (kW)", fontsize=12)
    plt.title(
        f"Average Solar Power Output per Person by SEIFA Score Bins\n({date_str})",
        fontsize=14,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()

    if print_summary:
        print(f"\nSummary for {date_str}:")
        print(
            bin_stats[[seifa_bin_col, seifa_score_col, power_per_person_col]].to_string(index=False)
        )


def plot_adoption_by_seifa_bins(
    data,
    date_columns_sorted,
    seifa_score_col=SEIFA_SCORE_COL,
    max_kw_per_person=DEFAULT_MAX_KW_PER_PERSON,
    num_bins=DEFAULT_NUM_BINS,
    date_interval=12,
    print_summary=False,
):
    """
    Plot the growth in power output per person by binned SEIFA score over time.

    Parameters:
    data: DataFrame - Solar power per person data with SEIFA scores
    date_columns_sorted: list - Sorted list of date column names
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    max_kw_per_person: float - Maximum kW per person to filter outliers (default: 10)
    num_bins: int - Number of bins to create for SEIFA scores (default: 10)
    date_interval: int - Plot every Nth date to avoid overcrowding (default: 12, i.e., yearly)
    """
    # Column names created inside function
    seifa_bin_col = "SEIFA_Bin"
    date_col_name = "Date"
    power_per_person_col = "Power per Person (kW)"

    # Filter outliers and remove missing data
    plot_data = data[(data[date_columns_sorted[-1]] < max_kw_per_person)].copy()
    plot_data = plot_data.dropna(subset=[seifa_score_col])

    # Create bins for SEIFA scores (using the full dataset to ensure consistent bins)
    plot_data[seifa_bin_col] = pd.cut(plot_data[seifa_score_col], bins=num_bins, precision=0)

    # Get dates to plot (every date_interval months, plus the first and last)
    dates_to_plot = [date_columns_sorted[0]] + date_columns_sorted[
        date_interval - 1 :: date_interval
    ]
    if date_columns_sorted[-1] not in dates_to_plot:
        dates_to_plot.append(date_columns_sorted[-1])

    # Calculate average power output per person for each bin at each date
    results = []
    for date_col in dates_to_plot:
        # Filter outliers for this specific date
        date_data = plot_data[plot_data[date_col] < max_kw_per_person].copy()
        date_data = date_data.dropna(subset=[date_col])

        # Group by SEIFA bin and calculate mean
        bin_means = (
            date_data.groupby(seifa_bin_col, observed=True)
            .agg({date_col: "mean", seifa_score_col: "mean"})  # Mean SEIFA score for the bin
            .reset_index()
        )
        bin_means[date_col_name] = date_col
        bin_means.rename(columns={date_col: power_per_person_col}, inplace=True)
        results.append(bin_means)

    # Combine all results
    all_results = pd.concat(results, ignore_index=True)

    # Create the plot
    plt.figure(figsize=(16, 8))

    # Get unique bins and their mean SEIFA scores for labeling
    unique_bins = (
        plot_data.groupby(seifa_bin_col, observed=True)[seifa_score_col].mean().sort_values()
    )

    # Create a custom color map from light green to dark green to turquoise to light blue to dark blue
    # Define color stops: light green -> dark green -> turquoise -> light blue -> dark blue
    colors = [
        (0.0, "#90EE90"),  # Light green
        (0.25, "#228B22"),  # Dark green
        (0.5, "#40E0D0"),  # Turquoise
        (0.75, "#87CEEB"),  # Light blue
        (1.0, "#00008B"),  # Dark blue
    ]
    custom_cmap = LinearSegmentedColormap.from_list("green_to_blue", colors, N=len(unique_bins))

    # Get colors for each bin
    bin_colors = [custom_cmap(i / (len(unique_bins) - 1)) for i in range(len(unique_bins))]

    # Plot a line for each bin
    for idx, bin_label in enumerate(unique_bins.index):
        bin_data = all_results[all_results[seifa_bin_col] == bin_label].copy()
        if not bin_data.empty:
            # Sort by date
            bin_data = bin_data.sort_values(date_col_name, key=lambda x: [parse_date(d) for d in x])

            # Convert dates to datetime for plotting
            dates = [datetime.strptime(d, "%b %Y") for d in bin_data[date_col_name]]

            # Get mean SEIFA score for this bin for the label
            mean_score = bin_data[seifa_score_col].iloc[0]

            plt.plot(
                dates,
                bin_data[power_per_person_col],
                marker="o",
                label=f"SEIFA ~{mean_score:.0f}",
                linewidth=2,
                markersize=4,
                color=bin_colors[idx],
            )

    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Average Power Output per Person (kW)", fontsize=12)
    plt.title(
        "Growth in Solar Power Output per Person by SEIFA Score Bins Over Time",
        fontsize=14,
        fontweight="bold",
    )
    plt.legend(title="SEIFA Score Bin", fontsize=9, title_fontsize=10, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    if print_summary:
        print(f"\nGrowth summary by SEIFA bins:")
        print(f"Number of bins: {num_bins}")
        print(f"Dates analyzed: {len(dates_to_plot)}")
        print(f"Date range: {dates_to_plot[0]} to {dates_to_plot[-1]}")
