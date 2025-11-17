import pandas as pd
from pathlib import Path

# Column name constants
POSTCODE_COL = "Postcode"
HISTORIC_COL = "Historic"
SEIFA_SCORE_COL = "Score"
POPULATION_COL = "Population"
DECILE_COL = "Decile"

# Original column names from raw data files
HISTORIC_TOTAL_COL_ORIGINAL = "Historic Total Rated Power Output In kW (2001 - 2010)"
SMALL_UNIT_POSTCODE_COL = "Small Unit Postcode"
TOTAL_RATED_POWER_COL = "Total Rated Power Output In kW"

# Default threshold constants
DEFAULT_POPULATION_THRESHOLD = 200
DEFAULT_KW_PER_PERSON_THRESHOLD = 5


def parse_date(col):
    """Parse date string like 'Jan 2011' to datetime for sorting"""
    from datetime import datetime
    try:
        return datetime.strptime(col, "%b %Y")
    except:
        return datetime.min


def load_seifa_data(filepath=None, seifa_score_col=SEIFA_SCORE_COL):
    """
    Load SEIFA data from CSV file and convert SEIFA score to numeric.

    Parameters:
    filepath: str or Path - Path to the SEIFA CSV file (default: '../data/seifa_by_postcode.csv')
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')

    Returns:
    pd.DataFrame - SEIFA data with postcode, score, and population information
    """
    if filepath is None:
        filepath = Path(__file__).parent.parent / "data" / "seifa_by_postcode.csv"
    else:
        filepath = Path(filepath)
    
    seifa = pd.read_csv(str(filepath))

    # Convert SEIFA score to numeric
    seifa[seifa_score_col] = pd.to_numeric(seifa[seifa_score_col], errors="coerce")

    return seifa


def load_and_prepare_solar_data(filepath=None):
    """
    Load and prepare solar data with proper column renaming and numeric conversion.

    Parameters:
    filepath: str or Path - Path to the solar capacity CSV file (default: '../data/sgu-solar-capacity-2011-to-present-and-totals.csv')

    Returns:
    pd.DataFrame - Prepared solar data with renamed columns and numeric values
    """
    if filepath is None:
        filepath = Path(__file__).parent.parent / "data" / "sgu-solar-capacity-2011-to-present-and-totals.csv"
    else:
        filepath = Path(filepath)
    
    # Read the CSV file
    solar = pd.read_csv(str(filepath))

    # Rename historic column
    solar = solar.rename(
        columns={
            HISTORIC_TOTAL_COL_ORIGINAL: HISTORIC_COL,
            SMALL_UNIT_POSTCODE_COL: POSTCODE_COL,
        }
    )

    # Strip the hyphen and everything after it for columns that contain dates
    new_columns = {}
    for col in solar.columns:
        if " - " in col and TOTAL_RATED_POWER_COL not in col:
            # Extract just the date part (everything before the hyphen)
            date_part = col.split(" - ")[0]
            new_columns[col] = date_part
        else:
            new_columns[col] = col

    solar = solar.rename(columns=new_columns)

    # Convert all columns to numeric (handle comma-separated numbers, e.g. in the historic column for postcode 4069)
    for col in solar.columns:
        solar[col] = solar[col].astype(str).str.replace(",", "")
        solar[col] = pd.to_numeric(solar[col], errors="coerce").fillna(0)

    return solar


def calculate_accumulated_capacity(solar, historic_col=HISTORIC_COL, postcode_col=POSTCODE_COL):
    """
    Calculate accumulated solar capacity over time by postcode.

    Parameters:
    solar: pd.DataFrame - Solar data with monthly capacity additions
    historic_col: str - Name of the historic total column (default: 'Historic')
    postcode_col: str - Name of the postcode column (default: 'Postcode')

    Returns:
    tuple: (pd.DataFrame, list) - Accumulated capacity dataframe and sorted date column names
    """
    # Create a copy to avoid modifying the original
    solar_acc = solar.copy()

    # Remove the final totals column if it exists
    if TOTAL_RATED_POWER_COL in solar_acc.columns:
        solar_acc = solar_acc.drop(columns=[TOTAL_RATED_POWER_COL])

    # Validate historic column exists
    assert (
        historic_col in solar_acc.columns
    ), f"Historic total column '{historic_col}' not found in solar dataframe"

    # Get all date columns (all columns except Postcode and historic total)
    date_columns = [col for col in solar_acc.columns if col not in [postcode_col, historic_col]]

    # Sort date columns chronologically
    date_columns_sorted = sorted(date_columns, key=parse_date)

    # Create accumulated values using vectorized operations
    # Select only the date columns in chronological order
    date_data = solar_acc[date_columns_sorted]

    # Calculate cumulative sum along columns (axis=1) for each row
    # This gives us the cumulative additions for each month
    cumulative_additions = date_data.cumsum(axis=1)

    # Add the historic total to each column to get the accumulated total
    # We need to add historic_col as a Series that broadcasts to all columns
    solar_acc[date_columns_sorted] = cumulative_additions.add(solar_acc[historic_col], axis=0)

    return solar_acc, date_columns_sorted


def calculate_per_person_metrics(
    solar_acc,
    seifa,
    historic_col=HISTORIC_COL,
    postcode_col=POSTCODE_COL,
    population_col=POPULATION_COL,
    seifa_score_col=SEIFA_SCORE_COL,
    date_columns_sorted=None,
):
    """
    Calculate power output per person by merging with SEIFA population data.

    Parameters:
    solar_acc: pd.DataFrame - Accumulated solar capacity data
    seifa: pd.DataFrame - SEIFA data with population and score information
    historic_col: str - Name of the historic total column (default: 'Historic')
    postcode_col: str - Name of the postcode column (default: 'Postcode')
    population_col: str - Name of the population column (default: 'Population')
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    date_columns_sorted: list - Sorted list of date column names (if None, will be inferred)

    Returns:
    pd.DataFrame - Solar capacity per person data with SEIFA scores
    """
    # Create solar_per_person dataframe by copying solar_acc
    solar_per_person = solar_acc.copy()

    # If date_columns_sorted not provided, infer it
    if date_columns_sorted is None:
        date_columns_sorted = [
            col for col in solar_acc.columns if col not in [postcode_col, historic_col]
        ]
        date_columns_sorted = sorted(date_columns_sorted, key=parse_date)

    # Merge in population and SEIFA score from seifa dataframe
    seifa_subset = seifa[[postcode_col, population_col, seifa_score_col]].copy()
    solar_per_person = solar_per_person.merge(seifa_subset, on=postcode_col, how="inner")

    # Divide each date column and historic column by Population using vectorized operations
    power_columns = [historic_col] + date_columns_sorted
    population_values = solar_per_person[population_col].values.reshape(-1, 1)
    solar_per_person[power_columns] = (
        solar_per_person[power_columns].div(population_values, axis=0).fillna(0)
    )

    return solar_per_person


def clean_data(
    solar_per_person,
    date_columns_sorted,
    kw_per_person_threshold=DEFAULT_KW_PER_PERSON_THRESHOLD,
    population_threshold=DEFAULT_POPULATION_THRESHOLD,
    postcode_col=POSTCODE_COL,
    population_col=POPULATION_COL,
    seifa_score_col=SEIFA_SCORE_COL,
):
    """
    Clean solar per person data by removing missing values, outliers, and low population postcodes.

    Cleaning steps:
    1. Remove rows with missing values in critical columns
    2. Remove postcodes with population below the threshold
    3. Remove postcodes with power per person above the threshold

    Parameters:
    solar_per_person: pd.DataFrame - Solar capacity per person data
    date_columns_sorted: list - Sorted list of date column names
    outlier_threshold: float - Maximum kW per person to filter outliers (default: 100)
    population_threshold: int - Minimum population to keep postcode (default: 100)
    postcode_col: str - Name of the postcode column (default: 'Postcode')
    population_col: str - Name of the population column (default: 'Population')
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')

    Returns:
    pd.DataFrame - Cleaned data
    """
    initial_count = len(solar_per_person)
    last_date_col = date_columns_sorted[-1]

    # Step 1: Remove rows with missing values in critical columns
    critical_columns = [postcode_col, population_col, seifa_score_col, last_date_col]
    missing_mask = solar_per_person[critical_columns].isna().any(axis=1)
    missing_rows = solar_per_person[missing_mask].copy()
    data_after_missing = solar_per_person[~missing_mask].copy()
    removed_by_missing = initial_count - len(data_after_missing)

    # Print information about missing value removal
    print(f"\nMissing value removal summary:")
    print(f"  Initial number of postcodes: {initial_count}")
    print(
        f"  Postcodes removed: {removed_by_missing} ({removed_by_missing/initial_count*100:.1f}%)"
    )
    print(f"  Remaining postcodes: {len(data_after_missing)}")
    print(f"  Critical columns checked: {', '.join(critical_columns)}")

    if removed_by_missing > 0:
        print(f"\n  Removed postcodes with missing values (showing first 10):")
        for _, row in missing_rows.head(10).iterrows():
            postcode = row[postcode_col]
            missing_cols = [col for col in critical_columns if pd.isna(row[col])]
            print(f"    Postcode {postcode}: missing in {', '.join(missing_cols)}")
        if len(missing_rows) > 10:
            print(f"    ... and {len(missing_rows) - 10} more postcodes")

    # Step 2: Remove postcodes with population < threshold
    low_pop_mask = data_after_missing[population_col] < population_threshold
    low_pop_outliers = data_after_missing[low_pop_mask].copy()
    data_after_pop_filter = data_after_missing[~low_pop_mask].copy()
    removed_by_pop = len(data_after_missing) - len(data_after_pop_filter)

    # Print information about population-based removal
    print(f"\nPopulation-based filtering summary:")
    print(f"  Postcodes before population filtering: {len(data_after_missing)}")
    print(
        f"  Postcodes removed: {removed_by_pop} ({removed_by_pop/len(data_after_missing)*100:.1f}%)"
    )
    print(f"  Remaining postcodes: {len(data_after_pop_filter)}")
    print(f"  Threshold used: population >= {population_threshold}")

    if removed_by_pop > 0:
        # Sort by population (smallest first) and get top 10
        low_pop_sorted = low_pop_outliers.sort_values(by=population_col, ascending=True)
        top_low_pop = low_pop_sorted.head(10)

        print(f"\n  Removed postcodes (top 10 by lowest population):")
        for _, row in top_low_pop.iterrows():
            postcode = row[postcode_col]
            population = row[population_col]
            power_per_person = row[last_date_col]
            print(
                f"    Postcode {postcode}: population {int(population)} (power per person: {power_per_person:.2f} kW)"
            )
        if len(low_pop_outliers) > 10:
            print(f"    ... and {len(low_pop_outliers) - 10} more postcodes")

    # Step 3: Remove outliers based on power per person threshold
    outlier_mask = data_after_pop_filter[last_date_col] >= kw_per_person_threshold
    outliers = data_after_pop_filter[outlier_mask].copy()
    cleaned_data = data_after_pop_filter[~outlier_mask].copy()
    removed_by_power = len(data_after_pop_filter) - len(cleaned_data)
    total_removed = initial_count - len(cleaned_data)

    # Print information about power-based removal
    print(f"\nPower per person outlier removal summary:")
    print(f"  Postcodes before power filtering: {len(data_after_pop_filter)}")
    print(
        f"  Postcodes removed: {removed_by_power} ({removed_by_power/len(data_after_pop_filter)*100:.1f}%)"
    )
    print(f"  Remaining postcodes: {len(cleaned_data)}")
    print(f"  Threshold used: {kw_per_person_threshold} kW per person (based on {last_date_col})")

    if removed_by_power > 0:
        # Sort outliers by power per person (largest first) and get top 10
        outliers_sorted = outliers.sort_values(by=last_date_col, ascending=False)
        top_outliers = outliers_sorted.head(10)

        print(f"\n  Removed postcodes (top 10 by power per person):")
        for _, row in top_outliers.iterrows():
            postcode = row[postcode_col]
            power_per_person = row[last_date_col]
            population = row[population_col]
            print(
                f"    Postcode {postcode}: {power_per_person:.2f} kW per person (population: {int(population)})"
            )
        if len(outliers) > 10:
            print(f"    ... and {len(outliers) - 10} more postcodes")

    # Print overall summary
    total_removed = initial_count - len(cleaned_data)
    print(f"\nOverall cleaning summary:")
    print(f"  Initial postcodes: {initial_count}")
    print(f"  Removed due to missing values: {removed_by_missing}")
    print(f"  Removed due to low population: {removed_by_pop}")
    print(f"  Removed due to high power per person: {removed_by_power}")
    print(f"  Total removed: {total_removed} ({total_removed/initial_count*100:.1f}%)")
    print(f"  Final postcodes: {len(cleaned_data)}")

    return cleaned_data


def analyze_raw_data(
    seifa=None,
    solar=None,
    date_columns_sorted=None,
    postcode_col=POSTCODE_COL,
    population_col=POPULATION_COL,
    seifa_score_col=SEIFA_SCORE_COL,
    historic_col=HISTORIC_COL,
    verbose=True,
):
    """
    Perform exploratory data analysis on raw data (SEIFA and raw solar data).

    This function provides:
    - Dataset overview (shape, columns, data types)
    - Missing values analysis
    - Summary statistics
    - Data quality insights

    Parameters:
    seifa: pd.DataFrame - SEIFA data (optional)
    solar: pd.DataFrame - Raw solar data (optional)
    date_columns_sorted: list - Sorted list of date column names (optional)
    postcode_col: str - Name of the postcode column (default: 'Postcode')
    population_col: str - Name of the population column (default: 'Population')
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    historic_col: str - Name of the historic total column (default: 'Historic')
    verbose: bool - Whether to print detailed output (default: True)

    Returns:
    dict - Dictionary containing EDA results and statistics
    """
    results = {}

    # ============================================================================
    # 1. SEIFA DATA ANALYSIS
    # ============================================================================
    if seifa is not None:
        if verbose:
            print("\n" + "=" * 80)
            print("1. SEIFA DATA OVERVIEW")
            print("=" * 80)
            print(f"Shape: {seifa.shape[0]} rows × {seifa.shape[1]} columns")
            print(f"\nColumns: {list(seifa.columns)}")
            print(f"\nData Types:\n{seifa.dtypes}")
            print(f"\nFirst few rows:")
            print(seifa.head(3))

        # Missing values
        missing_seifa = seifa.isnull().sum()
        if verbose:
            print(f"\nMissing Values:")
            if missing_seifa.sum() > 0:
                print(missing_seifa[missing_seifa > 0])
            else:
                print("  No missing values found")

        # Summary statistics
        if seifa_score_col in seifa.columns and population_col in seifa.columns:
            if verbose:
                print(f"\nSummary Statistics:")
                print(f"\nSEIFA Score ({seifa_score_col}):")
                print(f"  Mean: {seifa[seifa_score_col].mean():.2f}")
                print(f"  Median: {seifa[seifa_score_col].median():.2f}")
                print(f"  Std Dev: {seifa[seifa_score_col].std():.2f}")
                print(f"  Min: {seifa[seifa_score_col].min():.2f}")
                print(f"  Max: {seifa[seifa_score_col].max():.2f}")
                print(f"  25th percentile: {seifa[seifa_score_col].quantile(0.25):.2f}")
                print(f"  75th percentile: {seifa[seifa_score_col].quantile(0.75):.2f}")

                print(f"\nPopulation ({population_col}):")
                print(f"  Mean: {seifa[population_col].mean():.0f}")
                print(f"  Median: {seifa[population_col].median():.0f}")
                print(f"  Std Dev: {seifa[population_col].std():.0f}")
                print(f"  Min: {seifa[population_col].min():.0f}")
                print(f"  Max: {seifa[population_col].max():.0f}")
                print(f"  Total population: {seifa[population_col].sum():,.0f}")

            results["seifa"] = {
                "shape": seifa.shape,
                "missing_values": missing_seifa.to_dict(),
                "seifa_score_stats": {
                    "mean": seifa[seifa_score_col].mean(),
                    "median": seifa[seifa_score_col].median(),
                    "std": seifa[seifa_score_col].std(),
                    "min": seifa[seifa_score_col].min(),
                    "max": seifa[seifa_score_col].max(),
                },
                "population_stats": {
                    "mean": seifa[population_col].mean(),
                    "median": seifa[population_col].median(),
                    "std": seifa[population_col].std(),
                    "min": seifa[population_col].min(),
                    "max": seifa[population_col].max(),
                    "total": seifa[population_col].sum(),
                },
            }

    # ============================================================================
    # 2. SOLAR DATA ANALYSIS
    # ============================================================================
    if solar is not None:
        if verbose:
            print("\n" + "=" * 80)
            print("2. RAW SOLAR DATA OVERVIEW")
            print("=" * 80)
            print(f"Shape: {solar.shape[0]} rows × {solar.shape[1]} columns")
            print(f"\nColumns: {list(solar.columns)}")

        # Identify the final total column
        final_total_col = "Total Rated Power Output In kW"
        has_final_total = final_total_col in solar.columns

        # Identify date columns (exclude postcode, historic, and final total)
        exclude_cols = [postcode_col, historic_col]
        if has_final_total:
            exclude_cols.append(final_total_col)

        if date_columns_sorted is None:
            date_cols = [col for col in solar.columns if col not in exclude_cols]
        else:
            date_cols = date_columns_sorted

        if verbose:
            print(f"\nDate columns identified: {len(date_cols)}")
            if len(date_cols) > 0:
                print(f"  First date: {date_cols[0]}")
                print(f"  Last date: {date_cols[-1]}")

        # Historic column analysis
        if historic_col in solar.columns:
            historic_stats = solar[historic_col].describe()
            if verbose:
                print(f"\nHistoric Total ({historic_col}):")
                print(f"  Mean: {historic_stats['mean']:.2f} kW")
                print(f"  Median: {historic_stats['50%']:.2f} kW")
                print(f"  Std Dev: {historic_stats['std']:.2f} kW")
                print(f"  Min: {historic_stats['min']:.2f} kW")
                print(f"  Max: {historic_stats['max']:.2f} kW")
                print(f"  Total: {solar[historic_col].sum():,.2f} kW")
                print(f"  Postcodes with historic data: {(solar[historic_col] > 0).sum()}")
                print(f"  Postcodes with zero historic: {(solar[historic_col] == 0).sum()}")

        # Final total column analysis
        if has_final_total:
            final_total_stats = solar[final_total_col].describe()
            if verbose:
                print(f"\nFinal Total ({final_total_col}):")
                print(f"  Mean: {final_total_stats['mean']:.2f} kW")
                print(f"  Median: {final_total_stats['50%']:.2f} kW")
                print(f"  Std Dev: {final_total_stats['std']:.2f} kW")
                print(f"  Min: {final_total_stats['min']:.2f} kW")
                print(f"  Max: {final_total_stats['max']:.2f} kW")
                print(f"  Total: {solar[final_total_col].sum():,.2f} kW")
                print(f"  Postcodes with final total data: {(solar[final_total_col] > 0).sum()}")
                print(f"  Postcodes with zero final total: {(solar[final_total_col] == 0).sum()}")

        # Monthly additions analysis - treat all individual values as independent
        if len(date_cols) > 0:
            # Get all individual addition values across all postcodes and all months
            all_additions = solar[date_cols].values.flatten()
            # Remove any NaN or zero values if needed (or keep them for completeness)
            all_additions = all_additions[~pd.isna(all_additions)]

            if verbose:
                print(f"\nMonthly Solar Capacity Additions (all individual values):")
                print(f"  Mean addition per postcode-month: {all_additions.mean():.2f} kW")
                print(
                    f"  Median addition per postcode-month: {pd.Series(all_additions).median():.2f} kW"
                )
                print(f"  Std Dev: {all_additions.std():.2f} kW")
                print(f"  Min: {all_additions.min():.2f} kW")
                print(f"  Max: {all_additions.max():.2f} kW")
                print(f"  25th percentile: {pd.Series(all_additions).quantile(0.25):.2f} kW")
                print(f"  75th percentile: {pd.Series(all_additions).quantile(0.75):.2f} kW")
                print(f"  95th percentile: {pd.Series(all_additions).quantile(0.95):.2f} kW")

        results["solar"] = {
            "shape": solar.shape,
            "num_date_columns": len(date_cols),
            "date_range": {
                "first": date_cols[0] if date_cols else None,
                "last": date_cols[-1] if date_cols else None,
            },
            "has_final_total": has_final_total,
        }

    # ============================================================================
    # 3. DATA QUALITY SUMMARY
    # ============================================================================
    if verbose:
        print("\n" + "=" * 80)
        print("3. DATA QUALITY SUMMARY")
        print("=" * 80)

        quality_issues = []

        if seifa is not None:
            if seifa.isnull().sum().sum() > 0:
                quality_issues.append("SEIFA data contains missing values")
            if seifa_score_col in seifa.columns and seifa[seifa_score_col].isnull().sum() > 0:
                quality_issues.append(
                    f"SEIFA scores missing for {seifa[seifa_score_col].isnull().sum()} postcodes"
                )

        if solar is not None:
            if solar.isnull().sum().sum() > 0:
                quality_issues.append("Solar data contains missing values")

        if quality_issues:
            print("Potential Data Quality Issues:")
            for issue in quality_issues:
                print(f"  ⚠ {issue}")
        else:
            print("✓ No major data quality issues detected")

    if verbose:
        print("\n" + "=" * 80)
        print("RAW DATA EDA COMPLETE")
        print("=" * 80 + "\n")

    return results


def analyze_power_per_person_data(
    solar_per_person,
    date_columns_sorted=None,
    postcode_col=POSTCODE_COL,
    population_col=POPULATION_COL,
    seifa_score_col=SEIFA_SCORE_COL,
    historic_col=HISTORIC_COL,
    verbose=True,
):
    """
    Perform exploratory data analysis on power per person data.

    This function provides:
    - Dataset overview (shape, columns, data types)
    - Summary statistics for power per person
    - Outlier detection
    - Correlation analysis
    - Data quality insights

    Parameters:
    solar_per_person: pd.DataFrame - Solar per person data
    date_columns_sorted: list - Sorted list of date column names (optional)
    postcode_col: str - Name of the postcode column (default: 'Postcode')
    population_col: str - Name of the population column (default: 'Population')
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    historic_col: str - Name of the historic total column (default: 'Historic')
    verbose: bool - Whether to print detailed output (default: True)

    Returns:
    dict - Dictionary containing EDA results and statistics
    """
    results = {}

    if verbose:
        print("=" * 80)
        print("EXPLORATORY DATA ANALYSIS - Power per Person Data")
        print("=" * 80)

    if solar_per_person is None:
        if verbose:
            print("No power per person data provided.")
        return results

    if verbose:
        print(f"\nShape: {solar_per_person.shape[0]} rows × {solar_per_person.shape[1]} columns")

    if date_columns_sorted is None:
        date_cols = [
            col
            for col in solar_per_person.columns
            if col not in [postcode_col, historic_col, population_col, seifa_score_col]
        ]
        date_cols = sorted(date_cols, key=parse_date)
    else:
        date_cols = date_columns_sorted

    if len(date_cols) > 0:
        last_date_col = date_cols[-1]

        if last_date_col in solar_per_person.columns:
            current_power = solar_per_person[last_date_col]
            if verbose:
                print(f"\nCurrent Solar Power per Person ({last_date_col}):")
                print(f"  Mean: {current_power.mean():.4f} kW/person")
                print(f"  Median: {current_power.median():.4f} kW/person")
                print(f"  Std Dev: {current_power.std():.4f} kW/person")
                print(f"  Min: {current_power.min():.4f} kW/person")
                print(f"  Max: {current_power.max():.4f} kW/person")
                print(f"  25th percentile: {current_power.quantile(0.25):.4f} kW/person")
                print(f"  75th percentile: {current_power.quantile(0.75):.4f} kW/person")
                print(f"  95th percentile: {current_power.quantile(0.95):.4f} kW/person")

            # Outlier detection
            q1 = current_power.quantile(0.25)
            q3 = current_power.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = current_power[(current_power < lower_bound) | (current_power > upper_bound)]

            if verbose:
                print(f"\nOutlier Detection (IQR method):")
                print(f"  Lower bound: {lower_bound:.4f} kW/person")
                print(f"  Upper bound: {upper_bound:.4f} kW/person")
                print(
                    f"  Number of outliers: {len(outliers)} ({len(outliers)/len(current_power)*100:.1f}%)"
                )

    # Correlation analysis
    if seifa_score_col in solar_per_person.columns and len(date_cols) > 0:
        last_date_col = date_cols[-1]
        if last_date_col in solar_per_person.columns:
            correlation = solar_per_person[seifa_score_col].corr(solar_per_person[last_date_col])
            if verbose:
                print(f"\nCorrelation Analysis:")
                print(
                    f"  SEIFA Score vs Solar Power per Person ({last_date_col}): {correlation:.4f}"
                )

            results["correlation"] = {"seifa_vs_power_per_person": correlation}

    # Data quality summary
    if verbose:
        print("\n" + "=" * 80)
        print("DATA QUALITY SUMMARY")
        print("=" * 80)

        quality_issues = []

        if len(date_cols) > 0:
            last_date_col = date_cols[-1]
            if last_date_col in solar_per_person.columns:
                if solar_per_person[last_date_col].isnull().sum() > 0:
                    quality_issues.append(
                        f"Power per person missing for {solar_per_person[last_date_col].isnull().sum()} postcodes"
                    )

        if seifa_score_col in solar_per_person.columns:
            if solar_per_person[seifa_score_col].isnull().sum() > 0:
                quality_issues.append(
                    f"SEIFA scores missing for {solar_per_person[seifa_score_col].isnull().sum()} postcodes"
                )

        if population_col in solar_per_person.columns:
            if solar_per_person[population_col].isnull().sum() > 0:
                quality_issues.append(
                    f"Population missing for {solar_per_person[population_col].isnull().sum()} postcodes"
                )

        if quality_issues:
            print("Potential Data Quality Issues:")
            for issue in quality_issues:
                print(f"  ⚠ {issue}")
        else:
            print("✓ No major data quality issues detected")

    if verbose:
        print("\n" + "=" * 80)
        print("POWER PER PERSON EDA COMPLETE")
        print("=" * 80 + "\n")

    return results
