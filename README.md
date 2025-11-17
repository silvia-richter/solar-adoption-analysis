# Solar Installations Analysis

A small data analysis project exploring the relationship between socio-economic factors (SEIFA scores) and solar power adoption across Australian postcodes. This project uses publicly available datasets and analyses solar installation data from 2011 to 2025 to understand how socio-economic status influences residential solar adoption patterns.

## Overview

This project investigates the correlation between SEIFA (Socio-Economic Indexes for Areas) scores and solar power installation rates in Australian postcodes. The analysis reveals interesting patterns, including:

- **Non-linear relationship**: Solar adoption shows an inverted-U relationship with SEIFA scores, with medium-high SEIFA areas showing the highest adoption rates
- **Temporal patterns**: Different SEIFA score groups show varying adoption timelines, with low SEIFA areas experiencing slower growth in recent years
- **Predictive modeling**: A quadratic polynomial regression model captures the relationship between SEIFA scores and solar adoption

## Project Structure

```
Solar Installations/
├── data/
│   ├── seifa_by_postcode.csv          # SEIFA scores and population data by postcode
│   └── sgu_solar_capacity_add.csv      # Solar capacity installation data by postcode and month
├── src/
│   ├── preprocessing.py               # Data loading, cleaning, and transformation functions
│   ├── plots.py                        # Visualization functions
│   ├── modelling.py                   # Statistical modeling functions
│   └── solar_analysis.ipynb           # Main analysis notebook
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

## Features

- **Data Processing**: Loads and processes SEIFA and solar installation data
- **Exploratory Data Analysis**: Comprehensive EDA with summary statistics and data quality checks
- **Data Cleaning**: Removes missing values, outliers, and low-population postcodes
- **Visualizations**: 
  - Solar adoption curves for selected postcodes
  - Scatter plots of SEIFA vs. solar adoption
  - Binned SEIFA analysis
  - Temporal adoption patterns by SEIFA bins
- **Statistical Modeling**: Quadratic polynomial regression to model the relationship between SEIFA scores and solar adoption

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. Clone or download this repository

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Windows (Command Prompt)**:
     ```cmd
     venv\Scripts\activate.bat
     ```
   - **macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook
   # or
   jupyter lab
   ```

## Data Requirements

The project repository includes two CSV files in the `data/` directory:

1. **`seifa_by_postcode.csv`**: Contains SEIFA scores, deciles, and population data for Australian postcodes
   - Columns: `Postcode`, `Score`, `Decile`, `Population`
   - This is a simplified version of the dataset available via the link
   https://www.abs.gov.au/statistics/people/people-and-communities/socio-economic-indexes-areas-seifa-australia/2021/Postal%20Area%2C%20Indexes%2C%20SEIFA%202021.xlsx
   (slimmed down to the summary tab of a multi-tab Excel file and to only columns for one of the socio-economic indeces --- thus avoiding duplicate column names for easier processing)

2. **`sgu-solar-capacity-2011-to-present-and-totals.csv`**: Contains solar capacity installation data
   - Columns: `Postcode`, `Historic Total Rated Power Output In kW (2001 - 2010)`, and monthly columns (e.g., `Jan 2011`, `Feb 2011`, ...)
   - This is the dataset available publicly via the link https://cer.gov.au/document/sgu-solar-capacity-2011-to-present-and-totals
 

## Usage

1. Open the main analysis notebook:
   ```
   src/solar_analysis.ipynb
   ```

2. Run the cells sequentially to:
   - Load and explore the raw data
   - Process and clean the data
   - Calculate accumulated capacity and per-person metrics
   - Generate visualizations
   - Fit statistical models

3. The notebook is organized into sections:
   - **Load Data**: Loads SEIFA and solar data
   - **Perform EDA**: Exploratory data analysis on raw data
   - **Process Data**: Calculate accumulated capacity and normalize by population
   - **Data Verification**: Manual verification of derived data
   - **Clean Data**: Remove missing values and outliers
   - **Visualizations**: Generate various plots and analyses
   - **Modeling**: Fit quadratic polynomial regression model

## Key Findings

### Relationship Between SEIFA and Solar Adoption

The analysis reveals a **non-linear, inverted-U relationship** between SEIFA scores and solar adoption:

- **Low SEIFA areas**: Lower solar adoption rates
- **Medium-high SEIFA areas (around 915)**: Highest solar adoption rates (~1.53 kW per person)
- **Very high SEIFA areas**: Lower adoption than medium-high areas

**Possible explanation**: Very affluent areas may not prioritize solar savings as much, while medium-high SEIFA areas see solar as a valuable investment.

### Temporal Adoption Patterns

- **Medium-high and very high SEIFA areas**: Consistent growth between 2020-2025
- **Low SEIFA areas**: Growth flattens from around 2023 onwards

**Possible explanation**: Increased cost of living in recent years may prevent low-income households from making solar investments.

### Model Performance

The quadratic polynomial regression model achieves:
- **R² Score**: ~0.062 (indicating SEIFA explains a small but meaningful portion of variance)
- **RMSE**: ~0.63 kW per person
- **Parabola Vertex**: SEIFA score of ~919 predicts maximum adoption of ~1.5 kW per person

## Dependencies

- `pandas>=2.0.0` - Data manipulation and analysis
- `matplotlib>=3.7.0` - Plotting and visualization
- `scikit-learn>=1.3.0` - Machine learning and statistical modeling
- `numpy>=1.24.0` - Numerical computing
- `jupyter>=1.0.0` - Interactive notebook environment

## Code Organization

### `preprocessing.py`
Functions for:
- Loading SEIFA and solar data
- Calculating accumulated capacity over time
- Normalizing by population (per-person metrics)
- Data cleaning (removing missing values, outliers, low-population postcodes)
- Exploratory data analysis

### `plots.py`
Functions for:
- Plotting adoption curves for selected postcodes
- Scatter plots of SEIFA vs. solar adoption
- Binned SEIFA analysis visualizations
- Temporal adoption patterns by SEIFA bins

### `modelling.py`
Functions for:
- Fitting quadratic polynomial regression models
- Calculating model metrics (R², RMSE)
- Visualizing model fits


## Notes

- This code was created as an example data analysis project showcasing EDA, story telling and modelling.
- The model is intentionally simple (quadratic polynomial) for interpretability, though it captures the key non-linear relationship.
- The project has been kept small-scale for easy readability. Production-level code improvements like logging, unit tests, etc. have been intentionally omitted. Due to a highly limited timeframe, a PowerBI dashboard was not created.

## License

This code is free to use in any way.


