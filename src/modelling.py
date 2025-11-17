import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from preprocessing import SEIFA_SCORE_COL

# Default modeling constants
DEFAULT_MAX_KW_PER_PERSON = 15


def fit_quadratic_polynomial_model(
    data, date_str, seifa_score_col=SEIFA_SCORE_COL, max_kw_per_person=DEFAULT_MAX_KW_PER_PERSON, plot=True
):
    """
    Fit a quadratic polynomial regression model to predict solar adoption
    (power per person) based on SEIFA score.

    Model: power_per_person = β₀ + β₁(SEIFA) + β₂(SEIFA²)

    Parameters:
    data: DataFrame - Solar power per person data with SEIFA scores
    date_str: str - Date in format 'Oct 2025' (month abbreviation and year)
    seifa_score_col: str - Name of the SEIFA score column (default: 'Score')
    max_kw_per_person: float - Maximum kW per person to filter outliers (default: 15)
    plot: bool - Whether to create a visualization (default: True)

    Returns:
    dict - Dictionary containing model, predictions, metrics, and coefficients
    """
    # Filter data for the specified date
    date_col = date_str
    if date_col not in data.columns:
        print(f"Error: Date column '{date_col}' not found in data.")
        return None

    # Filter outliers
    plot_data = data[data[date_col] < max_kw_per_person].copy()
    plot_data = plot_data[[seifa_score_col, date_col]].dropna()

    if plot_data.empty:
        print(f"No data available for date {date_str} after filtering.")
        return None

    # Prepare features and target
    X = plot_data[[seifa_score_col]].values
    y = plot_data[date_col].values

    # Create polynomial features (degree 2: SEIFA, SEIFA²)
    poly_features = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly_features.fit_transform(X)

    # Fit the model
    model = LinearRegression()
    model.fit(X_poly, y)

    # Make predictions
    y_pred = model.predict(X_poly)

    # Calculate metrics
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    # Extract coefficients
    # X_poly columns: [1, SEIFA, SEIFA²]
    intercept = model.intercept_
    coef_seifa = model.coef_[1]  # Linear term
    coef_seifa_squared = model.coef_[2]  # Quadratic term

    # Calculate the vertex of the parabola (maximum point)
    # For ax² + bx + c, vertex at x = -b/(2a)
    vertex_seifa = -coef_seifa / (2 * coef_seifa_squared) if coef_seifa_squared != 0 else None
    vertex_power = (
        model.predict(poly_features.transform([[vertex_seifa]]))[0] if vertex_seifa else None
    )

    # Print model summary
    print(f"\n{'='*60}")
    print(f"Quadratic Polynomial Regression Model - {date_str}")
    print(f"{'='*60}")
    print(f"\nModel Equation:")
    print(
        f"Power per Person = {intercept:.6f} + {coef_seifa:.6f}×SEIFA + {coef_seifa_squared:.6f}×SEIFA²"
    )
    print(f"\nCoefficients:")
    print(f"  Intercept (β₀): {intercept:.6f}")
    print(f"  Linear term (β₁): {coef_seifa:.6f}")
    print(f"  Quadratic term (β₂): {coef_seifa_squared:.6f}")
    print(f"\nModel Performance:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  RMSE: {rmse:.4f} kW per person")
    print(f"\nParabola Vertex (Maximum Point):")
    if vertex_seifa:
        print(f"  SEIFA Score: {vertex_seifa:.2f}")
        print(f"  Predicted Power: {vertex_power:.4f} kW per person")
    print(f"\nNumber of samples: {len(plot_data)}")
    print(f"{'='*60}\n")

    # Create visualization if requested
    if plot:
        plt.figure(figsize=(12, 8))

        # Scatter plot of actual data
        plt.scatter(
            plot_data[seifa_score_col], y, alpha=0.5, s=50, label="Actual Data", color="steelblue"
        )

        # Plot fitted curve
        seifa_range = np.linspace(
            plot_data[seifa_score_col].min(), plot_data[seifa_score_col].max(), 200
        )
        seifa_range_poly = poly_features.transform(seifa_range.reshape(-1, 1))
        power_pred_range = model.predict(seifa_range_poly)
        plt.plot(
            seifa_range,
            power_pred_range,
            "-",
            linewidth=2.5,
            label="Quadratic Fit",
            color="crimson",
        )

        # Mark the vertex if it's within the data range
        if vertex_seifa and (
            plot_data[seifa_score_col].min() <= vertex_seifa <= plot_data[seifa_score_col].max()
        ):
            plt.plot(
                vertex_seifa,
                vertex_power,
                "go",
                markersize=12,
                label=f"Maximum (SEIFA={vertex_seifa:.1f})",
                zorder=5,
            )

        plt.xlabel("SEIFA Score (Socio-Economic Status)", fontsize=12)
        plt.ylabel("Solar Power Output per Person (kW)", fontsize=12)
        plt.title(
            f"Quadratic Polynomial Regression: SEIFA Score vs Solar Adoption\n"
            f"{date_str} (R² = {r2:.3f}, RMSE = {rmse:.3f} kW/person)",
            fontsize=14,
            fontweight="bold",
        )
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # Return model results
    return {
        "model": model,
        "poly_features": poly_features,
        "predictions": y_pred,
        "actual": y,
        "r2_score": r2,
        "rmse": rmse,
        "coefficients": {
            "intercept": intercept,
            "seifa_linear": coef_seifa,
            "seifa_squared": coef_seifa_squared,
        },
        "vertex": {"seifa": vertex_seifa, "power": vertex_power},
        "data": plot_data,
    }
