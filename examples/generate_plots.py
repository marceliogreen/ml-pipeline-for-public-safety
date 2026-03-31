"""
Generate example data and plots for the showcase.

This script creates synthetic data (no real city information)
to demonstrate the pipeline's capabilities.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Set random seed for reproducibility
np.random.seed(42)


def generate_example_data():
    """Generate synthetic crime data for demonstration."""
    cities = [f"City {chr(65+i)}" for i in range(10)]  # City A through J
    years = list(range(2010, 2024))

    data = []
    for city in cities:
        # Random characteristics
        population = np.random.randint(100000, 300000)
        base_homicide = np.random.randint(10, 30)
        base_clearance = np.random.uniform(0.35, 0.55)

        # Random intervention year
        intervention_year = np.random.choice([2015, 2016, 2017, 2018, 2019])

        for year in years:
            post_intervention = year >= intervention_year

            # Simulate effect
            homicide = base_homicide + np.random.randint(-5, 5)
            clearance = base_clearance + np.random.normal(0, 0.05)

            if post_intervention:
                clearance += np.random.uniform(0.05, 0.15)

            homicide = max(5, min(50, homicide))
            clearance = max(0.1, min(0.9, clearance))

            data.append({
                "city": city,
                "year": year,
                "population": population,
                "homicide_count": homicide,
                "clearance_count": int(homicide * clearance),
                "clearance_rate": clearance,
                "intervention_year": intervention_year,
                "post_intervention": post_intervention,
            })

    return pd.DataFrame(data)


def create_example_plots(df, output_dir="examples/figures"):
    """Create example plots with synthetic data."""
    import pathlib
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. CATE Distribution Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    cate = np.random.normal(0.08, 0.05, 500)
    ax.hist(cate, bins=50, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(cate.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean CATE: {cate.mean():.3f}")
    ax.axvline(0, color="black", linestyle="-", linewidth=1)
    ax.set_xlabel("Conditional Average Treatment Effect")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Heterogeneous Treatment Effects")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/cate_distribution.png", dpi=150)
    plt.close()

    # 2. SHAP-style Beeswarm Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    feature_names = ["Post-Intervention", "Population", "Region", "Pre-Trend", "Years Since"]
    shap_values = np.random.randn(500, len(feature_names))

    for i, feature in enumerate(feature_names):
        y = shap_values[:, i]
        x = i + np.random.randn(500) * 0.1
        ax.scatter(x, y, alpha=0.5, s=10)

    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha="right")
    ax.set_ylabel("SHAP Value (Impact on Prediction)")
    ax.set_title("Feature Importance (SHAP Beeswarm)")
    ax.axvline(0, color="black", linestyle="-", linewidth=1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_beeswarm.png", dpi=150)
    plt.close()

    # 3. Bass Diffusion Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    years = np.arange(2015, 2031)
    M = 500
    p, q = 0.01, 0.3
    t = years - 2015
    cumulative = M * (1 - np.exp(-(p+q)*t) / (1 + (q/p)*np.exp(-(p+q)*t)))

    ax.plot(years, cumulative, "b-o", linewidth=2, markersize=4)
    ax.axhline(M, color="gray", linestyle="--", label=f"Market Size (M={M})")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative Adoptions")
    ax.set_title("Technology Adoption Forecast (Bass Diffusion)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/bass_diffusion.png", dpi=150)
    plt.close()

    # 4. Time Series Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Show one example city
    city_data = df[df["city"] == "City A"].sort_values("year")
    ax.plot(city_data["year"], city_data["clearance_rate"], "o-", linewidth=2)
    ax.axvline(2016, color="red", linestyle="--", alpha=0.7, label="Intervention")
    ax.set_xlabel("Year")
    ax.set_ylabel("Clearance Rate")
    ax.set_title("Clearance Rate Over Time (City A - Example)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/time_series.png", dpi=150)
    plt.close()

    print(f"Example plots saved to {output_dir}/")


if __name__ == "__main__":
    print("Generating example data and plots...")
    df = generate_example_data()
    df.to_csv("examples/data/example_data.csv", index=False)
    print(f"Generated {len(df)} rows of example data")
    create_example_plots(df)
    print("Done!")
