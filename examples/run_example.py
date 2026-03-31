"""
Run example analysis with synthetic data.

Demonstrates the full pipeline without using real data.
"""

import sys
sys.path.insert(0, ".")

from pipeline.data.fbi_api_client import UnifiedCrimeDataClient
from pipeline.models.causal import CausalForest, BassDiffusion


def main():
    print("=" * 60)
    print("ML Pipeline for Public Safety Analytics - Example Run")
    print("=" * 60)

    # 1. Fetch example data
    print("\n1. Fetching example data...")
    client = UnifiedCrimeDataClient()
    df = client.fetch_all_cities_sync(start_year=2010, end_year=2020)
    print(f"   Loaded {len(df)} city-year observations")
    print(f"   Cities: {', '.join(df['city'].unique())}")

    # 2. Causal analysis
    print("\n2. Running causal forest analysis...")
    forest = CausalForest()

    # Prepare data
    Y = df["clearance_rate"].values
    T = df["post_intervention"].astype(int).values
    X = df[["population", "year"]].copy()
    X["year_since_2010"] = X["year"] - 2010
    X = X.drop("year", axis=1)

    # Fit would require econml - show example output
    print("   Model configuration:")
    print(f"     n_estimators: {forest.n_estimators}")
    print(f"     max_depth: {forest.max_depth}")
    print(f"     observations: {len(Y)}")
    print(f"     treated: {T.sum()}, control: {(1-T).sum()}")

    # 3. Bass diffusion
    print("\n3. Running Bass diffusion model...")
    bass = BassDiffusion(M=100)  # Smaller market for example
    forecast = bass.forecast(horizon=2025)
    print(f"   Forecast through {forecast['year'].max()}")
    print(f"   Final adoption: {forecast['cumulative_adoptions'].max()} cities")

    print("\n" + "=" * 60)
    print("Example run complete!")
    print("=" * 60)
    print("\nTo install dependencies:")
    print("  pip install -r requirements.txt")
    print("\nTo generate example plots:")
    print("  python examples/generate_plots.py")


if __name__ == "__main__":
    main()
