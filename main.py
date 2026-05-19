# main.py
# Boundary Layer Separation Analysis Pipeline
# Student: Irene Mae Quiapo (TUPM-25-0752)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ---------------------------
# 1. Data Ingestion
# ---------------------------
def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print("[ERROR] Dataset file not found.")
        return None
    except Exception as e:
        print(f"[ERROR] Unexpected issue: {e}")
        return None

# ---------------------------
# 2. Data Cleaning
# ---------------------------
def clean_data(df):
    df = df.drop_duplicates()
    df = df.dropna()
    print("[INFO] Data cleaned successfully.")
    return df

# ---------------------------
# 3. Feature Engineering
# ---------------------------
def add_features(df):
    # Reynolds number (if density, velocity, viscosity available)
    if {'Density','Momentum_x','Laminar_Viscosity'}.issubset(df.columns):
        # Approximate velocity from momentum/density
        df['Velocity'] = df['Momentum_x'] / df['Density']
        chord_length = 1.0  # assume unit chord for normalization
        df['Reynolds'] = (df['Density'] * df['Velocity'] * chord_length) / df['Laminar_Viscosity']
    
    # Cp is already in Pressure_Coefficient column, but keep alias
    if 'Pressure_Coefficient' in df.columns:
        df['Cp'] = df['Pressure_Coefficient']
    
    print("[INFO] Features engineered successfully.")
    return df

# ---------------------------
# 4. Statistical Analysis
# ---------------------------
def compute_statistics(df, column):
    stats = {
        "mean": np.mean(df[column]),
        "median": np.median(df[column]),
        "std_dev": np.std(df[column]),
        "variance": np.var(df[column]),
        "skewness": df[column].skew()
    }
    print(f"[INFO] Statistics for {column}: {stats}")
    return stats

# ---------------------------
# 5. Visualization
# # ---------------------------
# def visualize_data(df):
#     # Histogram of Cp
#     plt.figure(figsize=(6,4))
#     sns.histplot(df['Cp'], kde=True)
#     plt.title("Pressure Coefficient Distribution")
#     plt.savefig("outputs/cp_histogram.png")

#     # Scatter plot: Cp vs x (classic airfoil plot)
#     plt.figure(figsize=(8,4))
#     sns.scatterplot(x=df['x'], y=df['Cp'])
#     plt.title("Cp Distribution Along Airfoil Surface")
#     plt.gca().invert_yaxis()  # convention: Cp plotted inverted
#     plt.savefig("outputs/cp_vs_x.png")

#     # Heatmap of correlations
#     plt.figure(figsize=(8,6))
#     corr = df.corr(numeric_only=True)
#     sns.heatmap(corr, annot=True, cmap="coolwarm")
#     plt.title("Correlation Heatmap")
#     plt.savefig("outputs/correlation_heatmap.png")

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Compute correlation matrix
corr = df.corr(numeric_only=True)

# Optional: remove columns with all NaN correlations
corr = corr.dropna(axis=0, how='all').dropna(axis=1, how='all')

# Create mask for upper triangle (optional cleaner look)
mask = np.triu(np.ones_like(corr, dtype=bool))

# Plot
plt.figure(figsize=(14,10))

sns.heatmap(
    corr,
    mask=mask,                # remove duplicate half
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    center=0,
    annot=False,              # remove cluttered numbers
    square=False,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8}
)

plt.title("Correlation Heatmap", fontsize=18)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

#     # Animated plot: Cp vs x with Mach coloring
#     if 'Mach' in df.columns:
#         fig = px.scatter(df, x="x", y="Cp", color="Mach",
#                          animation_frame=df.index,  # pseudo-time by index
#                          title="Boundary Layer Separation Animation")
#         fig.write_html("outputs/animated_cp_vs_x.html")

#     print("[INFO] Visualizations generated successfully.")
    
    # # Animated plot 2: Mach vs x with Cp coloring
    # if {'Mach','x','Cp'}.issubset(df.columns):
    #     fig2 = px.scatter(df, x="x", y="Mach", color="Cp",
    #                       animation_frame=df.index,  # pseudo-time by index
    #                       title="Mach Distribution Along Airfoil Surface")
    #     fig2.write_html("outputs/animated_mach_vs_x.html")

# ---------------------------
# 6. Main Execution
# ---------------------------
def main():
    filepath = "data/dataset_original.csv"
    df = load_data(filepath)
    if df is not None:
        df = clean_data(df)
        df = add_features(df)
        compute_statistics(df, "Cp")
        if 'Velocity' in df.columns:
            compute_statistics(df, "Velocity")
        visualize_data(df)
        df.to_csv("data/dataset_cleaned.csv", index=False)
        print("[INFO] Pipeline completed successfully.")

if __name__ == "__main__":
    main()
