import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

RESULTS_CSV = "results_correlation.csv"
OUTPUT_PLOT = "correlation_plot.png"

def main():
    if not os.path.exists(RESULTS_CSV):
        print(f"Error: {RESULTS_CSV} not found. Run the study script first.")
        return

    df = pd.read_csv(RESULTS_CSV)
    
    if df.empty:
        print("Results file is empty.")
        return

    # Check which metrics are available
    available_metrics = [m for m in ["f1", "precision", "recall"] if m in df.columns]
    
    if not available_metrics:
        print("Error: No valid metrics found in the CSV.")
        return
        
    print(f"Plotting {available_metrics} from {len(df)} runs...")

    sns.set_theme(style="whitegrid")
    
    # Create side-by-side subplots sharing the Y axis
    fig, axes = plt.subplots(
        1, 
        len(available_metrics), 
        figsize=(6 * len(available_metrics), 6), 
        sharey=True
    )
    
    # Ensure axes is iterable even if there's only 1 metric
    if len(available_metrics) == 1:
        axes = [axes]

    # Get a color palette to give each subplot a distinct color
    colors = sns.color_palette()

    for i, (ax, metric) in enumerate(zip(axes, available_metrics)):
        color = colors[i % len(colors)]
        
        # Line plot with confidence interval
        sns.lineplot(
            data=df, 
            x="size", 
            y=metric, 
            marker="o", 
            errorbar=('ci', 95),
            color=color,
            ax=ax
        )

        # Individual trial points (subtle)
        sns.scatterplot(
            data=df, 
            x="size", 
            y=metric, 
            alpha=0.3, 
            color=color,
            ax=ax
        )

        ax.set_title(f"{metric.capitalize()}", fontsize=14, fontweight='bold')
        ax.set_xlabel("Number of Curiosity Hard Negatives Added", fontsize=12)
        ax.set_ylim(0, 1.0) # Metrics are between 0 and 1
        
        # Only set Y-label for the far-left plot to avoid clutter
        if i == 0:
            ax.set_ylabel("Score", fontsize=12)
        else:
            ax.set_ylabel("")
        
        # Annotate point counts
        counts = df['size'].value_counts()
        for size, count in counts.items():
            # Calculate the mean for this specific metric to place the text correctly
            avg_score = df[df['size'] == size][metric].mean()
            # Only annotate if the value is not NaN
            if pd.notna(avg_score):
                ax.text(
                    size, 
                    avg_score, 
                    f"n={count}", 
                    verticalalignment='bottom', 
                    horizontalalignment='right', 
                    fontsize=9, 
                    alpha=0.7
                )

    plt.suptitle("Correlation: Curiosity Sample Size vs RAGTruth QA Metrics (Class 1)", fontsize=16, y=1.05)
    plt.tight_layout()
    
    # bbox_inches="tight" ensures the suptitle isn't cut off when saved
    plt.savefig(OUTPUT_PLOT, bbox_inches="tight")
    print(f"Plot saved to {OUTPUT_PLOT}")
    plt.show()

if __name__ == "__main__":
    main()