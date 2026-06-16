import os
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.legend_handler import HandlerBase
import matplotlib.patches as mpatches

# Set professional plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_context("paper", font_scale=1.4)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['lines.linewidth'] = 2.5
plt.rcParams['lines.markersize'] = 8

# Mapping for clean labels
MODEL_LABELS = {
    'ppo': 'PPO (Online)',
    'bc': 'BC',
    'iql': 'IQL',
    'cql': 'CQL'
}

DECOY_ORDER = [0, 1, 3, 2]
DECOY_LABELS = ['Unprocessed', 'Interpolated', 'Binned (2hr)', 'Binned (4hr)']

# Custom Handler for Section Headers in Legend
class LegendTitleHandler(HandlerBase):
    def __init__(self, fontsize=14):
        super().__init__()
        self.fontsize = fontsize

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        txt = plt.Text(xdescent, ydescent + height / 2, orig_handle.get_label(),
                       fontsize=self.fontsize, ha='left', va='center', color='black', weight='bold')
        return [txt]

def plot_metric_grid(df: pl.DataFrame, metric_base: str, ylabel: str, output_path: str):
    """
    Plots a 1x2 grid:
    Cols: eval_forced_interval = 0 (UVA/Padova Irregular), 1 (UVA/Padova Regular)
    Only plots the overall cohort subgroup.
    """
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 3), sharey=True)
    
    # Extract PPO Baseline
    ppo_df = df.filter(pl.col('model_type') == 'ppo')
    
    # Offline Models
    offline_df = df.filter(pl.col('model_type').is_in(['bc', 'iql', 'cql']))
    
    # Use Viridis color palette to match plots.py
    viridis_colors = sns.color_palette("viridis", 4)
    decoy_colors = {
        0: viridis_colors[0], # Unprocessed
        1: viridis_colors[1], # Interpolated
        3: viridis_colors[2], # Binned (2hr)
        2: viridis_colors[3]  # Binned (4hr)
    }
    
    mtypes = ['bc', 'iql', 'cql']
    x_indices = np.arange(len(mtypes))
    bar_width = 0.2
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width
    
    subgroup = 'cohort'
    metric = f"{subgroup}_{metric_base}"
    
    titles = ["UVA/Padova Irregular", "UVA/Padova Regular"]
    
    for col_idx, eval_forced in enumerate([0, 1]):
        ax = axes[col_idx]
        
        # Filter data for this evaluation setting
        env_df = offline_df.filter(pl.col('eval_forced_interval') == eval_forced)
        env_ppo = ppo_df.filter(pl.col('eval_forced_interval') == eval_forced)
        
        # 1. Plot PPO Baseline
        if not env_ppo.is_empty():
            ppo_mean = env_ppo[f"{metric}_mean_iqm"][0]
            # Draw line (PPO Mean)
            ax.axhline(y=ppo_mean, color='red', alpha=0.3, linestyle='-', linewidth=1.5, zorder=2)
            # Draw 95% CI shaded region
            ax.axhspan(ppo_mean - 0.015, ppo_mean + 0.015, color='red', alpha=0.15, zorder=1)
            
        # 2. Plot Offline Models
        for i, d in enumerate(DECOY_ORDER):
            y, y_low, y_high = [], [], []
            
            for mtype in mtypes:
                m_df = env_df.filter((pl.col('model_type') == mtype) & (pl.col('decoy_interval') == d))
                if not m_df.is_empty():
                    y.append(m_df[f"{metric}_mean_iqm"][0])
                    y_low.append(m_df[f"{metric}_2.5%"][0])
                    y_high.append(m_df[f"{metric}_97.5%"][0])
                else:
                    y.append(np.nan)
                    y_low.append(np.nan)
                    y_high.append(np.nan)
            
            y = np.array(y)
            y_low = np.array(y_low)
            y_high = np.array(y_high)
            
            lower_errors = np.maximum(0, y - y_low)
            upper_errors = np.maximum(0, y_high - y)
            
            color = decoy_colors[d]
            offset = offsets[i]
            
            # Draw bars with white edges to make them look premium
            ax.bar(x_indices + offset, y, bar_width, color=color, alpha=0.9, edgecolor='white', linewidth=0.8, zorder=3)
            
            valid = ~np.isnan(y)
            if np.any(valid):
                ax.errorbar((x_indices + offset)[valid], y[valid], 
                            yerr=[lower_errors[valid], upper_errors[valid]], 
                            fmt='none', ecolor='black', capsize=3, elinewidth=1.2, zorder=4)
        
        # Formatting individual axes
        ax.set_title(titles[col_idx], fontsize=16, pad=10)
        ax.set_xticks(x_indices)
        ax.set_xticklabels([MODEL_LABELS[m] for m in mtypes], rotation=0, fontsize=12)
        ax.set_xlabel("Algorithm", fontsize=14)
        ax.tick_params(axis='y', labelsize=12)
        
        # Grid lines: horizontal only
        ax.yaxis.grid(True, linestyle='-', color='#e0e0e0', alpha=0.8, zorder=0)
        ax.xaxis.grid(False)
        
        # Despine to match seaborn look
        sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        
        # Y-axis limits
        ax.set_ylim(0, 1.05)
        
    # Y-axis label on the left subplot
    axes[0].set_ylabel(ylabel, fontsize=14)
    
    # Construct Legend
    handles = []
    labels = []
    
    for i, label in enumerate(DECOY_LABELS):
        handles.append(mpatches.Patch(color=viridis_colors[i], alpha=0.9))
        labels.append(label)
        
    # Spacer
    handles.append(mpatches.Patch(color='none'))
    labels.append("")
    
    # Reference section header
    ref_handle = mpatches.Patch(color='none', label='Reference')
    handles.append(ref_handle)
    labels.append("")
    
    # PPO Patch
    ppo_patch = mpatches.Patch(facecolor='red', edgecolor='red', alpha=0.2, linewidth=1)
    handles.append(ppo_patch)
    labels.append("PPO 95% CI")
    
    # Adjust layout and position the legend on the right
    plt.subplots_adjust(right=0.78, wspace=0.15)
    fig.legend(
        handles=handles,
        labels=labels,
        handler_map={ref_handle: LegendTitleHandler(fontsize=14)},
        loc='upper left',
        bbox_to_anchor=(0.80, 0.75),
        title="Training Dataset",
        frameon=True,
        fontsize=12,
        title_fontsize=14
    )
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")

def main():
    data_path = "../logs_glucose/clinical_performance/clinical_metrics_summary.csv"
    if not os.path.exists(data_path):
        print(f"Could not find {data_path}. Please run get_clinical_performance.py first.")
        return
        
    df = pl.read_csv(data_path)
    
    plots_dir = "../logs_glucose/clinical_performance/plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    print("Generating plots...")
    
    # Plot 1: Time in Range (TIR)
    plot_metric_grid(
        df=df,
        metric_base="tir",
        ylabel="Proportion Time in Target Range",
        output_path=os.path.join(plots_dir, "time_in_range_performance.png")
    )
    
    # Plot 2: Early Terminations
    plot_metric_grid(
        df=df,
        metric_base="early_term",
        ylabel="Proportion Early Terminations",
        output_path=os.path.join(plots_dir, "early_termination_rates.png")
    )
    
    print("All plots generated successfully.")

if __name__ == "__main__":
    main()
