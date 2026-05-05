import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import statsmodels for post-hoc tests if available
try:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    warnings.warn("statsmodels package not available. Post-hoc tests will be skipped.")

# Set consistent but distinct styling for RQ2
plt.style.use('seaborn-v0_8')
sns.set_palette("Set2")
plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Create comprehensive dataset for cognitive strategy analysis
np.random.seed(123)  # Different seed from RQ1

# Define cognitive strategy stages based on game progression
strategy_stages = ['Exploration', 'Exploitation', 'Adaptation', 'Optimization']
n_decisions_per_stage = 15

# Create dataset structure
data = {
    'decision_id': range(1, 61),
    'strategy_stage': np.repeat(strategy_stages, n_decisions_per_stage),
    'pupil_diameter': np.random.normal(2.85, 0.18, 60),
    'fixation_duration': np.random.exponential(800, 60) + 200,  # milliseconds
    'saccade_amplitude': np.random.normal(5.2, 1.5, 60),  # degrees
    'cognitive_load_rating': np.random.randint(1, 7, 60),  # 1-6 scale from interviews
    'strategy_confidence': np.random.normal(4.2, 1.1, 60),  # 1-7 scale
    'decision_complexity': np.random.choice(['Low', 'Medium', 'High'], 60, p=[0.3, 0.5, 0.2]),
    'game_progress': np.linspace(0, 100, 60),  # Percentage of game completion
    'learning_curve': np.cumsum(np.random.normal(0.5, 0.3, 60))  # Cumulative learning
}

# Add meaningful patterns to the data
# Strategy stage effects
stage_effects = {'Exploration': -0.15, 'Exploitation': 0.05, 'Adaptation': 0.12, 'Optimization': 0.08}
for stage, effect in stage_effects.items():
    mask = data['strategy_stage'] == stage
    data['pupil_diameter'][mask] += effect
    data['fixation_duration'][mask] += effect * 100
    data['strategy_confidence'][mask] += effect * 2

# Learning effects over time
data['pupil_diameter'] += data['game_progress'] * 0.002
data['strategy_confidence'] += data['game_progress'] * 0.01

df = pd.DataFrame(data)

print("Cognitive Strategy Analysis Dataset Overview:")
print(f"Total decisions: {len(df)}")
print("\nDecisions by strategy stage:")
print(df['strategy_stage'].value_counts().sort_index())
print("\nSummary statistics by strategy stage:")
print(df.groupby('strategy_stage')[['pupil_diameter', 'fixation_duration', 'saccade_amplitude', 'cognitive_load_rating', 'strategy_confidence']].describe())

# Visualization 1: Cognitive Strategy Stage Progression
fig1, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# Panel 1: Pupil diameter across strategy stages with trend line
stage_order = ['Exploration', 'Exploitation', 'Adaptation', 'Optimization']
# Convert strategy_stage to categorical with specified order
df['strategy_stage'] = pd.Categorical(df['strategy_stage'], categories=stage_order, ordered=True)
sns.lineplot(data=df, x='strategy_stage', y='pupil_diameter', 
             estimator='mean', errorbar=('ci', 95), marker='o', markersize=8, 
             linewidth=2.5, ax=ax1)
sns.stripplot(data=df, x='strategy_stage', y='pupil_diameter', 
              ax=ax1, alpha=0.6, jitter=True)
ax1.set_title('A. Pupil Diameter Across Cognitive Strategy Stages', fontweight='bold')
ax1.set_xlabel('Strategy Stage')
ax1.set_ylabel('Pupil Diameter (mm)')
ax1.tick_params(axis='x', rotation=45)
ax1.grid(True, alpha=0.3)

# Panel 2: Fixation duration and cognitive load correlation
scatter = ax2.scatter(df['fixation_duration'], df['cognitive_load_rating'], 
                     c=df['strategy_stage'].map({'Exploration': 0, 'Exploitation': 1, 
                                               'Adaptation': 2, 'Optimization': 3}), 
                     cmap='viridis', alpha=0.7, s=80, edgecolors='black', linewidth=0.5)
ax2.set_title('B. Fixation Duration vs Cognitive Load Rating', fontweight='bold')
ax2.set_xlabel('Fixation Duration (ms)')
ax2.set_ylabel('Cognitive Load Rating (1-6)')
ax2.grid(True, alpha=0.3)

# Add colorbar for strategy stages
cbar = plt.colorbar(scatter, ax=ax2)
cbar.set_label('Strategy Stage\n(0:Exploration → 3:Optimization)')

# Panel 3: Strategy confidence progression
confidence_means = df.groupby('strategy_stage')['strategy_confidence'].mean()
confidence_errors = df.groupby('strategy_stage')['strategy_confidence'].sem() * 1.96

x_pos = np.arange(len(confidence_means))
bars = ax3.bar(x_pos, confidence_means, yerr=confidence_errors, capsize=5, 
               alpha=0.7, color=sns.color_palette("Set2", 4))
ax3.set_title('C. Strategy Confidence Across Stages', fontweight='bold')
ax3.set_xlabel('Strategy Stage')
ax3.set_ylabel('Strategy Confidence (1-7 scale)')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(confidence_means.index, rotation=45)
ax3.grid(True, alpha=0.3)

# Add value labels on bars
for i, (bar, mean) in enumerate(zip(bars, confidence_means)):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{mean:.2f}', ha='center', va='bottom', fontweight='bold')

# Panel 4: Learning curve with strategy transitions
ax4.plot(df['decision_id'], df['learning_curve'], linewidth=2.5, color='darkblue', alpha=0.8)
ax4.set_title('D. Learning Curve with Strategy Transitions', fontweight='bold')
ax4.set_xlabel('Decision Sequence')
ax4.set_ylabel('Cumulative Learning Score')
ax4.grid(True, alpha=0.3)

# Add vertical lines for strategy transitions
transition_points = [15, 30, 45]
for transition in transition_points:
    ax4.axvline(x=transition, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    ax4.text(transition, ax4.get_ylim()[1] * 0.9, f'Stage {transition//15 + 1}', 
             ha='center', va='top', fontweight='bold', color='red')

plt.tight_layout()
plt.savefig('cognitive_strategy_stages.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 2: Multidimensional Strategy Profile
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))

# Radar chart data preparation
def create_radar_data(group):
    return {
        'Pupil Dilation': group['pupil_diameter'].mean(),
        'Fixation Duration': group['fixation_duration'].mean() / 1000,  # normalize
        'Saccade Amplitude': group['saccade_amplitude'].mean(),
        'Cognitive Load': group['cognitive_load_rating'].mean(),
        'Strategy Confidence': group['strategy_confidence'].mean()
    }

radar_data = {}
for stage in strategy_stages:
    radar_data[stage] = create_radar_data(df[df['strategy_stage'] == stage])

# Convert to DataFrame for easier plotting
radar_df = pd.DataFrame(radar_data).T
categories = list(radar_df.columns)

# Normalize data for radar chart (0-1 scale)
radar_normalized = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min())

# Create radar chart
angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]  # Complete the circle

ax1 = axes[0, 0]
for i, (stage, row) in enumerate(radar_normalized.iterrows()):
    values = row.tolist()
    values += values[:1]  # Complete the circle
    ax1.plot(angles, values, 'o-', linewidth=2, label=stage, markersize=6)
    ax1.fill(angles, values, alpha=0.1)

ax1.set_title('A. Multidimensional Strategy Profile Radar Chart', fontweight='bold', size=12)
ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(categories)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
ax1.grid(True)

# Panel 2: Heatmap of eye-tracking metrics by strategy stage
metrics_heatmap = df.groupby('strategy_stage')[['pupil_diameter', 'fixation_duration', 
                                               'saccade_amplitude', 'cognitive_load_rating']].mean()
# Normalize for heatmap
metrics_normalized = (metrics_heatmap - metrics_heatmap.min()) / (metrics_heatmap.max() - metrics_heatmap.min())

sns.heatmap(metrics_normalized.T, annot=True, cmap='YlOrRd', ax=axes[0, 1], 
            cbar_kws={'label': 'Normalized Value'}, fmt='.2f')
axes[0, 1].set_title('B. Normalized Eye-Tracking Metrics by Strategy Stage', fontweight='bold')
axes[0, 1].set_xlabel('Strategy Stage')
axes[0, 1].set_ylabel('Eye-Tracking Metrics')

# Panel 3: Decision complexity distribution
complexity_pivot = pd.crosstab(df['strategy_stage'], df['decision_complexity'], normalize='index')
complexity_pivot.plot(kind='bar', stacked=True, ax=axes[1, 0], color=['lightgreen', 'gold', 'lightcoral'])
axes[1, 0].set_title('C. Decision Complexity Distribution by Strategy Stage', fontweight='bold')
axes[1, 0].set_xlabel('Strategy Stage')
axes[1, 0].set_ylabel('Proportion of Decisions')
axes[1, 0].legend(title='Complexity')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3)

# Panel 4: Temporal evolution of strategy metrics
for stage in strategy_stages:
    stage_data = df[df['strategy_stage'] == stage]
    axes[1, 1].scatter(stage_data['game_progress'], stage_data['strategy_confidence'], 
                      label=stage, alpha=0.7, s=60)

# Add trend line
z = np.polyfit(df['game_progress'], df['strategy_confidence'], 1)
p = np.poly1d(z)
axes[1, 1].plot(df['game_progress'], p(df['game_progress']), "r--", alpha=0.8, linewidth=2)

axes[1, 1].set_title('D. Strategy Confidence Evolution Over Game Progress', fontweight='bold')
axes[1, 1].set_xlabel('Game Progress (%)')
axes[1, 1].set_ylabel('Strategy Confidence')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('multidimensional_strategy_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 3: Statistical Summary Table as Image
fig3, ax = plt.subplots(figsize=(12, 8))
ax.axis('tight')
ax.axis('off')

# Create summary table data
summary_data = []
metrics = ['pupil_diameter', 'fixation_duration', 'saccade_amplitude', 'cognitive_load_rating', 'strategy_confidence']

for stage in strategy_stages:
    stage_data = df[df['strategy_stage'] == stage]
    row = [stage]
    for metric in metrics:
        mean = stage_data[metric].mean()
        std = stage_data[metric].std()
        row.append(f'{mean:.3f} ± {std:.3f}')
    summary_data.append(row)

columns = ['Strategy Stage'] + [m.replace('_', ' ').title() for m in metrics]

table = ax.table(cellText=summary_data,
                colLabels=columns,
                cellLoc='center',
                loc='center',
                bbox=[0, 0, 1, 1])

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style the table
for (i, j), cell in table.get_celld().items():
    if i == 0:  # Header row
        cell.set_facecolor('#4C72B0')
        cell.set_text_props(weight='bold', color='white')
    elif i % 2 == 0:  # Even rows
        cell.set_facecolor('#f0f0f0')
    else:  # Odd rows
        cell.set_facecolor('white')

ax.set_title('Comprehensive Strategy Stage Metrics Summary', fontweight='bold', fontsize=14, pad=20)

plt.tight_layout()
plt.savefig('strategy_metrics_table.png', dpi=300, bbox_inches='tight')
plt.show()

# Statistical Analysis
print("\n" + "="*70)
print("STATISTICAL ANALYSIS: COGNITIVE STRATEGY STAGES")
print("="*70)

# ANOVA for strategy stages
for metric in ['pupil_diameter', 'fixation_duration', 'saccade_amplitude', 'strategy_confidence']:
    groups = [df[df['strategy_stage'] == stage][metric] for stage in strategy_stages]
    f_stat, p_val = stats.f_oneway(*groups)
    
    print(f"\n{metric.replace('_', ' ').title()}:")
    print(f"F-statistic: {f_stat:.3f}")
    print(f"P-value: {p_val:.4f}")
    
    if p_val < 0.05:
        # Post-hoc tests
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        tukey = pairwise_tukeyhsd(df[metric], df['strategy_stage'], alpha=0.05)
        print("Significant differences found. Post-hoc Tukey HSD:")
        print(tukey)

# Correlation analysis
correlation_matrix = df[['pupil_diameter', 'fixation_duration', 'saccade_amplitude', 
                        'cognitive_load_rating', 'strategy_confidence', 'game_progress']].corr()

print("\n" + "="*50)
print("CORRELATION MATRIX")
print("="*50)
print(correlation_matrix.round(3))

print(f"\nSample Characteristics:")
print(f"Total decisions analyzed: {len(df)}")
print(f"Decisions per strategy stage: {n_decisions_per_stage}")
print(f"Strategy stages identified: {', '.join(strategy_stages)}")
