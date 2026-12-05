from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('artifacts/ipn/mediapipe_ablation')
report = json.loads((root / 'runs/comparison.json').read_text())
views = ['full', 'no-angles', 'shuffled-interior']
labels = ['Full ordered sequence', 'Without joint angles', 'Shuffled interior frames']
colors = ['#0d766b', '#5278ae', '#9b6641']
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, (key, title) in zip(axes, [('macro_f1', 'All 14 gestures'), ('G01', 'Single-finger click'), ('G02', 'Two-finger click')]):
    for row, (view, color) in enumerate(zip(views, colors)):
        values = [100 * run[key] for run in report['variants'][view]['by_seed']]
        avg = 100 * report['variants'][view]['metrics'][key]['mean']
        ax.hlines(row, min(values), max(values), color=color, linewidth=1.4, alpha=.72)
        ax.scatter(values, [row] * 3, s=27, color=color, alpha=.55)
        ax.scatter([avg], [row], marker='D', s=43, facecolor='white', edgecolor=color, linewidth=1.6, zorder=3)
        ax.text(99.5, row, f'{avg:.2f}', ha='right', va='center', fontsize=10, color='#263341')
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlabel('Validation F1 (%)', fontsize=9)
    ax.set_xlim(0, 102)
    ax.set_ylim(2.55, -.55)
    ax.set_yticks(range(3), labels)
    ax.xaxis.grid(True, color='#dbe3e8', linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.spines[['top', 'left', 'right']].set_visible(False)
fig.suptitle('MediaPipe landmarks with matched causal TCNs', fontsize=14, x=.062, ha='left')
fig.text(.065, .03, 'Same 725 IPN validation clips. Dots show seeds 42–44; diamonds show the mean.', fontsize=9, color='#53616b')
fig.tight_layout(rect=(.055, .08, 1, .90))
fig.savefig(root / 'validation_ablation.png', dpi=170, facecolor='white')
