"""Render one PDF and PNG of the paired loop error trajectories."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
for path in (ROOT/'fonts').rglob('*.ttf'):
    font_manager.fontManager.addfont(str(path))
available = {f.name for f in font_manager.fontManager.ttflist}
family = next(name for name in ('Calibri', 'Carlito', 'DejaVu Sans') if name in available)
print(f'Plot font: {family}')
plt.rcParams.update({'font.family':family, 'pdf.fonttype':42, 'font.size':11})
rows = list(csv.DictReader((ROOT/'aggregate.csv').open()))
fig, ax = plt.subplots(figsize=(5.3, 3.35), layout='constrained', facecolor='white')
for method, label, color in (
    ('quest_eviction', 'Quest-based Complete Eviction', '#2464AD'),
    ('fts', 'FTS', '#2A864A'),
):
    series = [row for row in rows if row['method']==method]
    ax.plot([int(row['loop']) for row in series],
            [float(row['mean_error_pct']) for row in series],
            color=color, marker='o', markersize=6, linewidth=2, label=label)
ax.set(xlabel='Loop Index', ylabel='Relative Hidden State Error (%)', xticks=[1,2,3,4], ylim=(0,None))
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y', color='#E4E4E4', linewidth=.7)
ax.set_axisbelow(True)
ax.legend(frameon=False)
for ext in ('png','pdf'):
    fig.savefig(ROOT/f'cross_loop_hidden_error.{ext}', dpi=300, facecolor='white')
