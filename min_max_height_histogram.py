import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# DATI DALL'ANALISI PRECEDENTE (DFC19)
# ============================================================
global_max_absolute = 204.15
avg_max = 36.24
avg_p95 = 13.90
avg_p99 = 21.63

thresholds = [10, 20, 40, 60, 80, 100, 150]
threshold_pcts = [10.6993, 2.1429, 0.3870, 0.1778, 0.0738, 0.0380, 0.0192]

# # ============================================================
# # 1) BAR CHART: STATISTICHE PRINCIPALI
# # ============================================================
# labels = ['Media max\naltezza per tile', 'Media 95°\npercentile', 'Media 99°\npercentile', 'Massimo\nassoluto']
# values = [avg_max, avg_p95, avg_p99, global_max_absolute]
# colors_bar = ['steelblue', 'seagreen', 'coral', 'darkred']

# plt.figure(figsize=(9, 6))
# bars = plt.bar(labels, values, color=colors_bar, edgecolor='black', alpha=0.8, width=0.6)
# plt.title('Statistiche distribuzione altezze DFC19', fontsize=14, fontweight='bold')
# plt.ylabel('Altezza (m)')
# plt.grid(True, alpha=0.3, axis='y')
# for bar, val in zip(bars, values):
#     plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
#              f'{val:.2f} m', ha='center', va='bottom', fontsize=11, fontweight='bold')
# plt.tight_layout()
# plt.savefig('histogram_stats_summary.png', dpi=150)
# print("Grafico salvato come 'histogram_stats_summary.png'")

# ============================================================
# 2) BAR CHART: PERCENTUALE PIXEL SOPRA SOGLIE
# ============================================================
labels_th = [f'>{t}m' for t in thresholds]

plt.figure(figsize=(10, 6))
bars = plt.bar(labels_th, threshold_pcts, color='steelblue', edgecolor='black', alpha=0.7)
# plt.title('Percentuale di pixel sopra le soglie di altezza', fontsize=14, fontweight='bold')
plt.xlabel('Thresholds')
plt.ylabel('Pixel percentage (%)')
plt.grid(True, alpha=0.3, axis='y')
for bar, pct in zip(bars, threshold_pcts):
    y_pos = bar.get_height() + 0.02
    if pct > 1:
        plt.text(bar.get_x() + bar.get_width()/2, y_pos,
                 f'{pct:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    elif pct > 0:
        plt.text(bar.get_x() + bar.get_width()/2, y_pos,
                 f'{pct:.4f}%', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('histogram_thresholds.png', dpi=150)
print("Grafico salvato come 'histogram_thresholds.png'")

# # ============================================================
# # 3) PIE CHART: DISTRIBUZIONE PER FASCE DI ALTEZZA
# # ============================================================
# # Ricava percentuali per fascia: 0-10m = 100 - 10.6993
# # 10-20m = 10.6993 - 2.1429, ecc.
# pcts_by_range = [100 - 10.6993]
# for i in range(len(thresholds) - 1):
#     pcts_by_range.append(threshold_pcts[i] - threshold_pcts[i+1])
# pcts_by_range.append(threshold_pcts[-1])

# range_labels = ['0-10m', '10-20m', '20-40m', '40-60m', '60-80m',
#                 '80-100m', '100-150m', '150-210m', '>210m']

# # Filtra slice con percentuali significative (>0.1%)
# significant = [(l, p) for l, p in zip(range_labels, pcts_by_range) if p > 0.1]
# others = sum(p for l, p in zip(range_labels, pcts_by_range) if p <= 0.1)
# if others > 0:
#     significant.append(('altre', others))

# pie_labels = [s[0] for s in significant]
# pie_values = [s[1] for s in significant]

# plt.figure(figsize=(8, 8))
# wedges, texts, autotexts = plt.pie(
#     pie_values, labels=pie_labels, autopct='%1.2f%%',
#     startangle=90, colors=plt.cm.Blues(np.linspace(0.3, 0.9, len(pie_labels))),
#     textprops={'fontsize': 10}
# )
# plt.title('Distribuzione pixel per fascia di altezza', fontsize=14, fontweight='bold')
# plt.tight_layout()
# plt.savefig('histogram_pie_ranges.png', dpi=150)
# print("Grafico salvato come 'histogram_pie_ranges.png'")

# print("\nTutti i grafici generati con i dati dell'analisi precedente.")
