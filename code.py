import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

fg = pd.read_csv('fear_greed_index.csv')
tr = pd.read_csv('historical_data.csv')

fg['date'] = pd.to_datetime(fg['date'])
tr['Trade_Datetime'] = pd.to_datetime(tr['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
tr['date'] = tr['Trade_Datetime'].dt.normalize()

merged = pd.merge(tr, fg, on='date', how='inner')
merged['Net_PnL'] = merged['Closed PnL'] - merged['Fee']
merged['Is_Win'] = merged['Net_PnL'] > 0
merged['Is_Closed'] = merged['Closed PnL'] != 0

closed = merged[merged['Is_Closed']].copy()

cat_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']

def get_stats(df):
    res = []
    for c in cat_order:
        sub = df[df['classification'] == c]
        res.append({
            'Regime': c,
            'Total Trades': len(sub),
            'Total Vol ($M)': sub['Size USD'].sum() / 1e6,
            'Avg Size ($)': sub['Size USD'].mean(),
            'Total Fees ($)': sub['Fee'].sum(),
            'Avg Fee ($)': sub['Fee'].mean(),
            'Win Rate (%)': (sub['Net_PnL'] > 0).mean() * 100,
            'Total Net PnL ($)': sub['Net_PnL'].sum(),
            'Mean PnL ($)': sub['Net_PnL'].mean(),
            'Median PnL ($)': sub['Net_PnL'].median(),
            'Std Dev PnL ($)': sub['Net_PnL'].std(),
            'Sharpe Ratio (Trade)': sub['Net_PnL'].mean() / sub['Net_PnL'].std() if sub['Net_PnL'].std() != 0 else 0
        })
    return pd.DataFrame(res)

stats_summary = get_stats(closed)
print("=== STATS SUMMARY ===")
print(stats_summary.to_string())

pnl_groups = [closed[closed['classification'] == c]['Net_PnL'] for c in cat_order]
f_stat, anova_p = stats.f_oneway(*pnl_groups)
kw_stat, kw_p = stats.kruskal(*pnl_groups)

contingency_win = pd.crosstab(closed['classification'], closed['Is_Win'])
chi2, chi2_p, dof, ex = stats.chi2_contingency(contingency_win)

print("\n=== STATISTICAL SIGNIFICANCE TESTS ===")
print(f"ANOVA F-stat: {f_stat:.4f}, p-val: {anova_p:.4e}")
print(f"Kruskal-Wallis H-stat: {kw_stat:.4f}, p-val: {kw_p:.4e}")
print(f"Chi-Square Chi2-stat: {chi2:.4f}, p-val: {chi2_p:.4e}")

account_summary = closed.groupby('Account').agg(
    Total_Trades=('Trade ID', 'count'),
    Total_PnL=('Net_PnL', 'sum'),
    Win_Rate=('Is_Win', 'mean'),
    Total_Volume=('Size USD', 'sum')
).reset_index()

account_summary['PnL_Quartile'] = pd.qcut(account_summary['Total_PnL'], q=4, labels=['Bottom 25%', 'Q2', 'Q3', 'Top 25%'])

print("\n=== TRADER SEGMENTATION OVERVIEW ===")
print(account_summary.groupby('PnL_Quartile').agg(
    Accounts=('Account', 'count'),
    Avg_Trades=('Total_Trades', 'mean'),
    Avg_PnL=('Total_PnL', 'mean'),
    Avg_Win_Rate=('Win_Rate', 'mean'),
    Avg_Volume=('Total_Volume', 'mean')
))

top_traders = account_summary[account_summary['Total_PnL'] >= account_summary['Total_PnL'].quantile(0.75)]['Account']
closed['Trader_Tier'] = np.where(closed['Account'].isin(top_traders), 'Top 25% Traders', 'Bottom 75% Traders')

tier_sentiment = closed.groupby(['Trader_Tier', 'classification']).agg(
    Avg_PnL=('Net_PnL', 'mean'),
    Win_Rate=('Is_Win', 'mean'),
    Avg_Size=('Size USD', 'mean')
).reset_index()

print("\n=== TIER PERFORMANCE BY SENTIMENT ===")
print(tier_sentiment.to_string())

closed['Position_Type'] = np.where(
    (closed['Side'] == 'SELL') & (closed['Start Position'] > 0), 'Long',
    np.where((closed['Side'] == 'BUY') & (closed['Start Position'] < 0), 'Short', 'Other')
)

ls_summary = closed[closed['Position_Type'].isin(['Long', 'Short'])].groupby(['classification', 'Position_Type']).agg(
    Trades=('Trade ID', 'count'),
    Total_PnL=('Net_PnL', 'sum'),
    Mean_PnL=('Net_PnL', 'mean'),
    Win_Rate=('Is_Win', 'mean')
).reset_index()

print("\n=== LONG VS SHORT INTERACTION BY SENTIMENT ===")
print(ls_summary.to_string())

closed['classification'] = pd.Categorical(closed['classification'], categories=cat_order, ordered=True)
ls_summary['classification'] = pd.Categorical(ls_summary['classification'], categories=cat_order, ordered=True)

plt.style.use('dark_background')
fig = plt.figure(figsize=(18, 12))
gs = GridSpec(2, 2, figure=fig)
colors = {'Extreme Fear': '#3b4cc0', 'Fear': '#87c5ff', 'Neutral': '#dddddd', 'Greed': '#f49a7b', 'Extreme Greed': '#b40426'}

ax1 = fig.add_subplot(gs[0, 0])
sns.barplot(data=stats_summary, x='Regime', y='Total Net PnL ($)', ax=ax1, palette=list(colors.values()), alpha=0.8)
ax1_twin = ax1.twinx()
sns.lineplot(data=stats_summary, x='Regime', y='Mean PnL ($)', ax=ax1_twin, color='white', marker='o', markersize=10, linewidth=3)
ax1.set_title('Total Realized PnL vs Mean PnL per Trade', fontsize=14)
ax1.set_ylabel('Total Net PnL ($)')
ax1_twin.set_ylabel('Mean PnL ($) [White Line]')
ax1.tick_params(axis='x', rotation=45)

ax2 = fig.add_subplot(gs[0, 1])
sns.barplot(data=tier_sentiment, x='classification', y='Win_Rate', hue='Trader_Tier', ax=ax2, palette=['#ff4444', '#44ff44'])
ax2.set_title('Win Rate: Top 25% vs Bottom 75% Traders by Sentiment', fontsize=14)
ax2.set_xlabel('')
ax2.set_ylabel('Win Rate')
ax2.set_ylim(0.5, 1.0)
ax2.tick_params(axis='x', rotation=45)

ax3 = fig.add_subplot(gs[1, 0])
sns.scatterplot(data=stats_summary, x='Avg Size ($)', y='Avg Fee ($)', s=stats_summary['Total Trades']/50, 
                c=[colors[c] for c in stats_summary['Regime']], ax=ax3, alpha=0.8, edgecolor='white')

for i, txt in enumerate(stats_summary['Regime']):
    ax3.annotate(txt, (stats_summary['Avg Size ($)'].iloc[i], stats_summary['Avg Fee ($)'].iloc[i]), 
                 xytext=(10,-10), textcoords='offset points', color='white')

ax3.set_title('Capital Efficiency: Avg Size vs Avg Fee Paid', fontsize=14)
ax3.set_xlabel('Average Trade Size ($)')
ax3.set_ylabel('Average Fee Paid ($)')

ax4 = fig.add_subplot(gs[1, 1])
sns.barplot(data=ls_summary, x='classification', y='Mean_PnL', hue='Position_Type', ax=ax4, palette=['#00ff00', '#ff0000'])
ax4.set_title('Directional Edge: Mean PnL of Longs vs Shorts', fontsize=14)
ax4.set_xlabel('')
ax4.set_ylabel('Mean PnL per Trade ($)')
ax4.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('final_quant_report.png', facecolor=fig.get_facecolor())
plt.show()