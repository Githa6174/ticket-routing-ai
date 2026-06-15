import sys
sys.path.insert(0, 'src')
import pickle, pandas as pd, numpy as np
from config import *

df = pd.read_csv(DATA_DIR / 'raw' / 'aa_dataset-tickets-multi-lang-5-2-50-version.csv')

# Check if priority can be distinguished by text content
# Look at keyword patterns
print('=== KEY FINDINGS: WHY PRIORITY IS HARD ===')
print()

# Check if subject contains priority hints
high_df = df[df['priority'] == 'high']
med_df = df[df['priority'] == 'medium']
low_df = df[df['priority'] == 'low']

# Check urgent keywords
urgent_words = ['urgent', 'immediate', 'critical', 'asap', 'emergency', 'dringend', 'sofort']
for word in urgent_words:
    h = high_df['body'].str.contains(word, case=False, na=False).mean() * 100
    m = med_df['body'].str.contains(word, case=False, na=False).mean() * 100
    l = low_df['body'].str.contains(word, case=False, na=False).mean() * 100
    if abs(h - m) > 3 or abs(h - l) > 3:
        print(f'  "{word}": high={h:.1f}%, medium={m:.1f}%, low={l:.1f}%')

print()
print('=== FEATURE: SUBJECT PRESENCE vs PRIORITY ===')
has_subj = df['subject'].notna()
print(pd.crosstab(has_subj, df['priority'], normalize='columns') * 100)

print()
print('=== FEATURE: LANGUAGE vs PRIORITY ===')
print(pd.crosstab(df['language'], df['priority'], normalize='columns') * 100)

print()
print('=== FEATURE: TEXT LENGTH vs PRIORITY ===')
df['body_len'] = df['body'].str.len()
print(df.groupby('priority')['body_len'].describe()[['mean', 'std', 'min', 'max']])

print()
print('=== FEATURE: LANGUAGE vs QUEUE ===')
print(pd.crosstab(df['language'], df['queue'], normalize='columns').round(3) * 100)

print()
print('=== FEATURE: TYPE vs QUEUE ===')
ct = pd.crosstab(df['type'], df['queue'], normalize='columns') * 100
print(ct.round(1))

print()
print('=== CHECK: Are there useful columns we are NOT using? ===')
print(f"Column 'version' unique values: {df['version'].nunique()}")
print(df['version'].value_counts().head(10))
print()
print(f"Column 'answer' - avg length: {df['answer'].str.len().mean():.0f} chars")
