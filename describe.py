import pandas as pd
import math
df=pd.read_csv('dataset_train.csv', sep=',')
print(df)
cols = []
def percentile(s, p):
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)
for name in df.columns:
    try:
        vals = [float(x) for x in df[name] if not pd.isna(x)]
    except (ValueError, TypeError):
        continue
    if not vals:
        continue
    s = sorted(vals)
    n = len(vals)
    m = sum(vals) / n
    std = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1))
    cols.append((name, [n, m, std, s[0], percentile(s, 0.25), percentile(s, 0.50), percentile(s, 0.75), s[-1]]))
df_out = pd.DataFrame(
    {name: s for name, s in cols},
    index=['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'],
)
print(df_out.to_string())