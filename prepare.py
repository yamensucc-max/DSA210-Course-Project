"""Run locally on the private table produced by merge_steps.py."""
from pathlib import Path
import pandas as pd
import sys

table = pd.read_csv(sys.argv[1], parse_dates=['date'])
assert table.date.diff().dropna().eq(pd.Timedelta(days=1)).all()
assert table.date.iloc[0].weekday() == 0
out = pd.DataFrame({'day':table.index+1, 'weekday':table.date.dt.day_name(),
                    'steps':table.steps.where(table.include_in_summary.eq(1)).astype('Int64')})
out.to_csv(Path(__file__).parent/'data'/'steps.csv', index=False)
