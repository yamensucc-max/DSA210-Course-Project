"""Python 3.9+. Run python merge_steps.py FOLDER with export.xml and Samsung step_daily_trend CSV together.
Uses dates as exported. Apple sample starts use +0300 even during travel.
Source selection and transition flags are specific to the March 2026 phone switch.
"""
import csv
import sys
from pathlib import Path
from collections import Counter
from datetime import date, timedelta
from xml.etree.ElementTree import iterparse

folder = Path(sys.argv[1] if len(sys.argv)>1 else '.')
samsung_file, = folder.glob('*step_daily_trend*.csv')
samsung = {}
with samsung_file.open(encoding='utf-8-sig', newline='') as f:
    next(f)
    for r in csv.DictReader(f):
        if r['source_type'] == '-2':  # daily aggregate, avoid adding component rows
            day = date.fromisoformat(r['day_time'][:10])
            assert day not in samsung
            samsung[day] = int(r['count'])

apple = Counter()
seen = set()
for _, node in iterparse(folder/'export.xml'):
    if node.tag == 'ExportDate':
        last = date.fromisoformat(node.attrib['value'][:10])
    if node.tag == 'Record' and node.get('type') == 'HKQuantityTypeIdentifierStepCount':
        start, end, value = (node.attrib[k] for k in ('startDate','endDate','value'))
        key = (start,end,value)
        if key not in seen:
            apple[date.fromisoformat(start[:10])] += int(value)
            seen.add(key)
    node.clear()

first = min(samsung)
switch = date(2026,3,27)
with open('daily_steps.csv','w',newline='',encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['date','steps','source','weekday','is_weekend','samsung_steps','apple_steps','status','include_in_summary'])
    for i in range((last-first).days+1):
        d = first + timedelta(days=i)
        source, steps = ('Samsung',samsung.get(d)) if d<switch else ('Apple',apple.get(d))
        status = 'observed'
        if steps is None:
            status = 'missing'
        elif d == first:
            status = 'first_day'
        elif d == last:
            status = 'export_day'
        elif date(2026,3,25) <= d < switch:
            status = 'transition'
        writer.writerow([d,steps,source if steps is not None else '',d.strftime('%A'),int(d.weekday()>=5),samsung.get(d),apple.get(d),status,int(status=='observed')])
