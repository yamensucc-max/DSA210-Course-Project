# Every Step Tells a Story

**DSA210 · Sabancı University · Personal data analysis**

Do I walk more on weekdays or weekends? Across 118 complete weeks, I averaged **7,393 steps on weekdays and 6,790 on weekends**. The gap was about 603 steps per day. How often did the average describe an actual week?

![Mean daily steps by weekday and the weekday minus weekend difference for each complete week](figures/weekly.png)

## How consistent was the difference?

In **66 of 118 weeks** (56%), I walked more per day on weekdays. Monday had the highest average (7,933) and Sunday the lowest (6,743). A few weeks with large differences in either direction help explain why the overall average can be misleading.

I compared the five weekday counts with the two weekend counts within each Monday–Sunday week, using means so the two groups have equal weight. My null hypothesis was that the mean weekly difference is zero. Adjacent weeks can share a routine, so I resampled blocks of consecutive complete weeks 10,000 times. With four-week blocks, the approximate 95% percentile interval was **−54 to +1,407 steps per day**. It includes zero. Two-week blocks gave −78 to +1,284 and eight-week blocks gave +5 to +1,463. The conclusion depends on block length, so I would be cautious about calling this a stable weekday advantage.

## Can I predict tomorrow's steps?

I used yesterday's total, the count seven days earlier, the previous seven days' mean and the target day's weekend indicator. The model trained once on 656 eligible days. I reserved the last 168 for testing in chronological order. Each forecast used the actual history available before that day. Rows with missing inputs were skipped.

| One-day forecast | Mean absolute error in steps |
|---|---:|
| Linear regression | 3,465 |
| Previous seven days' mean | 3,580 |
| Training median | 3,962 |
| Previous day's count | 4,469 |

Regression reduced the average absolute error by **115 steps (3.2%)** compared with the rolling mean. Even the best forecast missed by thousands of steps on average. A weekly routine alone gives limited guidance for any particular day.

## How I prepared the data

I combined Samsung Health and Apple Health records covering 842 consecutive calendar days in 2024–2026. I retained one Samsung daily aggregate per date and summed distinct Apple step samples by their start date. When both phones recorded steps, I selected one source. I used Samsung through March 26, 2026 and Apple from March 27 onward.

The first day, two phone transition days and the export day may be incomplete. I kept their positions blank to preserve the weekly cycle. The other **838 days** contain 6,060,701 recorded steps, with a daily mean of 7,232 and median of 6,689. Only complete weeks enter the weekday comparison.

The [public table](data/steps.csv) contains a sequential day number, weekday and step count. It omits calendar dates, device identifiers and GPS routes. A phone can miss walks when left behind. Apple timestamps use UTC+3, so travel can shift some steps across midnight. The phone change and changes in my routine overlap. These records cannot establish a causal effect of studying abroad.

## Reproduce the results

From the repository root, run the following with Python 3.11 or 3.12.

```bash
python -m pip install -r requirements.txt
python analysis.py
```

The script prints the summary, uncertainty intervals and forecast errors, then recreates the figure. The public CSV is sufficient. The optional scripts document my private preprocessing workflow. I ran `python merge_steps.py raw_data` followed by `python prepare.py daily_steps.csv` with my original health exports stored locally.

## Next question

Did the weekday pattern change during my exchange semester? I plan to verify the travel dates before defining the comparison periods and check whether the result holds within each device period.
