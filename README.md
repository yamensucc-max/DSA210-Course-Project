# Every Step Tells a Story

**DSA210 · Sabancı University · Personal data analysis**

**[Download the interactive project](https://github.com/yamensucc-max/DSA210-Course-Project/raw/refs/heads/main/index.html)** · Open the saved HTML file in your browser to explore the trips and play five rounds against both V1 and V2. All charts and data are embedded. The main findings are also available below.

Do I walk more on weekdays or weekends? Across 118 complete weeks, I averaged **7,393 steps on weekdays and 6,790 on weekends**. The gap was about 603 steps per day. How often did the average describe an actual week?

![Mean daily steps by weekday and the weekday minus weekend difference for each complete week](figures/weekly.png)

[Download the interactive dashboard](https://github.com/yamensucc-max/DSA210-Course-Project/raw/refs/heads/main/dashboard.html) and open it in a browser. Select a forecast method and compare errors above and below 10,000 steps. The charts below show the main results.

## Did the pattern change when I travelled?

**Yes, during my US exchange the weekday pattern reversed.** I averaged 1,076 more steps per day on weekends there. On other 2026 days outside my two reported trips, weekdays led by 1,458 steps. London had the highest daily average, and I reached 10,000 steps on 22 of 27 days.

![Daily step distributions and averages for the US, London and remaining 2026 days](figures/travel.png)

| Period | Days | Daily mean | Median | Weekday mean | Weekend mean | 10k+ days |
|---|---:|---:|---:|---:|---:|---:|
| Other 2026 days | 202 | 7,381 | 6,725.5 | 7,793 | 6,335 | 53 |
| US exchange | 113 | 9,520 | 9,204 | 9,206 | 10,282 | 46 |
| London | 27 | 14,030 | 14,112 | 14,615 | 12,360 | 22 |

I used my own travel dates, excluded all four arrival and departure days and kept the original exclusions for the phone switch and incomplete records. The remaining 2026 days may include unreported travel. This table includes partial weeks, while the full study below compares complete weeks only.

### Could switching phones explain the difference?

- **US.** For the 66 exchange days before my phone switch, I compared each day with the same weekday 52 weeks earlier. Both periods used Samsung. I averaged 8,720 versus 6,061 steps, a difference of 2,659. The higher count was already visible before I switched phones.
- **London.** For each day, I averaged its two matching weekdays four weeks earlier and later. All used the iPhone. London averaged 14,030 versus 6,708 for those nearby comparison days. London exceeded that reference on 25 of 27 days.

These checks reduce differences in device and weekday mix. Travel plans, weather and class schedules could still explain part of the gap. A single trip cannot establish a general effect of a country.

## Can a 6,542-step day be part of an active stretch?

Yes. On day 735 in London I recorded only **6,542 steps**, but the previous seven days averaged **11,874**. K-Means grouped that day with higher activity days. This explains how all 27 days in London could fall in that group even though only 22 reached 10,000 steps.

![Walking patterns by recent mean and current steps, with trip shares](figures/clusters.png)

| Group | Days | Mean steps that day | Mean over the prior week |
|---|---:|---:|---:|
| Lower activity | 595 | 5,523 | 6,248 |
| Higher activity | 229 | 11,616 | 9,692 |

I used two features, today's total and the mean of the seven preceding calendar days. I standardized each feature to give it equal weight. K-Means saw no trip labels. The diamonds show the two cluster centers in steps. I named the groups after fitting them.

| Number of clusters | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| Mean silhouette score | 0.450 | 0.362 | 0.362 | 0.348 | 0.354 |

I selected two groups because their silhouette score was highest. This score compares how close each point is to its own group versus its nearest alternative. Ten additional random seeds gave identical assignments after allowing for label swaps. The groups describe this record. They do not establish two distinct types of behavior or predict future steps.

**Why the sample changes.** Of 838 recorded days, 824 had a complete preceding week. The phone switch removed seven more US days from this comparison, leaving 73 of 106 (68.9%) in the higher group versus 71 of 202 (35.1%) on other 2026 days. Recent history can include time before a trip. Dropping the first seven full days of each trip leaves 68 of 99 US days and 20 of 20 London days in the higher group. Overlapping windows and a single visit limit generalization.

[Daily group assignments](data/profiles.csv) · [Clustering code](clusters.py)

## How consistent was the difference?

In **66 of 118 weeks** (56%), I walked more per day on weekdays. Monday had the highest average (7,933) and Sunday the lowest (6,743). A few weeks with large differences in either direction help explain why the overall average can be misleading.

I compared the five weekday counts with the two weekend counts within each Monday–Sunday week, using means so the two groups have equal weight. My null hypothesis was that the mean weekly difference is zero. Adjacent weeks can share a routine, so I resampled blocks of consecutive complete weeks 10,000 times. With four-week blocks, the approximate 95% percentile interval was **−54 to +1,407 steps per day**. It includes zero. Two-week blocks gave −78 to +1,284 and eight-week blocks gave +5 to +1,463. The conclusion depends on block length, so I would be cautious about calling this a stable weekday advantage.

## Does V2 improve on V1?

**V2 reduced mean absolute error by 58 steps (1.7%) on the same 168 days.** It was closer on 82 days. V1 won more often, but V2 saved more steps on average. The paired 95% bootstrap interval for the reduction was −69 to +164 steps (10,000 resamples of consecutive seven-day blocks). The result is compatible with no improvement. These days were previously examined for V1, so this is an exploratory comparison.

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| V1 · Linear regression | 3,465 | 4,314 | 0.131 |
| V2 · Ridge with planned travel | 3,407 | 4,274 | 0.147 |
| V2 · Ridge refitted without travel | 3,525 | 4,425 | 0.086 |

I treated my recorded itinerary as known the evening before each forecast. The travel flag marks full days in the US or London. Removing it reverses the advantage. Only one London trip appears in the test period. A new trip could play out differently.

| Actual day type | Days | V1 MAE | V2 MAE |
|---|---:|---:|---:|
| Below 10,000 | 108 | 2,450 | 2,325 |
| At least 10,000 | 60 | 5,292 | 5,355 |
| London (overlaps the rows above) | 27 | 4,903 | 4,713 |

V2 adds a weekly median and standard deviation, trailing 14- and 30-day averages (at least seven observations), weekday indicators, a yearly sine/cosine pair and the trip flag. I used only prior step counts. I chose among four candidates on the first 656 eligible days. Training started at 376 days and expanded by 70 after each of four consecutive 70-day validation windows. Each pipeline fit any scaling on training rows only.

| Model | Average validation MAE |
|---|---:|
| Ridge (alpha 50) | 3,093 |
| KNN (25 neighbors) | 3,156 |
| V1 reference | 3,188 |
| Random forest | 3,403 |
| Gradient boosting | 3,582 |

I refit Ridge on all 656 earlier days and compared it with the unchanged V1. [Comparison code](model_v2.py) · [Daily forecasts](data/forecasts.csv) · [Fold scores and metrics](data/comparison.json)

## Original V1 experiment

I used yesterday's total, the count seven days earlier, the previous seven days' mean and the target day's weekend indicator. The model trained once on 656 eligible days. I reserved the last 168 for testing in chronological order. Each forecast used the actual history available before that day. Rows with missing inputs were skipped.

| One-day forecast | MAE (steps) | RMSE (steps) |
|---|---:|---:|
| Linear regression | 3,465 | 4,314 |
| Previous seven days’ mean | 3,580 | 4,353 |
| Random forest | 3,638 | 4,549 |
| Training median | 3,962 | 5,232 |
| Previous day | 4,469 | 5,598 |

MAE measures the average absolute miss. RMSE gives larger errors more weight. Linear regression beat the rolling mean by 115 steps in MAE (3.2%). I added a random forest with 300 trees and at least 10 training examples per leaf as an exploratory comparison after seeing the original results. All methods use the same test days.

![Recorded steps compared with the linear forecast on the test days](figures/forecast.png)

### Where did V1 struggle?

On the 60 test days with at least 10,000 recorded steps, regression predicted fewer than 10,000 on **44 days**. Its average absolute error reached 5,292 steps on those 60 days, compared with 2,450 on the other 108 days. The rolling mean did better on those active days (4,389 steps of error). I defined these groups using actual outcomes after forecasting, so I could not have used this result to choose a model in advance.

## How I prepared the data

I combined Samsung Health and Apple Health records covering 842 consecutive calendar days in 2024–2026. I retained one Samsung daily aggregate per date and summed distinct Apple step samples by their start date. When both phones recorded steps, I selected one source. I used Samsung through March 26, 2026 and Apple from March 27 onward.

The first day, two phone transition days and the export day may be incomplete. I kept their positions blank to preserve the weekly cycle. The other **838 days** contain 6,060,701 recorded steps, with a daily mean of 7,232 and median of 6,689. Only complete weeks enter the weekday comparison.

The [public table](data/steps.csv) contains a sequential day number, weekday and step count. It omits calendar dates, device identifiers and GPS routes. A phone can miss walks when left behind. Apple timestamps use UTC+3, so travel can shift some steps across midnight. The phone change and changes in my routine overlap. These records cannot establish a causal effect of studying abroad.

## Reproduce the results

From the repository root, run the following with Python 3.11 or 3.12.

```bash
python -m pip install -r requirements.txt
python travel.py
python analysis.py
```

The travel script recreates the trip comparison and figure. The main script prints the summary, uncertainty intervals and forecast errors, then rebuilds the weekly, forecast and clustering figures and both HTML pages from their templates, including the V2 comparison. The public CSV is sufficient. The optional scripts document my private preprocessing workflow. I ran `python merge_steps.py raw_data` followed by `python prepare.py daily_steps.csv` with my original health exports stored locally.
