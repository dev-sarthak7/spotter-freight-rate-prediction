# EDA summary

## Data quality

```
file                                      train_test                validation
rows                                           48000                     12000
date_range                  2025-01-01 to 2025-10-31  2025-11-01 to 2025-12-31
missing_weight                                   300                       165
negative_weight                                  292                       145
weight_at_cap_47500                             1204                       301
missing_market_index                             374                       249
distance_at_floor_70                              48                        21
rate_outliers_2x_from_lane                       672           n/a (no labels)
```

## Median rate per mile by equipment

```
equipment
Dry Van    2.046
Flatbed    2.220
Reefer     2.312
```

## quote_signal

- Weekly corr with log rate/mile ranges from -0.99 to 0.99 (sign flips).
- In validation weeks, |corr(quote_signal, distance)| <= 0.06: no usable signal.

## Lanes

- 64 cities, 4014 directed lanes.