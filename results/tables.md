# Tables

Written by run_all.py. Intervals are 95% from 1000 bootstrap resamples of whole active regions.

## Data

| Set | Samples | Active regions | M class or larger | Share | Regions with one |
|---|---|---|---|---|---|
| Training | 8336 | 1091 | 514 | 6.2% | 123 |
| Test | 886 | 91 | 176 | 19.9% | 25 |

## Cross validation on training regions

| Model | TSS | HSS | Recall | False alarm rate | Precision | Brier skill score | Average precision |
|---|---|---|---|---|---|---|---|
| Climatology | 0.00 | 0.00 | 0.00 | 0.00 | n/a | 0.00 |  |
| Magnetic logistic | 0.50 (0.42 to 0.57) | 0.18 | 0.76 | 0.26 | 0.16 | 0.14 | 0.29 |
| Gradient boosting | 0.60 (0.54 to 0.65) | 0.23 | 0.83 | 0.23 | 0.19 | 0.18 | 0.33 |
| Small CNN | 0.58 (0.50 to 0.63) | 0.25 | 0.78 | 0.20 | 0.20 | 0.16 | 0.32 |

## Official test set

| Model | Threshold | TSS | HSS | Recall | False alarm rate | Precision | Accuracy | Brier score | BSS vs training climatology | BSS vs test rate | Average precision | TSS sd over seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Climatology | none | 0.00 | 0.00 | 0.00 | 0.00 | n/a | 0.801 | 0.178 | 0.00 | -0.12 |  |  |
| Magnetic logistic | 0.066 | 0.53 (0.40 to 0.64) | 0.37 (0.24 to 0.50) | 0.85 (0.71 to 0.94) | 0.32 (0.23 to 0.42) | 0.40 (0.26 to 0.52) | 0.712 | 0.118 | 0.34 (0.13 to 0.51) | 0.26 | 0.65 |  |
| Gradient boosting | 0.059 | 0.55 (0.44 to 0.64) | 0.36 (0.24 to 0.49) | 0.90 (0.82 to 0.95) | 0.35 (0.26 to 0.44) | 0.39 (0.25 to 0.50) | 0.698 | 0.113 | 0.36 (0.19 to 0.49) | 0.29 | 0.67 | 0.006 |
| Small CNN | 0.088 | 0.56 (0.44 to 0.66) | 0.41 (0.27 to 0.54) | 0.84 (0.70 to 0.92) | 0.28 (0.19 to 0.37) | 0.43 (0.29 to 0.56) | 0.744 | 0.113 | 0.36 (0.18 to 0.51) | 0.29 | 0.64 | 0.012 |

## Effect of the different event rate (hindsight columns use test labels)

| Model | Mean forecast | Observed rate | BSS vs test rate, as issued | BSS vs test rate, shifted in hindsight | TSS, threshold from cross validation | TSS, best threshold in hindsight |
|---|---|---|---|---|---|---|
| Magnetic logistic | 0.123 | 0.199 | 0.26 | 0.28 | 0.53 | 0.55 |
| Gradient boosting | 0.139 | 0.199 | 0.29 | 0.23 | 0.55 | 0.58 |
| Small CNN | 0.138 | 0.199 | 0.29 | 0.27 | 0.56 | 0.58 |

## Regression of log10 peak flux (mean absolute error)

| Model | Cross validation | Test | Test, flaring samples only |
|---|---|---|---|
| Best constant (training median) | 1.55 | 1.45 (1.30 to 1.60) | 0.96 |
| Magnetic ridge | 1.19 | 1.23 (1.13 to 1.34) | 1.14 |
| Gradient boosting | 0.95 | 0.98 (0.86 to 1.12) | 0.89 |
| Small CNN | 0.98 | 0.96 (0.85 to 1.09) | 0.90 |
| Best constant in hindsight (test median) |  | 1.36 |  |

## Decision example (illustrative: cost 20000 pounds, loss 200000 pounds)

| Policy | Pounds per 100 forecasts |
|---|---|
| Never protect | 3,972,912 |
| Always protect | 2,000,000 |
| Protect when forecast probability is at least 0.10 | 1,404,063 |
| Protect when the warning threshold (0.059) is passed | 1,327,314 |
| Perfect forecast | 397,291 |

## Relative economic value of the working model (probability rule)

| C/L | Value | 95% interval | Value, fixed warning threshold |
|---|---|---|---|
| 0.020 | -0.01 | -0.43 to 0.35 | -0.59 |
| 0.050 | 0.23 | -0.05 to 0.48 | 0.17 |
| 0.101 | 0.35 | 0.13 to 0.55 | 0.42 |
| 0.201 | 0.53 | 0.29 to 0.63 | 0.54 |
| 0.284 | 0.41 | 0.12 to 0.60 | 0.33 |
| 0.505 | 0.25 | 0.05 to 0.39 | -0.55 |

Value is positive for C/L from 0.010 to 0.715 on the grid.

## Requirements

| ID | Measure | Required | Measured on test | 95% interval | Verdict |
|---|---|---|---|---|---|
| R1 | tss | at least 0.5 | 0.546 | 0.445 to 0.644 | Pass |
| R2 | recall | at least 0.75 | 0.898 | 0.816 to 0.949 | Pass |
| R3 | false_alarm_rate | at most 0.3 | 0.352 | 0.263 to 0.441 | Fail |
| R4 | bss_train_clim | at least 0.1 | 0.365 | 0.189 to 0.490 | Pass |
| R5 | min_value_in_band | above 0.0 | 0.199 | -0.094 to 0.460 | Pass |

## Permutation importance by feature group (drop in ROC AUC, held out training folds)

| Group | Features | AUC drop |
|---|---|---|
| Magnetogram: polarity inversion line | 2 | 0.0692 |
| EUV hot channels (94, 131) | 6 | 0.0598 |
| EUV other channels | 15 | 0.0189 |
| Magnetogram: field strength and area | 6 | 0.0141 |
| Magnetogram: change over 12 h | 8 | 0.0022 |
| UV 1700 | 3 | 0.0014 |
| EUV and UV: change over 12 h | 16 | 0.0011 |
| Continuum: sunspot darkness | 4 | 0.0006 |
| Limb distance and data quality | 4 | 0.0000 |

## Top single features

| Feature | AUC drop |
|---|---|
| Field near inversion line, latest (`pil_flux_last`) | 0.0316 |
| AIA 94 brightest 1%, maximum over 12 h (`aia94_p99_tmax`) | 0.0156 |
| Inversion line length, latest (`pil_length_last`) | 0.0059 |
| AIA 304 brightest 1%, maximum over 12 h (`aia304_p99_tmax`) | 0.0042 |
| Saturated field area, latest (`mag_saturated_area_last`) | 0.0029 |
| AIA 94 brightest 1%, latest (`aia94_p99_last`) | 0.0027 |
| Inversion line length, change over 12 h (`pil_length_delta`) | 0.0019 |
| AIA 131 brightest 1%, maximum over 12 h (`aia131_p99_tmax`) | 0.0015 |

## Worst cases of the working model on the test set

| Kind | Sample | Peak flux (W/m2) | Forecast probability | Unsigned field percentile | Inversion line percentile | Off disc share |
|---|---|---|---|---|---|---|
| Missed flare | 12230_2014_12_08_10_24_01_0 | 1e-05 | 0.002 | 58 | 23 | 0.00 |
| Missed flare | 12673_2017_09_03_05_49_01_0 | 1.4e-05 | 0.005 | 45 | 47 | 0.00 |
| Missed flare | 12473_2016_01_01_00_11_01_0 | 2.7e-05 | 0.011 | 71 | 85 | 0.10 |
| False alarm | 11967_2014_02_02_22_08_01_0 | 9.3e-06 | 0.619 | 100 | 97 | 0.00 |
| False alarm | 11974_2014_02_14_16_40_16_0 | 7.8e-06 | 0.564 | 96 | 95 | 0.00 |
| False alarm | 12222_2014_11_28_08_21_01_1 | 7.9e-06 | 0.548 | 88 | 86 | 0.00 |
