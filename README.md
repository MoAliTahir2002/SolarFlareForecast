# Forecasting Solar Flares from Solar Dynamics Observatory Images

Mohammed Ali Tahir

**Full report: [SolarFlareForecast_Report.pdf](report/SolarFlareForecast_Report.pdf)**

## Abstract

This project forecasts whether an active region on the Sun will produce a flare of M class or larger in the next 24 hours, using images from NASA's Solar Dynamics Observatory, and tests whether the forecast is good enough for a satellite operator to act on. On 886 test samples from 91 unseen regions, gradient boosting reached a true skill statistic (TSS) of 0.55, with a 95% interval of 0.44 to 0.64. It warned before 90% of flares and raised a warning in 35% of quiet cases. A logistic regression on five magnetic features performed almost as well as a neural network. Four of five written requirements were met and the one on false alarms was not.

## 1. Aims and Objectives

1. Extract physically meaningful features from the images.
2. Compare simple models with a neural network using splits by active region.
3. Measure skill with measures suited to rare events, with uncertainty.
4. Estimate the economic value of acting on the forecast.
5. Verify the forecast against written, testable requirements.

## 2. Methodology

* **Data.** SDOBenchmark: 8,336 training and 886 test samples, each with up to four time steps over 12 hours.
* **Features.** 64 proxies, including field strength, the polarity inversion line and brightness in eight AIA channels.
* **Validation.** All splits are by active region. The test set was scored after the models and requirements were fixed.
* **Models.** Climatology, magnetic logistic regression, gradient boosting and a small CNN.
* **Main measure.** TSS, which is recall minus false alarm rate. Accuracy misleads here, since never warning is 80% accurate.

## 3. Results

**Table 1.** Skill on the test set, with 95% intervals in brackets.

| Model | TSS in cross validation | TSS on test | Recall | False alarm rate | Precision | Brier skill score |
|---|---|---|---|---|---|---|
| Climatology (never warns) | 0.00 | 0.00 | 0.00 | 0.00 | n/a | 0.00 |
| Logistic regression, 5 magnetic features | 0.50 | 0.53 (0.40 to 0.64) | 0.85 | 0.32 | 0.40 | 0.34 |
| Gradient boosting, 64 features | 0.60 | 0.55 (0.44 to 0.64) | 0.90 | 0.35 | 0.39 | 0.36 |
| Small CNN on image patches | 0.58 | 0.56 (0.44 to 0.66) | 0.84 | 0.28 | 0.43 | 0.36 |

![Skill, reliability and precision against recall](figures/01_skill.png)

**Table 2.** Example expense per 100 forecasts, with protection at £20,000 and an unprotected loss at £200,000. Both figures are illustrative.

| Policy | Expense |
|---|---|
| Never protect | £3,970,000 |
| Always protect | £2,000,000 |
| Protect when forecast probability is at least 0.10 | £1,400,000 |
| Perfect forecast | £400,000 |

![Relative economic value](figures/02_decision_value.png)

**Table 3.** Requirements verification.

| ID | Requirement | Measured on test | 95% interval | Verdict |
|---|---|---|---|---|
| R1 | When a forecast is issued for an active region that was not used to build the model, the forecast function shall achieve a true skill statistic of at least 0.50 at its fixed warning threshold. | 0.55 | 0.44 to 0.64 | Pass |
| R2 | When a flare of M class or larger occurs in the 24 hour forecast window, the forecast function shall have issued a warning in at least 75% of cases. | 0.90 | 0.82 to 0.95 | Pass |
| R3 | When no flare of M class or larger occurs in the 24 hour forecast window, the forecast function shall issue a warning in no more than 30% of cases. | 0.35 | 0.26 to 0.44 | Fail |
| R4 | The forecast function shall report a flare probability whose Brier skill score, measured against a constant forecast of the training event rate, is at least 0.10. | 0.36 | 0.19 to 0.49 | Pass |
| R5 | Where the operator's ratio of protection cost to unprotected loss lies between 0.05 and 0.30, protecting whenever the forecast probability is at least that ratio shall cost less than both always protecting and never protecting. | 0.20 | -0.09 to 0.46 | Pass |

## 4. Discussion and Limitations

* The intervals of the three models overlap almost completely, so this test set cannot rank them.
* The polarity inversion line features mattered most, which agrees with the physics of how flares store energy.
* 88% of false alarms were followed by a smaller flare, so many are near misses of a fixed class boundary.
* The test set has three times the share of flares of the training set, so the probabilities are too low on it.
* The images are compressed and clipped, so the features are proxies and not calibrated measurements.
* The samples are not a random draw in time, so this is not an operational forecast score.

## 5. Conclusions

The forecast has real skill and is cheaper to act on than permanent protection or none in the example studied. Its false alarm rate is still too high for operators who find interruptions costly.

## 6. Running the Code

```
pip install -r requirements.txt
python -m pytest tests        # 23 tests
python run_all.py             # about one minute on one core
```

[data/README.md](data/README.md) explains how to rebuild the features from the original images. Every table is in [results/tables.md](results/tables.md).

## 7. References and Credits

SDOBenchmark dataset, i4Ds at FHNW: https://github.com/i4Ds/SDOBenchmark. Images courtesy of NASA/SDO and the AIA and HMI science teams. The full reference list is in the report.
