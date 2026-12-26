# Follow-up tables (test, same-hand, Protocol A)

252 rows from 126 physical sets: each set appears once per watch. Labelled reps: {9: 12, 10: 216, 11: 24}.

## MAE on sets whose label is not 10 (the constant baseline's value)

| method         |   n |   MAE |
|:---------------|----:|------:|
| RepNet         |  36 | 0.139 |
| RepNet+S1      |  36 | 0.25  |
| RepNet-noSynth |  36 | 0.306 |
| RepNet-noTSM   |  36 | 0.361 |
| S1-v2-TSM      |  36 | 0.444 |
| B4             |  36 | 0.722 |
| S1-v2          |  36 | 0.722 |
| B2             |  36 | 0.778 |
| B0             |  36 | 1     |
| S1-v1-tuned    |  36 | 1.75  |
| S1-v1          |  36 | 1.944 |
| B3             |  36 | 2.917 |
| B1             |  36 | 3.278 |

## Rounding floor of the running-count MAE

Truth is reps × fraction, assuming uniform pacing; counts are integers.

|   fraction of set |   lowest possible MAE |
|------------------:|----------------------:|
|              0.25 |                 0.464 |
|              0.5  |                 0.071 |
|              0.75 |                 0.464 |
