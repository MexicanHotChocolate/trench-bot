# A crowd of one

[The paper](a_crowd_of_one.pdf): early warning for crashes in which hundreds of wallets are one person.

`python -m paper.build` draws the figures from `results/` and prints the PDF (needs Edge or Chrome).

The experiments, run from the main folder. They need scikit-learn and scipy, like the tests:

| | Section |
|---|---|
| `python -m paper.experiments.people FOLDER` | 3, who is behind the crashes. Needs recordings with wallet addresses, which are not in here |
| `python -m paper.experiments.variants` | 4, 7 and 8, sizes and training compared on the older coins |
| `python -m paper.experiments.test` | 5, the scores on newer coins |
| `python -m paper.experiments.wallets` | 5, which wallets it marks |
| `python -m paper.experiments.promise` | 6, does the alarm keep its promise |
| `python -m paper.experiments.senses` | 7, what the radar uses |
| `python -m paper.experiments.probe` | 7, does it discover fake wallets alone |
| `python -m paper.experiments.timing` | 7, can it tell when |
| `python -m paper.experiments.leaving` | 7, what leaving at the alarm is worth |
| `python -m paper.experiments.scaling` | 8, size against data |
| `python -m paper.experiments.growing` | 8, one round of the radar retraining itself |
