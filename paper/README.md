# Two papers

[First in Line](https://github.com/MexicanHotChocolate/trench-bot/blob/main/paper/first_in_line.pdf): what a place in the queue behind a famous trader is worth. `python -m paper.experiments.race FOLDER KNOWN` and `ahead` make its results.

## A crowd of one

[A Crowd of One](https://github.com/MexicanHotChocolate/trench-bot/blob/main/paper/a_crowd_of_one.pdf): early warning for crashes in which hundreds of wallets are one person.

`python -m paper.build` draws the figures from `results/` and prints both PDFs (needs Edge or Chrome, and `pypdfium2`). My name goes through every page, `stamp.py` does that. The PDFs are only here on GitHub and not in the releases.

The code is MIT, but the two papers aren't. Read them, link to them and cite them, but please ask me before you publish a copy or a changed version.

The experiments, run from the main folder:

| | Section |
|---|---|
| `python -m paper.experiments.dataset FOLDER` | 1, 2 and 6, builds `radar/coins.npz` and checks that it's the same, number by number. Also the example coin and the list of known wallets |
| `python -m paper.experiments.people FOLDER` | 3, who is behind the crashes |
| `python -m paper.experiments.theory FOLDER` | 4, what a crash earns |
| `python -m paper.experiments.test` | 6, the scores on newer coins |
| `python -m paper.experiments.strangers` | 6 and 8, the same with whole groups drawn again |
| `python -m paper.experiments.recipes` | 6, recipes it has never seen |
| `python -m paper.experiments.wallets` | 6, which wallets it marks |
| `python -m paper.experiments.votes` | 7, how far simple counting gets, and who comes back |
| `python -m paper.experiments.senses` | 7, what the radar uses, and the order of trades |
| `python -m paper.experiments.variants` | 5, 7, 10 and 11, sizes, attention and training compared on the older coins |
| `python -m paper.experiments.promise` | 8, does the alarm keep its promise at another time |
| `python -m paper.experiments.steady` | 8, the alarm that moves with the market |
| `python -m paper.experiments.disguise`, `vaccine` | 9, how it can be fooled |
| `python -m paper.experiments.probe` | 10, does it discover fake wallets alone |
| `python -m paper.experiments.timing` | 10, can it tell when |
| `python -m paper.experiments.leaving` | 10, what leaving at the alarm is worth |
| `python -m paper.experiments.scaling`, `growing` | 11, size against data, and one round of retraining |
| `python -m paper.experiments.remember FOLDER` | not in the paper: what the [AI pilot](../docs/pilot.md) would have remembered about everybody in the recordings |
| `python -m paper.experiments.mayhem FOLDER` | not in the paper: does pump.fun's own agent follow a pattern ([no](../docs/what-failed.md)) |
| `python -m paper.experiments.future` | 12, did the [predictions](predictions.md) come true |

What has to happen after coins graduate is in [another list](predictions_second_crash.md). `python -m tools.after_report` checks it on what the bot collects, and with `paper/graduates.json` it shows the coins it came from. I also checked it on random coins from eleven other days ([rules](predictions_history.md), [what came out](results.md)). What pump.fun's own buying has to do with it is the [next test](predictions_boost.md), and `python -m paper.experiments.boost FOLDER` measures that buying.

FOLDER are the original recordings. They have wallet addresses in them, so they are not in here.
