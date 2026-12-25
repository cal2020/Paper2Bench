# Papers for measuring the draft checker

Sixteen short papers written for this repository, each with a list of its requirements, one or
more faithful experiment plans, and mistakes to plant in them. Everything here is synthetic. The
papers, plans and mistakes come from the same automated author as the checker, so these results
describe the checker on these cases. They say nothing about a real model or about published papers.

```bash
python scripts/measure_draft_checker.py examples/draft-checker/development --verbose
```

## Results on papers the checker had never seen

Three times, the checker was committed first and four new papers were written afterwards. Each set
was scored once. Only then did it move into `development/`, where it could influence the checker.

| Round | Checker commit | Mistakes flagged as errors | Only a warning | Missed | False errors on 8 faithful plans |
|---|---|---|---|---|---|
| 1 | `e03368c` | 30 of 47 | 1 | 16 | 7 |
| 2 | `875a8ee` | 34 of 51 | 3 | 14 | 5 |
| 3 | `86cb68a` | **42 of 51** | 3 | 6 | 5 |

Round 3 is the figure to quote. All five of its false errors were on the four loosely reworded
plans and none on the four plain ones. It caught every changed number, metric, reference and leaked
result, 10 of 15 reversed meanings and 6 of 10 altered method steps.

Three false alarms were fixed after round 3, so the table describes commit `86cb68a` and not the
current code. A new figure needs new papers. The current code flags 174 of 200 mistakes on the
development papers, with 2 false errors on 34 faithful plans; it was tuned on these, so that
number is not evidence of how it does elsewhere.

Every record, including the first two rounds, is in
[`docs/results/draft-checker`](../../docs/results/draft-checker).

## Adding a case

Copy a file in `development/`. `requirements` need an exact quote from `source`. Every entry in
`defects` replaces text that occurs exactly once in a faithful draft, so a stale case fails loudly.
To measure instead of develop: commit the checker, put new papers in `holdout/`, run them once,
save the result with its commit, and only then look at what was missed.
