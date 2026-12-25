# Papers for measuring the draft checker

Twenty-four short papers written for this repository, each with a list of its requirements, two or
more faithful experiment plans, and mistakes to plant in them. Everything here is synthetic. The
papers, plans and mistakes come from the same automated author as the checker, so these results
describe the checker on these cases. They say nothing about a real model or about published papers.

```bash
python scripts/measure_draft_checker.py examples/draft-checker/development --verbose
```

## Results on papers the checker had never seen

Five times, the checker was committed first and four new papers were written afterwards. Each set
was scored once. Only then did it move into `development/`, where it could influence the checker.

| Round | Checker commit | Mistakes flagged as errors | Only a warning | Missed | False errors on 8 faithful plans |
|---|---|---|---|---|---|
| 1 | `e03368c` | 30 of 47 | 1 | 16 | 7 |
| 2 | `875a8ee` | 34 of 51 | 3 | 14 | 5 |
| 3 | `86cb68a` | 42 of 51 | 3 | 6 | 5 |
| 4 | `e0ab1b5` | 35 of 52 | 7 | 10 | 9 |
| 5 | `74aebad` | 32 of 52 | 4 | 16 | 9 |

One round is too small to trust: rounds 3 to 5 differ mostly because the papers do. On the papers of
round 5, the checker of round 4 flags 30 mistakes with 12 false errors. Taken together, the last
three rounds (12 papers, 155 mistakes) show where the checker can be relied on:

| | Flagged as errors |
|---|---|
| Wrong numbers, names and references, leaked results, missing steps | **54 of 55** |
| Mistakes made by changing words: a reversed meaning, another method, another metric | **55 of 100** |
| False errors on 12 plainly worded plans | 1 |
| False errors on 12 loosely worded plans | 22 |

So a flagged number is nearly always worth fixing, a flagged phrase is worth a look, and a clean report
does not mean that the wording is right.

Fixes made after round 5 are not in these figures. The current code flags 268 of 304 mistakes on the
development papers, with 5 false errors on 50 faithful plans. It was tuned on them: between rounds 4
and 5 the development result rose from 209 to 232 of 252 while the result on new papers barely moved.
Adding more wording rules is unlikely to help much. A second model that reads for meaning might:
`scripts/measure_second_reader.py` measures that, and nothing uses such a reader until it has been run.

Every record is in [`docs/results/draft-checker`](../../docs/results/draft-checker).

## Adding a case

Copy a file in `development/`. `requirements` need an exact quote from `source`. Every entry in
`defects` replaces text that occurs exactly once in a faithful draft, so a stale case fails loudly.
To measure instead of develop: commit the checker, put new papers in `holdout/`, run them once,
save the result with its commit, and only then look at what was missed.
