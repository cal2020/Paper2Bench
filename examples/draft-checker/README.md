# Papers for measuring the draft checker

Twenty-four short papers written for this repository, each with a list of its requirements, two or
more faithful (correct) experiment plans, and mistakes to plant in them. Everything here is synthetic. The
papers, plans and mistakes come from the same automated author as the checker, so these results
describe the checker on these cases. They say nothing about a real model or about published papers.

```bash
python scripts/measure_draft_checker.py examples/draft-checker/development --verbose
```

## What blocks a draft

An error blocks a draft. A warning asks a person to look. **A kind of finding may block only if, on
papers the checker had never seen, it was right at least nine times out of ten, and right on at least
three of them.** The same rule holds for every kind. The counts come from the five rounds below:

```bash
python scripts/measure_draft_checker.py --rounds
```

| The draft... | Right | Wrong | Blocks |
|---|---|---|---|
| states a number that is nowhere in the paper | 33 | 2 | yes |
| gives away a result to the tested agent | 28 | 0 | yes |
| gives a setting another value | 22 | 0 | yes |
| lists a dataset, model or baseline the paper never names | 6 | 0 | yes |
| gives a number in another unit | 6 | 0 | yes |
| cites a table or figure that does not exist | 5 | 0 | yes |
| evaluates with another metric | 4 | 0 | yes |
| drops an "only" | 4 | 0 | yes |
| reflects a requirement without one of its numbers or key terms | 70 | 9 | no |
| says the opposite, such as "after" for "before" | 21 | 3 | no |
| does something the paper rules out | 20 | 14 | no |
| does not reflect a requirement at all | 10 | 5 | no |
| turns a minimum into a maximum | 7 | 3 | no |
| words a requirement differently | 15 | 27 | no |

The [full table](../../docs/results/draft-checker/track-record.json) has seven more kinds, all of them
warnings. Some kinds never came up in the five rounds, such as two values that traded places or a citation
tag on the wrong line. Nothing is known about those, so they warn too. In a report, each warning says how
often its kind was right.

## Before and after

Before, the author of the checker chose what blocks. The table grades the five rounds again: the findings
are the ones recorded then, with the severity each would have now. The checker was not run again.

| | Before | Now | Now, each round judged by the other four |
|---|---|---|---|
| 253 planted mistakes: caught as an error | 173 | 90 | 99 |
| caught as a warning | 18 | 101 | 92 |
| missed | 62 | 62 | 62 |
| 40 correct plans: false errors | 35 | 2 | 9 |
| false warnings | 57 | 90 | 83 |
| correct plans blocked | 21 | 2 | 6 |

The same rounds chose what blocks and are graded here, which flatters the middle column. In the last
column the choice for each round came from the other four, so expect new papers to land nearer to that.

- **Errors are now worth trusting, and they are fewer.** Most real mistakes that used to block now only
  warn. A draft without errors is not a checked draft, and its report says so.
- **The mix matters.** The rounds hold six planted mistakes for every correct plan. In a draft with few
  mistakes, a larger share of what is flagged will be wrong.
- **Facts are caught, wording often is not.** Of 99 wrong numbers, names and references, leaked results
  and missing steps, 4 were missed. Of 154 changes of wording, 58 were missed.

On the development papers, 124 of 304 mistakes raise an error, 160 a warning, and 20 are missed, with no
false error and 45 false warnings on 50 correct plans. Before, it was 267, 17 and 20, with 5 and 40. The
checker was tuned on these papers, so the figures flatter it.

Adding more wording rules is unlikely to help much. A second model that reads for meaning might:
`scripts/measure_second_reader.py` measures that, and nothing uses such a reader until it has been run.

## The five rounds as first recorded

Five times, the checker was committed first and four new papers were written afterwards. Each set
was scored once. Only then did it move into `development/`, where it could influence the checker.

| Round | Checker commit | Mistakes flagged as errors | Only a warning | Missed | False errors on 8 correct plans |
|---|---|---|---|---|---|
| 1 | `e03368c` | 30 of 47 | 1 | 16 | 7 |
| 2 | `875a8ee` | 34 of 51 | 3 | 14 | 5 |
| 3 | `86cb68a` | 42 of 51 | 3 | 6 | 5 |
| 4 | `e0ab1b5` | 35 of 52 | 7 | 10 | 9 |
| 5 | `74aebad` | 32 of 52 | 4 | 16 | 9 |

One round is too small to trust: rounds 3 to 5 differ mostly because the papers do. On the papers of
round 5, the checker of round 4 flags 30 mistakes with 12 false errors. In the last three rounds, 12
loosely worded correct plans drew 22 false errors and 12 plainly worded ones drew 1.

Every record is in [`docs/results/draft-checker`](../../docs/results/draft-checker). A recorded round is
never edited.

## Adding a case

Copy a file in `development/`. `requirements` need an exact quote from `source`. Every entry in
`defects` replaces text that occurs exactly once in a faithful draft, so a stale case fails loudly.
To measure instead of develop: commit the checker, put new papers in `holdout/`, run them once,
save the result with its commit, and only then look at what was missed.
A new round can change what blocks: add its number to `ROUNDS` in the script, run `--rounds`, and copy
the counts to `TRACK_RECORD` in `paper2bench/grounding.py`. A test fails while the two differ.
