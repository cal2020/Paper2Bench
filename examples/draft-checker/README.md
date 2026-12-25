# Papers for measuring the draft checker

Twenty-nine short papers written for this repository, each with a list of its requirements, two or
more correct experiment plans, and mistakes to plant in them. Everything here is synthetic. The first
24 papers were written together with the checker. The last five were written separately, without access
to it. The results say nothing about a real model or about published papers.

```bash
python scripts/measure_draft_checker.py examples/draft-checker/development --verbose
```

## How far to trust the checker

**The best estimate is round 6**: the five papers written without access to the checker, scored once.

| Round 6 | Raised an error | Only a warning | Nothing |
|---|---|---|---|
| 26 wrong numbers, names and references, leaked results, missing steps | 15 | 5 | 6 |
| 44 changes of wording: a reversed meaning, another method, another metric | 0 | 18 | 26 |
| 15 correct plans | 5 wrongly blocked | 9 | 1 |

It flagged 38 of the 70 mistakes. The correct plans drew 9 false errors and 80 false warnings.

**The earlier rounds looked better because their papers were written together with the checker.** In rounds 1
to 5 it flagged 191 of 253 mistakes. Those papers and plans use words that the checker was written for.
Do not use them to judge how it does on a new paper.

- **An error** blocks the draft. Fix it first.
- **A warning** means that this kind of finding has been wrong too often, or has come up too rarely, to
  block. Compare the draft with the paper and decide. The report says how often the same kind was right.
- **No finding** does not mean that the draft is right. In round 6, 32 of 70 mistakes raised nothing.

After round 6 two things changed, and **the present version has not been tried on new papers**. The round
now counts in the rule below. And the faults in reading that wrongly blocked correct plans are fixed: the
checker had read "a hundred and four" as 100 and 4, had not matched "120 kops/s" with 120,000 operations
per second or "50% reads" with "half of them are reads", had read "a part per million" as a million, and
had taken the word "Benchmark" for the name of a dataset.

## What blocks a draft

**A kind of finding may block only if, on papers the checker had never seen, it was right at least nine
times out of ten, and right on at least three of them.** The same rule holds for every kind. The counts
come from the six rounds, as recorded before any fix:

```bash
python scripts/measure_draft_checker.py --rounds
```

| The draft... | Right | Wrong | Blocks |
|---|---|---|---|
| gives away a result to the tested agent | 38 | 0 | yes |
| gives a setting another value | 26 | 2 | yes |
| gives a number in another unit | 6 | 0 | yes |
| cites a table or figure that does not exist | 5 | 0 | yes |
| evaluates with another metric | 4 | 0 | yes |
| drops an "only" | 4 | 0 | yes |
| states a number that is nowhere in the paper | 40 | 6 | no |
| turns a minimum into a maximum | 13 | 3 | no |
| reflects a requirement without one of its numbers or key terms | 84 | 27 | no |
| says the opposite, such as "after" for "before" | 28 | 10 | no |
| lists a dataset, model or baseline the paper never names | 6 | 3 | no |
| does something the paper rules out | 20 | 14 | no |
| does not reflect a requirement at all | 10 | 8 | no |
| words a requirement differently | 18 | 39 | no |

The [full table](../../docs/results/draft-checker/track-record.json) has eight more kinds, all of them
warnings. Some kinds never came up in a round, such as two values that traded places or a citation tag on
the wrong line. Nothing is known about those, so they warn too.

Two kinds blocked until round 6: a number that is nowhere in the paper, and a listed name. The reading
faults above caused most of their wrong findings. They may block again once new papers show that they are
right often enough.

This is what the rule does to the findings recorded in the six rounds. The checker was not run again:

| | As recorded | With this rule | With this rule, each round judged by the other five |
|---|---|---|---|
| 323 mistakes: raised an error | 188 | 65 | 65 |
| only a warning | 41 | 164 | 164 |
| nothing | 94 | 94 | 94 |
| 55 correct plans: wrongly blocked | 26 | 1 | 5 |
| false errors | 44 | 2 | 9 |
| false warnings | 137 | 179 | 172 |

The last column is fairer, because there a round has no say in what may block it. The mix matters too: the
rounds hold six mistakes for every correct plan. In a draft with few mistakes, a larger share of what is
flagged will be wrong.

## The rounds as first recorded

In every round the checker was committed first and the papers were scored once. Only then did they move into
`development/`, where they could influence the checker. A recorded round is never edited.

| Round | Checker commit | Mistakes | Raised an error | Only a warning | Nothing | False errors |
|---|---|---|---|---|---|---|
| 1 | `e03368c` | 47 | 30 | 1 | 16 | 7 on 8 correct plans |
| 2 | `875a8ee` | 51 | 34 | 3 | 14 | 5 on 8 |
| 3 | `86cb68a` | 51 | 42 | 3 | 6 | 5 on 8 |
| 4 | `e0ab1b5` | 52 | 35 | 7 | 10 | 9 on 8 |
| 5 | `74aebad` | 52 | 32 | 4 | 16 | 9 on 8 |
| 6, written without access to the checker | `d219bb4` | 70 | 15 | 23 | 32 | 9 on 15 |

Round 6 used the rule for what blocks, the rounds before it did not. On the papers of round 6, the version
without the rule (`a1fa9ad`) flags the same 38 mistakes, 34 of them as errors, and wrongly blocks 10 of the
15 correct plans.

On all 29 development papers, the present version raises an error for 91 of 374 mistakes, a warning for 231,
and nothing for 52, with no false error and 105 false warnings on 65 correct plans. Before the reading
faults were fixed there were 2 false errors and 132 false warnings. The checker was tuned on these papers,
so these figures flatter it.

Adding more wording rules is unlikely to help much. A second model that reads for meaning might:
`scripts/measure_second_reader.py` measures that, and nothing uses such a reader until it has been run.

Every record is in [`docs/results/draft-checker`](../../docs/results/draft-checker).

## Adding a case

Copy a file in `development/`. `requirements` need an exact quote from `source`. Every entry in
`defects` replaces text that occurs exactly once in a faithful draft, so a stale case fails loudly.
To measure instead of develop: commit the checker, put new papers in `holdout/`, run them once,
save the result with its commit, and only then look at what was missed.
A new round can change what blocks: add its number to `ROUNDS` in the script, run `--rounds`, and copy
the counts to `TRACK_RECORD` in `paper2bench/grounding.py`. A test fails while the two differ.
