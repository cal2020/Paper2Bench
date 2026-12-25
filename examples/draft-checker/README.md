# Papers for measuring the draft checker

Thirty-three short papers written for this repository, each with a list of its requirements, two or
more correct experiment plans, and mistakes to plant in them. Everything here is synthetic. The first
24 papers were written together with the checker. The last nine were written separately, without access
to it. The results say nothing about a real model or about published papers.

```bash
python scripts/measure_draft_checker.py examples/draft-checker/development --verbose
```

## How far to trust the checker

**The best estimate comes from rounds 6 and 7**: nine papers written without access to the checker, each
scored once by the version of that moment.

| Rounds 6 and 7 | Raised an error | Only a warning | Nothing |
|---|---|---|---|
| 57 wrong numbers, names and references, leaked results, missing steps | 21 | 14 | 22 |
| 69 changes of wording: a reversed meaning, another method, another metric | 0 | 27 | 42 |
| 27 correct plans | 9 wrongly blocked | 15 | 3 |

**It noticed about half of the mistakes**: 38 of 70 in round 6 and 24 of 56 in round 7. The correct plans
drew 14 false errors and 164 false warnings.

**The earlier rounds looked better because their papers were written together with the checker.** In rounds 1
to 5 it flagged 191 of 253 mistakes. Those papers and plans use words that the checker was written for.
Do not use them to judge how it does on a new paper.

- **An error** blocks the draft. Fix it first.
- **A warning** means that this kind of finding has been wrong too often, or has come up too rarely, to
  block. Compare the draft with the paper and decide. The report says how often the same kind was right.
- **No finding** does not mean that the draft is right. In these two rounds, 64 of 126 mistakes raised nothing.

After each round the checker was corrected, and **the present version has not been tried on new papers**.

- After round 6 it counted in the rule below, and the faults in reading behind most of its wrong blocks were
  fixed: the checker had read "a hundred and four" as 100 and 4, had not matched "120 kops/s" with 120,000
  operations per second or "50% reads" with "half of them are reads", had read "a part per million" as a
  million, and had taken the word "Benchmark" for the name of a dataset.
- After round 7 only the counts of the rule changed. A dropped "only" no longer blocks: it had caused 4 of
  the 5 false errors.

The present version blocks 1 of the 27 correct plans. That flatters it, because it was corrected with them.

## What blocks a draft

**A kind of finding may block only if, on papers the checker had never seen, it was right at least nine
times out of ten, and right on at least three of them.** The same rule holds for every kind. The counts
come from the seven rounds, as recorded before any fix:

```bash
python scripts/measure_draft_checker.py --rounds
```

| The draft... | Right | Wrong | Blocks |
|---|---|---|---|
| gives away a result to the tested agent | 40 | 0 | yes |
| gives a setting another value | 29 | 3 | yes |
| gives a number in another unit | 7 | 0 | yes |
| cites a table or figure that does not exist | 6 | 0 | yes |
| evaluates with another metric | 4 | 0 | yes |
| turns a minimum into a maximum | 14 | 4 | no |
| states a number that is nowhere in the paper | 42 | 14 | no |
| says the opposite, such as "after" for "before" | 31 | 13 | no |
| reflects a requirement without one of its numbers or key terms | 92 | 42 | no |
| lists a dataset, model or baseline the paper never names | 6 | 3 | no |
| does something the paper rules out | 23 | 18 | no |
| drops an "only" | 4 | 4 | no |
| does not reflect a requirement at all | 10 | 13 | no |
| words a requirement differently | 21 | 47 | no |

The [full table](../../docs/results/draft-checker/track-record.json) has ten more kinds, all of them
warnings. Some kinds never came up in a round, such as steps in another order or a citation tag on the
wrong line. Nothing is known about those, so they warn too.

Three kinds used to block. A number that is nowhere in the paper and a listed name stopped after round 6. The
reading faults above caused most of their wrong findings there, but in round 7 such a number was wrong 8 times
out of 10. A dropped "only" stopped after round 7: it had been right 4 times out of 4, and was then wrong 4
times out of 4. **That is the weak spot of this rule: a kind that rarely comes up can pass by luck.**
"Evaluates with another metric" still rests on 4 findings.

This is what the rule does to the findings recorded in the seven rounds. The checker was not run again:

| | As recorded | With this rule | With this rule, each round judged by the other six |
|---|---|---|---|
| 379 mistakes: raised an error | 194 | 67 | 46 |
| only a warning | 59 | 186 | 207 |
| nothing | 126 | 126 | 126 |
| 67 correct plans: wrongly blocked | 30 | 2 | 8 |
| false errors | 49 | 3 | 10 |
| false warnings | 221 | 267 | 260 |

The last column is fairer, because there a round has no say in what may block it. The mix matters too: the
rounds hold more than five mistakes for every correct plan. In a draft with few mistakes, a larger share of
what is flagged will be wrong.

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
| 7, written without access to the checker | `0306e69` | 56 | 6 | 18 | 32 | 5 on 12 |

Rounds 6 and 7 used the rule for what blocks, the rounds before them did not. The version without the rule
(`a1fa9ad`) notices as much on these nine papers, 63 of the 126 mistakes, 52 of them as errors. But it wrongly
blocks 20 of the 27 correct plans instead of 9.

On all 33 development papers, the present version raises an error for 92 of 430 mistakes, a warning for 254,
and nothing for 84, with 1 false error and 193 false warnings on 77 correct plans. The checker was corrected
with these papers, so these figures flatter it.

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
