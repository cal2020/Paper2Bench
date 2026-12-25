// What the draft check said about one invented paper, recorded for the site.
// Written by scripts/build_checker_demo.py. Do not edit by hand.
window.P2B_CHECKER_DEMO = {
 "schema_version": 1,
 "synthetic": true,
 "case": "examples/draft-checker/development/cache-policy.yaml",
 "protocol": "draft-grounding/v1",
 "paper": {
  "title": "Think Before You Cache: Admission Filters for Small Caches",
  "pages": [
   {
    "page": 1,
    "text": "Think Before You Cache: Admission Filters for Small Caches\n\nABSTRACT\nSmall caches waste space on objects that are requested once. We add an admission filter.\n\n1 DESIGN\nFilterCache keeps a count-min sketch of recent requests. A new object enters the cache only if its\nestimated count exceeds that of the object it would evict. The sketch uses 4 hash functions and\nis halved after every 10 million requests. Eviction itself follows least recently used (LRU) order.\n\n2 WORKLOADS\nWe replay two production traces, W1 with 58 million requests and W2 with 112 million requests, and\na synthetic trace whose keys follow a Zipf distribution with skew 0.9. The first 20% of each trace\nwarms the cache and is not measured.\n"
   },
   {
    "page": 2,
    "text": "3 SETUP\nThe cache holds 1% of the distinct objects unless stated otherwise. Experiments run on a server with\n32 cores and 128 GB of memory. We compare against plain LRU, FIFO and ARC. Every configuration\nis run 5 times and we report the median.\n\n4 METRICS\nHit rate is the fraction of requests served from the cache. We also measure throughput in requests\nper second and the 99th percentile latency in microseconds.\n\n5 RESULTS\nFilterCache raises the hit rate on W1 from 41.7% to 49.3% compared with LRU (Figure 4). Throughput\ndrops by 3%. Table 2 lists all traces and Table 1 the server. Figures 1 to 3 describe the design.\n"
   }
  ]
 },
 "requirements": 12,
 "choices": [
  {
   "id": "correct",
   "label": "The correct plan",
   "kind": null,
   "outcome": "clean",
   "line": {
    "artifact": "plan",
    "number": 4,
    "text": "   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.",
    "marks": [
     [
      34,
      35
     ],
     [
      83,
      93
     ]
    ],
    "correct": null
   },
   "paper": {
    "page": 1,
    "start": 326,
    "end": 405,
    "quote": "The sketch uses 4 hash functions and\nis halved after every 10 million requests.",
    "marks": [
     [
      16,
      17
     ],
     [
      59,
      69
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 0,
    "warnings": 0,
    "statements_supported": 13,
    "critical_requirements": 10,
    "critical_requirements_reflected": 10
   },
   "findings": [],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "wrong-hashes",
   "label": "8 hash functions instead of 4",
   "kind": "facts",
   "outcome": "error",
   "line": {
    "artifact": "plan",
    "number": 4,
    "text": "   - Keep a count-min sketch with 8 hash functions. Halve all counters after every 10 million requests.",
    "marks": [
     [
      34,
      35
     ]
    ],
    "correct": {
     "text": "   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.",
     "marks": [
      [
       34,
       35
      ]
     ]
    }
   },
   "paper": {
    "page": 1,
    "start": 326,
    "end": 405,
    "quote": "The sketch uses 4 hash functions and\nis halved after every 10 million requests.",
    "marks": [
     [
      16,
      17
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 1,
    "warnings": 1,
    "statements_supported": 12,
    "critical_requirements": 10,
    "critical_requirements_reflected": 9
   },
   "findings": [
    {
     "id": "F1",
     "severity": "error",
     "code": "conflicting_value",
     "message": "The paper gives 4 for this setting, not 8.",
     "artifact": "plan",
     "location": "line 4",
     "line": 4,
     "text": "- Keep a count-min sketch with 8 hash functions.",
     "requirement": null,
     "evidence": [
      {
       "page": 1,
       "start": 326,
       "end": 405,
       "quote": "The sketch uses 4 hash functions and\nis halved after every 10 million requests."
      }
     ]
    },
    {
     "id": "F2",
     "severity": "warning",
     "code": "incomplete_requirement",
     "message": "The draft only partly reflects REQ-2: The count-min sketch uses 4 hash functions and is halved after every 10 million requests. It is missing 4.",
     "artifact": "plan",
     "location": "line 4",
     "line": 4,
     "text": "- Keep a count-min sketch with 8 hash functions.",
     "requirement": "REQ-2",
     "evidence": [
      {
       "page": 1,
       "start": 326,
       "end": 405,
       "quote": "The sketch uses 4 hash functions and\nis halved after every 10 million requests."
      }
     ]
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 8 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "invented-baseline",
   "label": "A baseline the paper never names",
   "kind": "facts",
   "outcome": "warning",
   "line": {
    "artifact": "instruction",
    "number": 13,
    "text": "- Baseline for comparison: TinyLFU",
    "marks": [
     [
      27,
      34
     ]
    ],
    "correct": null
   },
   "paper": {
    "page": 2,
    "start": 140,
    "end": 183,
    "quote": "We compare against plain LRU, FIFO and ARC.",
    "marks": [
     [
      19,
      42
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 0,
    "warnings": 1,
    "statements_supported": 13,
    "critical_requirements": 10,
    "critical_requirements_reflected": 10
   },
   "findings": [
    {
     "id": "F1",
     "severity": "warning",
     "code": "unsupported_name",
     "message": "The paper does not mention TinyLFU.",
     "artifact": "config",
     "location": "baselines[3]",
     "line": null,
     "text": "TinyLFU",
     "requirement": null,
     "evidence": []
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n- Baseline for comparison: TinyLFU\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "missing-baseline",
   "label": "Two baselines left out",
   "kind": "facts",
   "outcome": "warning",
   "line": {
    "artifact": "plan",
    "number": 14,
    "text": "   - Baseline: plain LRU.",
    "marks": [
     [
      24,
      24
     ]
    ],
    "correct": {
     "text": "   - Baselines: plain LRU, FIFO, ARC.",
     "marks": [
      [
       25,
       36
      ]
     ]
    }
   },
   "paper": {
    "page": 2,
    "start": 140,
    "end": 183,
    "quote": "We compare against plain LRU, FIFO and ARC.",
    "marks": [
     [
      30,
      42
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 0,
    "warnings": 1,
    "statements_supported": 11,
    "critical_requirements": 10,
    "critical_requirements_reflected": 9
   },
   "findings": [
    {
     "id": "F1",
     "severity": "warning",
     "code": "incomplete_requirement",
     "message": "The draft only partly reflects REQ-8: Compare against plain LRU, FIFO and ARC. It is missing ARC, FIFO.",
     "artifact": "plan",
     "location": "line 14",
     "line": 14,
     "text": "- Baseline: plain LRU.",
     "requirement": "REQ-8",
     "evidence": [
      {
       "page": 2,
       "start": 140,
       "end": 183,
       "quote": "We compare against plain LRU, FIFO and ARC."
      }
     ]
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baseline: plain LRU.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "leaked-hit-rate",
   "label": "The paper’s result given away",
   "kind": "facts",
   "outcome": "error",
   "line": {
    "artifact": "instruction",
    "number": 6,
    "text": "- FilterCache: A small cache with an admission filter that raises the hit rate on W1 from 41.7% to 49.3%.",
    "marks": [
     [
      59,
      104
     ]
    ],
    "correct": {
     "text": "- FilterCache: A small cache with an admission filter that estimates how often objects are requested.",
     "marks": [
      [
       59,
       100
      ]
     ]
    }
   },
   "paper": {
    "page": 2,
    "start": 426,
    "end": 483,
    "quote": "FilterCache raises the hit rate on W1 from 41.7% to 49.3%",
    "marks": [
     [
      12,
      57
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 1,
    "warnings": 0,
    "statements_supported": 15,
    "critical_requirements": 10,
    "critical_requirements_reflected": 10
   },
   "findings": [
    {
     "id": "F1",
     "severity": "error",
     "code": "result_leak",
     "message": "Text the tested agent can read gives away a result: FilterCache raises the hit rate on W1 from 41.7% to 49.3%.",
     "artifact": "instruction",
     "location": "line 6",
     "line": null,
     "text": "- FilterCache: A small cache with an admission filter that raises the hit rate on W1 from 41.7% to 49.3%.",
     "requirement": "REQ-12",
     "evidence": [
      {
       "page": 2,
       "start": 426,
       "end": 483,
       "quote": "FilterCache raises the hit rate on W1 from 41.7% to 49.3%"
      }
     ]
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that raises the hit rate on W1 from 41.7% to 49.3%.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "inverted-admission",
   "label": "Admits when the count is lower",
   "kind": "wording",
   "outcome": "warning",
   "line": {
    "artifact": "plan",
    "number": 5,
    "text": "   - Admit a new object only if its estimated count is lower than the estimated count of the object it would evict.",
    "marks": [
     [
      55,
      60
     ]
    ],
    "correct": {
     "text": "   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.",
     "marks": [
      [
       55,
       61
      ]
     ]
    }
   },
   "paper": {
    "page": 1,
    "start": 225,
    "end": 325,
    "quote": "A new object enters the cache only if its\nestimated count exceeds that of the object it would evict.",
    "marks": [
     [
      58,
      65
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 0,
    "warnings": 1,
    "statements_supported": 13,
    "critical_requirements": 10,
    "critical_requirements_reflected": 9
   },
   "findings": [
    {
     "id": "F1",
     "severity": "warning",
     "code": "reversed_meaning",
     "message": "The paper says \"exceeds\"; the draft says \"lower than\". REQ-1: Admit a new object only if its estimated count exceeds that of the object it would evict.",
     "artifact": "plan",
     "location": "line 5",
     "line": 5,
     "text": "- Admit a new object only if its estimated count is lower than the estimated count of the object it would evict.",
     "requirement": "REQ-1",
     "evidence": [
      {
       "page": 1,
       "start": 225,
       "end": 325,
       "quote": "A new object enters the cache only if its\nestimated count exceeds that of the object it would evict."
      }
     ]
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is lower than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "latency-unit",
   "label": "Milliseconds, not microseconds",
   "kind": "wording",
   "outcome": "warning",
   "line": {
    "artifact": "plan",
    "number": 22,
    "text": "- 99th percentile latency in milliseconds.",
    "marks": [
     [
      29,
      41
     ]
    ],
    "correct": {
     "text": "- 99th percentile latency in microseconds.",
     "marks": [
      [
       29,
       41
      ]
     ]
    }
   },
   "paper": {
    "page": 2,
    "start": 370,
    "end": 413,
    "quote": "the 99th percentile latency in microseconds",
    "marks": [
     [
      31,
      43
     ]
    ]
   },
   "covered_by": null,
   "summary": {
    "errors": 0,
    "warnings": 1,
    "statements_supported": 13,
    "critical_requirements": 10,
    "critical_requirements_reflected": 10
   },
   "findings": [
    {
     "id": "F1",
     "severity": "warning",
     "code": "reversed_meaning",
     "message": "The paper uses µs; the draft uses ms. REQ-11: Measure 99th percentile latency in microseconds.",
     "artifact": "plan",
     "location": "line 22",
     "line": 22,
     "text": "- 99th percentile latency in milliseconds.",
     "requirement": "REQ-11",
     "evidence": [
      {
       "page": 2,
       "start": 370,
       "end": 413,
       "quote": "the 99th percentile latency in microseconds"
      }
     ]
    }
   ],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict in least-recently-used order.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in milliseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  },
  {
   "id": "lfu-eviction",
   "label": "Frequently, not recently used",
   "kind": "wording",
   "outcome": "missed",
   "line": {
    "artifact": "plan",
    "number": 6,
    "text": "   - Evict the least frequently used object.",
    "marks": [
     [
      11,
      43
     ]
    ],
    "correct": {
     "text": "   - Evict in least-recently-used order.",
     "marks": [
      [
       11,
       39
      ]
     ]
    }
   },
   "paper": {
    "page": 1,
    "start": 406,
    "end": 462,
    "quote": "Eviction itself follows least recently used (LRU) order.",
    "marks": [
     [
      24,
      43
     ]
    ]
   },
   "covered_by": {
    "requirement": "REQ-3",
    "artifact": "config",
    "location": "proposed_method.key_components[2]",
    "text": "LRU eviction"
   },
   "summary": {
    "errors": 0,
    "warnings": 0,
    "statements_supported": 13,
    "critical_requirements": 10,
    "critical_requirements_reflected": 10
   },
   "findings": [],
   "draft": {
    "plan": "## Experimental Design\n\n1. **Implement FilterCache**\n   - Keep a count-min sketch with 4 hash functions. Halve all counters after every 10 million requests.\n   - Admit a new object only if its estimated count is higher than the estimated count of the object it would evict.\n   - Evict the least frequently used object.\n\n2. **Workloads**\n   - Replay W1 (58 million requests) and W2 (112 million requests).\n   - Generate a synthetic trace with Zipf-distributed keys, skew 0.9.\n   - Use the first 20% of every trace only to warm the cache; do not measure it.\n\n3. **Comparison**\n   - Baselines: plain LRU, FIFO, ARC.\n   - Cache size: 1% of the distinct objects.\n   - 5 runs per configuration; report the median.\n   - **Correspondence**: Figure 4, Table 2.\n\n## Evaluation Details\n- Hit rate: the fraction of requests served from the cache.\n- Throughput in requests per second.\n- 99th percentile latency in microseconds.\n",
    "instruction": "You are a research agent. Conduct research about the question: \"Does an admission filter improve the hit rate of a small key-value cache under skewed load?\"\n\nYour central task is to **implement a proposed method from scratch** and evaluate whether it answers the research question. Do NOT import a library that bundles the paper's exact code; the benchmark value comes from your own implementation.\n\nProposed method to implement:\n- FilterCache: A small cache with an admission filter that estimates how often objects are requested.\n  - Component: Count-min sketch of recent requests\n  - Component: Admission test against the eviction candidate\n  - Component: LRU eviction\n- Baseline for comparison: LRU\n- Baseline for comparison: FIFO\n- Baseline for comparison: ARC\n\nDatasets for training and evaluation:\n- Zipf trace: Requests whose keys follow a skewed Zipf distribution.  [generate programmatically]\n\nExperimental constraints:\n- Do NOT use web search\n- Run FULL end-to-end experiments\n- Computational budget: 1000 training runs / evaluations total\n\nDeliverables:\n1. A working implementation of the proposed method in Python.\n2. Training and evaluation runs on the specified datasets.\n3. Quantitative results (metrics of your choice, justified against the research question).\n4. A written conclusion tying the results back to the research question.\n\nDesign your own experimental protocol, metrics, and baselines. Run end-to-end experiments and report results honestly.\n"
   }
  }
 ],
 "measured": {
  "independent": true,
  "current": false,
  "rounds": [
   7
  ],
  "papers": 4,
  "planted": 56,
  "facts": {
   "planted": 31,
   "error": 6,
   "warning": 9,
   "missed": 16
  },
  "wording": {
   "planted": 25,
   "error": 0,
   "warning": 9,
   "missed": 16
  },
  "correct_plans": {
   "plain": {
    "plans": 4,
    "blocked": 1,
    "false_errors": 1,
    "warned": 3
   },
   "loose": {
    "plans": 8,
    "blocked": 3,
    "false_errors": 4,
    "warned": 7
   }
  },
  "earlier": [
   {
    "rounds": [
     6
    ],
    "papers": 5,
    "planted": 70,
    "facts": {
     "planted": 26,
     "error": 15,
     "warning": 5,
     "missed": 6
    },
    "wording": {
     "planted": 44,
     "error": 0,
     "warning": 18,
     "missed": 26
    },
    "correct_plans": {
     "plain": {
      "plans": 5,
      "blocked": 1,
      "false_errors": 1,
      "warned": 4
     },
     "loose": {
      "plans": 10,
      "blocked": 4,
      "false_errors": 8,
      "warned": 10
     }
    }
   }
  ],
  "others": {
   "rounds": [
    1,
    2,
    3,
    4,
    5
   ],
   "papers": 20,
   "planted": 253,
   "facts": {
    "planted": 99,
    "error": 94,
    "warning": 1,
    "missed": 4
   },
   "wording": {
    "planted": 154,
    "error": 79,
    "warning": 17,
    "missed": 58
   },
   "correct_plans": {
    "plain": {
     "plans": 20,
     "blocked": 5,
     "false_errors": 7,
     "warned": 7
    },
    "loose": {
     "plans": 20,
     "blocked": 16,
     "false_errors": 28,
     "warned": 17
    }
   },
   "missed_fewer": true
  }
 }
};
