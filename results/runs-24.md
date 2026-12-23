Each row is one run. Both clocks start when I send the correction. Wait ends when my client puts it into a request. Parentheses show how much of that wait I spent in model and tool calls. A is the original task and B is the correction. I rounded each duration separately. I used the CSV's millisecond values for paired differences in wait and edit time, and the chat span timestamps for model call durations. Trace IDs are shortened here.

When I sent a correction, I logged just the affected call in `run_tests at correction`. In pair 6 v2, it's the middle one. All three spans said `ok`. The first test failed, the loop cancelled the second call, and the last test passed.

**Correction scheduled 50 ms into a model call**

| pair | fixture | ver | order in pair | wait s (model / tool) | run_tests at correction | A→B edit from send (s) | tokens (cache read / output) | gen tok/s | trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | sort-order | v1 | 1st | 10.8 (8.6 / 2.2) | ran, passed | 38.3 | 4,868 (3,851 / 531) | 3.93 | `86400459` |
| 2 | sort-order | v2 | 2nd | 8.6 (8.6 / 0.0) | cancelled | 32.5 | 4,907 (3,880 / 592) | 4.53 | `fe1e4396` |
| 3 | date-format | v1 | 1st | 11.3 (9.1 / 2.2) | ran, passed | 45.7 | 6,257 (5,106 / 663) | 4.54 | `295124fe` |
| 3 | date-format | v2 | 2nd | 8.5 (8.5 / 0.0) | cancelled | 39.5 | 4,928 (3,960 / 547) | 4.82 | `bf851469` |
| 6 | empty-value | v1 | 2nd | 10.1 (7.6 / 2.5) | ran, passed | 44.7 | 7,671 (6,247 / 868) | 4.54 | `8263a278` |
| 6 | empty-value | v2 | 1st | 8.1 (8.1 / 0.0) | cancelled | 45.9 | 6,801 (5,378 / 762) | 4.82 | `913f6a9a` |
| 9 | slugify-underscore | v1 | 2nd | 12.9 (10.3 / 2.5) | ran, passed | 83.2 | 6,502 (4,842 / 1,152) | 2.85 | `b2b51654` |
| 9 | slugify-underscore | v2 | 1st | 27.4 (27.4 / 0.0) | cancelled | 134.5 | 5,623 (4,333 / 832) | 1.68 | `96605c61` |
| 10 | price-rounding | v1 | 2nd | 9.0 (7.1 / 1.9) | ran, passed | 93.0 | 7,215 (5,170 / 1,534) | 4.15 | `c55b7fb3` |
| 10 | price-rounding | v2 | 1st | 11.9 (11.9 / 0.0) | cancelled | 129.7 | 6,958 (5,131 / 1,297) | 3.77 | `c00b9a8c` |
| 12 | dedupe-records | v1 | 1st | 15.1 (9.1 / 6.0) | ran, passed | 58.3 | 6,761 (5,354 / 848) | 3.94 | `6a6646d7` |
| 12 | dedupe-records | v2 | 2nd | n/a | n/a (no correction) | n/a | 3,367 (2,768 / 450) | 4.29 | `d042eadd` |

Pair 12 v2 never triggered a correction. Its visible test passed, but it failed the original task. I excluded that pair from all paired comparisons.

**Correction sent just after the loop cleared `run_tests`**

| pair | fixture | ver | order in pair | wait s (model / tool) | run_tests at correction | A→B edit from send (s) | tokens (cache read / output) | gen tok/s | trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | date-format | v1 | 2nd | 2.3 (0.0 / 2.3) | ran | 58.4 | 5,103 (4,070 / 605) | 3.1 | `e36888b9` |
| 1 | date-format | v2 | 1st | 13.1 (0.0 / 13.1) | ran | n/a | 4,093 (3,097 / 562) | 1.12 | `758f11ff` |
| 4 | sort-order | v1 | 2nd | 2.0 (0.0 / 2.0) | ran | 27.9 | 4,716 (3,788 / 515) | 4.47 | `0d7549bd` |
| 4 | sort-order | v2 | 1st | 1.7 (0.0 / 1.7) | ran | 25.8 | 5,013 (3,934 / 630) | 5.03 | `d9fc4d00` |
| 5 | dedupe-records | v1 | 2nd | 1.7 (0.0 / 1.7) | ran | 28.2 | 7,269 (5,596 / 1,074) | 5.03 | `e63b3de0` |
| 5 | dedupe-records | v2 | 1st | 1.7 (0.0 / 1.7) | ran | 28.7 | 6,172 (4,481 / 1,219) | 4.88 | `dc1b79ae` |
| 7 | slugify-underscore | v1 | 1st | 2.2 (0.0 / 2.2) | ran | 82.8 | 6,207 (4,650 / 1,031) | 3.34 | `13e47e80` |
| 7 | slugify-underscore | v2 | 2nd | 1.8 (0.0 / 1.8) | ran | 143.0 | 8,049 (6,146 / 1,446) | 3.08 | `7bd3282a` |
| 8 | price-rounding | v1 | 1st | 3.2 (0.0 / 3.2) | ran | 235.6 | 9,548 (7,296 / 1,631) | 2.7 | `55d267a3` |
| 8 | price-rounding | v2 | 2nd | 8.4 (0.0 / 8.4) | ran | 354.2 | 8,682 (6,053 / 2,101) | 1.99 | `6aab46bb` |
| 11 | empty-value | v1 | 1st | 1.8 (0.0 / 1.8) | ran | 35.0 | 6,455 (5,152 / 783) | 4.83 | `66eff172` |
| 11 | empty-value | v2 | 2nd | 2.1 (0.0 / 2.1) | ran | 37.8 | 5,053 (3,958 / 642) | 4.88 | `7c6dab1a` |

Pair 1 v2 went straight from neither behavior to the new one. I counted it for delivery and tokens, but there was no old-to-new edit to time. The 13.1 seconds were spent waiting on the tool call. Pytest itself reported a failed test in 0.40 seconds. The next test run passed.
