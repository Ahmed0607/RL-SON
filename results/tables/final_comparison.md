| method                   | outage_type   |   mean |   std |   n | statistic                           |
|:-------------------------|:--------------|-------:|------:|----:|:------------------------------------|
| no_action                | cell          | 35.622 | 7.148 |  27 | mean +/- std over layout x scenario |
| no_action                | site          | 35.22  | 6.691 |   9 | mean +/- std over layout x scenario |
| max_power                | cell          | 34.633 | 7.55  |  27 | mean +/- std over layout x scenario |
| max_power                | site          | 33.808 | 6.503 |   9 | mean +/- std over layout x scenario |
| greedy_tilt              | cell          | 28.083 | 6.728 |  27 | mean +/- std over layout x scenario |
| greedy_tilt              | site          | 29.988 | 5.453 |   9 | mean +/- std over layout x scenario |
| random_search_2000       | cell          | 14.566 | 2.224 |  27 | mean +/- std over layout x scenario |
| random_search_2000       | site          | 18.593 | 6.419 |   9 | mean +/- std over layout x scenario |
| simulated_annealing_2000 | cell          |  8.265 | 2.339 |  27 | mean +/- std over layout x scenario |
| simulated_annealing_2000 | site          | 15.285 | 7.653 |   9 | mean +/- std over layout x scenario |
| ppo_v3_best5             | cell          | 17.023 | 0.999 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_last              | cell          | 19.224 | 0.506 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_best5             | site          | 21.681 | 0.956 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_last              | site          | 23.834 | 0.296 |   5 | mean +/- std over 5 agent seeds     |
| hybrid_ppo_v3_sa_206     | cell          |  9.659 | 0.526 |   5 | mean +/- std over 5 agent seeds     |
| hybrid_ppo_v3_sa_206     | site          | 15.388 | 0.347 |   5 | mean +/- std over 5 agent seeds     |
