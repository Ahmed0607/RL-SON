| method                 | outage_type   |   mean |   std |   n | statistic                           |
|:-----------------------|:--------------|-------:|------:|----:|:------------------------------------|
| no_action              | cell          | 38.91  | 5.454 |  27 | mean +/- std over layout x scenario |
| no_action              | site          | 34.355 | 5.09  |   9 | mean +/- std over layout x scenario |
| max_power              | cell          | 36.398 | 5.419 |  27 | mean +/- std over layout x scenario |
| max_power              | site          | 32.184 | 5.631 |   9 | mean +/- std over layout x scenario |
| greedy_tilt            | cell          | 30.481 | 5.967 |  27 | mean +/- std over layout x scenario |
| greedy_tilt            | site          | 29.63  | 6.022 |   9 | mean +/- std over layout x scenario |
| random_search_20       | cell          | 23.201 | 6.124 |  27 | mean +/- std over layout x scenario |
| random_search_20       | site          | 24.904 | 7.315 |   9 | mean +/- std over layout x scenario |
| simulated_annealing_20 | cell          | 27.501 | 5.14  |  27 | mean +/- std over layout x scenario |
| simulated_annealing_20 | site          | 24.266 | 4.892 |   9 | mean +/- std over layout x scenario |
| ppo_v3_best5           | cell          | 18.995 | 0.506 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_last            | cell          | 20.928 | 0.739 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_best5           | site          | 22.171 | 0.523 |   5 | mean +/- std over 5 agent seeds     |
| ppo_v3_last            | site          | 23.269 | 0.774 |   5 | mean +/- std over 5 agent seeds     |
| hybrid_ppo_v3_sa_11    | cell          | 18.178 | 0.465 |   5 | mean +/- std over 5 agent seeds     |
| hybrid_ppo_v3_sa_11    | site          | 21.43  | 0.696 |   5 | mean +/- std over 5 agent seeds     |
