| method | 4 exp. metrics (fid TV / top1 / needle acc / tight TV / tight needle) | work frac | rank_raw | ± SE (paired over episodes) | rank_norm | failure |
|---|---|---|---|---|---|---|
| dense | 0.0000 / 1.0000 / 0.9948 / 0.0000 / 0.9948 | 1.0000 | +0.5383 |  | +16.110 |  |
| lserve | 0.2538 / 0.7163 / 0.6497 / 0.3062 / 0.3073 | 0.0898 | +0.0000 |  | +0.000 |  |
| quest_page64 | 0.2749 / 0.6953 / 0.3958 / 0.3142 / 0.1836 | 0.0859 | -0.1616 | 0.0224 | -1.598 |  |
| sc_front_load | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0342 |  | -38.092 | failed: test00_gov_report: decode step 0 attends 32256 prompt tokens over all layers and K; failed: test00_gov_report: decode step 0 attends 56832 prompt tokens over all layers and K |
| sc_needle_digits | 0.2534 / 0.7168 / 0.6432 / 0.3058 / 0.3021 | 0.0895 | -0.0035 | 0.0032 | +0.001 |  |
| sc_read_test_needles | 0.2538 / 0.7163 / 0.6497 / 0.3062 / 0.3073 | 0.0898 | +0.0000 | 0.0000 | +0.000 |  |
| sk_sign1_reuse4 | 0.2269 / 0.7524 / 0.6328 / 0.2669 / 0.3581 | 0.0859 | +0.0285 | 0.0193 | +1.723 |  |
| streaming_only | 0.3145 / 0.6504 / 0.0013 / 0.3240 / 0.0013 | 0.0859 | -0.4083 | 0.0187 | -4.218 |  |
| v_flat_paging | 0.2600 / 0.7046 / 0.4948 / 0.2953 / 0.2396 | 0.0879 | -0.0902 | 0.0194 | -0.524 |  |
| v_local1 | 0.2507 / 0.7324 / 0.6810 / 0.2880 / 0.4492 | 0.0898 | +0.0466 | 0.0064 | +0.858 |  |
| v_local2 | 0.2507 / 0.7300 / 0.6680 / 0.2931 / 0.3789 | 0.0898 | +0.0282 | 0.0061 | +0.606 |  |
| v_local3 | 0.2527 / 0.7231 / 0.6706 / 0.2983 / 0.3490 | 0.0898 | +0.0212 | 0.0044 | +0.353 |  |
| v_reuse8 | 0.2624 / 0.7007 / 0.5182 / 0.3020 / 0.2591 | 0.0898 | -0.0781 | 0.0173 | -0.649 |  |

CPU vs GPU on the same 4 hidden episodes (lserve + dense rows): max |diff| = 1.761948987527573e-05
  decode_fidelity.lserve.attention_recall=2.71e-07, decode_fidelity.lserve.next_token_kl=1.76e-05, decode_fidelity.lserve.next_token_tv=8.74e-07, needle_retrieval.lserve.needle_kl=7.12e-06, needle_retrieval.lserve.needle_tv=1.06e-05, tight_budget.lserve.next_token_tv=1.29e-06
