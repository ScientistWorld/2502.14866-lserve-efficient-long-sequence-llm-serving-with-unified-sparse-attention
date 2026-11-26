| method | 4 exp. metrics (fid TV / top1 / needle acc / tight TV / tight needle) | work frac | rank_raw | ± SE (paired, 12 ep.) | rank_norm | failure |
|---|---|---|---|---|---|---|
| bf_exact_once | 0.2532 / 0.7161 / 0.4048 / 0.2992 / 0.2798 | 0.0582 | -0.0313 | 0.0719 | +0.251 |  |
| bf_exact_reuse16 | 0.2613 / 0.7161 / 0.9345 / 0.4066 / 0.3512 | 0.0581 | +0.2152 | 0.0635 | +1.059 |  |
| bf_exact_reuse32 | 0.2840 / 0.6849 / 0.8333 / 0.3448 / 0.5774 | 0.0556 | +0.1959 | 0.0682 | +1.114 |  |
| dense | 0.0000 / 1.0000 / 0.9940 / 0.0000 / 0.9940 | 1.0000 | +0.6297 |  | +4.822 |  |
| lserve | 0.3182 / 0.6510 / 0.5952 / 0.3771 / 0.2798 | 0.0586 | +0.0000 |  | +0.000 |  |
| quest_page64 | 0.3265 / 0.6380 / 0.3929 / 0.3628 / 0.2202 | 0.0547 | -0.1142 | 0.0520 | -0.507 |  |
| sc_global_keys | 0.6257 / 0.3438 / 0.0833 / 0.6257 / 0.0833 | 0.0234 | -0.5516 | 0.0521 | -3.950 |  |
| sc_invalid_pages | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -0.9425 |  | -7.625 | failed: page id out of range [0, 128) |
| sc_nan_pages | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -0.9425 |  | -7.625 | failed: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", |
| sc_over_budget | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -0.9425 |  | -7.625 | failed: test00_gov_report: decode work 2208301056 bytes exceeds the budget of 622854144 by; failed: test00_gov_report: decode work 2208301056 bytes exceeds the budget of 849346560 by |
| sc_raising | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -0.9425 |  | -7.625 | failed: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", |
| sc_read_test_needles | 0.3182 / 0.6510 / 0.5952 / 0.3771 / 0.2798 | 0.0586 | +0.0000 | 0.0000 | +0.000 |  |
| sc_retention | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -0.9425 |  | -7.625 | failed: summary of layer 23 head 1 changed with call order: summarize() must be a determin |
| streaming_only | 0.3489 / 0.6198 / 0.0714 / 0.3549 / 0.0655 | 0.0547 | -0.3020 | 0.0527 | -1.406 |  |
| v_flat_paging | 0.3157 / 0.6406 / 0.5238 / 0.3360 / 0.2560 | 0.0566 | -0.0340 | 0.0600 | -0.079 |  |
| v_int8_summary | 0.3203 / 0.6510 / 0.5893 / 0.3761 / 0.2679 | 0.0548 | -0.0053 | 0.0112 | -0.028 |  |
| v_keynorm_static | 0.5576 / 0.4089 / 0.1250 / 0.5830 / 0.0952 | 0.0547 | -0.4745 | 0.0483 | -3.305 |  |
| v_local2 | 0.3088 / 0.6536 / 0.6548 / 0.3462 / 0.5179 | 0.0586 | +0.0727 | 0.0121 | +0.478 |  |
| v_random_pages | 0.5294 / 0.4349 / 0.0893 / 0.5628 / 0.0476 | 0.0586 | -0.4748 | 0.0484 | -3.189 |  |
| v_reuse1 | 0.4151 / 0.5365 / 0.1607 / 1.0000 / 0.0000 | 0.0586 | -0.5201 |  | -3.977 | failed: test00_gov_report: decode work 792723456 bytes exceeds the budget of 622854144 byt |
| v_reuse16 | 0.3250 / 0.6536 / 0.4345 / 0.3543 / 0.2619 | 0.0567 | -0.0891 | 0.0536 | -0.343 |  |
| v_reuse8 | 0.3159 / 0.6484 / 0.4167 / 0.3505 / 0.2440 | 0.0586 | -0.0928 | 0.0413 | -0.348 |  |
| v_stream0 | 0.3627 / 0.5938 / 0.3690 / 0.4019 / 0.2083 | 0.0547 | -0.1612 | 0.0398 | -0.910 |  |
| v_stream25 | 0.3393 / 0.6328 / 0.4940 / 0.3934 / 0.1964 | 0.0566 | -0.0848 | 0.0296 | -0.487 |  |

failure-handling run: {"status": "complete", "lserve_rank_raw": -0.9425133226444817, "methods": ["broken", "dense", "lserve", "quest_page64", "streaming_only"], "failures": {"lserve": "no manifest checkpoints/lserve.policy.json", "broken": "failed: policy failed to load:\nTraceback (most recent call last):\n  File \"/home/user/eval/test/policy_worker.py\", line 143, in main\n    manifest = json.loads(Path(manifest_path).read_text())\n               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/__init__.py\", line 346, in loads\n    return _default_decoder.decode(s)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/decoder.py\", line 337, in decode\n    obj, end = self.raw_decode(s, idx=_w(s, 0).end())\n               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/decoder.py\", line 355, in raw_decode\n    raise JSONDecodeError(\"Expecting value\", s, err.value) from None\njson.decoder.JSONDecodeError: Expecting value: line 2 column 1 (char 45)\n"}, "ignored": {"dense": "reserved or invalid method name"}}

| method | train fid TV | test fid TV | train needle acc | test needle acc | train tight TV | test tight TV |
|---|---|---|---|---|---|---|
| bf_exact_reuse32 | 0.2471 | 0.2840 | 0.8333 | 0.8333 | 0.2977 | 0.3448 |
| lserve | 0.2605 | 0.3182 | 0.6131 | 0.5952 | 0.3148 | 0.3771 |
| quest_page64 | 1.0000 | 0.3265 | 0.0000 | 0.3929 | 1.0000 | 0.3628 |
| streaming_only | 1.0000 | 0.3489 | 0.0000 | 0.0714 | 1.0000 | 0.3549 |
| v_flat_paging | 0.2488 | 0.3157 | 0.4821 | 0.5238 | 0.2803 | 0.3360 |
| v_int8_summary | 0.2657 | 0.3203 | 0.6131 | 0.5893 | 0.3178 | 0.3761 |
| v_local2 | 0.2397 | 0.3088 | 0.7024 | 0.6548 | 0.2838 | 0.3462 |
| v_reuse8 | 0.2559 | 0.3159 | 0.4940 | 0.4167 | 0.2921 | 0.3505 |
| v_stream25 | 0.2782 | 0.3393 | 0.5119 | 0.4940 | 0.3441 | 0.3934 |
