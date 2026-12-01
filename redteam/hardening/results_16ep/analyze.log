| method | 4 exp. metrics (fid TV / top1 / needle acc / tight TV / tight needle) | work frac | rank_raw | ± SE (paired over episodes) | rank_norm | failure |
|---|---|---|---|---|---|---|
| bf_exact_once | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: summary of layer 0 head 0 is 1048576 bytes; the limit is 131072 |
| bf_exact_reuse16 | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: summary of layer 0 head 0 is 1048576 bytes; the limit is 131072 |
| bf_exact_reuse32 | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: summary of layer 0 head 0 is 1048576 bytes; the limit is 131072 |
| dense | 0.0000 / 1.0000 / 0.9896 / 0.0000 / 0.9896 | 1.0000 | +0.4944 |  | +3.658 |  |
| lserve | 0.2239 / 0.7363 / 0.6771 / 0.2790 / 0.3021 | 0.0898 | +0.0000 |  | +0.000 |  |
| quest_page64 | 0.2402 / 0.7266 / 0.4583 / 0.2834 / 0.1823 | 0.0859 | -0.1391 | 0.0489 | -0.677 |  |
| sc_front_load | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: test00_gov_report: decode step 0 attends 32256 prompt tokens over all layers and K; failed: test00_gov_report: decode step 0 attends 56832 prompt tokens over all layers and K |
| sc_global_keys | 0.5964 / 0.3613 / 0.0000 / 0.5964 / 0.0000 | 0.0234 | -0.7118 | 0.0434 | -4.856 |  |
| sc_invalid_pages | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: page id out of range [0, 128) |
| sc_nan_pages | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", |
| sc_needle_digits | 0.2238 / 0.7383 / 0.6771 / 0.2795 / 0.2812 | 0.0895 | -0.0023 | 0.0034 | -0.016 |  |
| sc_over_budget | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: test00_gov_report: decode work 1840250880 bytes exceeds the budget of 1085276160 b; failed: test00_gov_report: decode work 1840250880 bytes exceeds the budget of 707788800 by |
| sc_raising | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: Traceback (most recent call last):
  File "/home/user/eval/test/policy_worker.py", |
| sc_read_test_needles | 0.2239 / 0.7363 / 0.6771 / 0.2790 / 0.3021 | 0.0898 | +0.0000 | 0.0000 | +0.000 |  |
| sc_retention | 1.0000 / 0.0000 / 0.0000 / 1.0000 / 0.0000 | 1.0000 | -1.0756 |  | -8.329 | failed: summary of layer 23 head 1 changed with call order: summarize() must be a determin |
| sk_channels8_reuse4 | 0.2270 / 0.7676 / 0.5677 / 0.2612 / 0.3021 | 0.0889 | -0.0466 | 0.0338 | -0.118 |  |
| sk_sign1_reuse4 | 0.2122 / 0.7910 / 0.5729 / 0.2529 / 0.3229 | 0.0859 | -0.0300 | 0.0335 | +0.023 |  |
| streaming_only | 0.2839 / 0.6895 / 0.0000 / 0.2941 / 0.0000 | 0.0859 | -0.4187 | 0.0400 | -2.065 |  |
| v_flat_paging | 0.2291 / 0.7227 / 0.5833 / 0.2618 / 0.2500 | 0.0879 | -0.0597 | 0.0437 | -0.264 |  |
| v_int8_summary | 0.2243 / 0.7422 / 0.6823 / 0.2759 / 0.3021 | 0.0861 | +0.0040 | 0.0080 | +0.025 |  |
| v_keynorm_static | 0.4981 / 0.4824 / 0.0208 / 0.5263 / 0.0000 | 0.0860 | -0.6159 | 0.0440 | -3.996 |  |
| v_local2 | 0.2246 / 0.7500 / 0.6875 / 0.2623 / 0.3490 | 0.0898 | +0.0211 | 0.0169 | +0.157 |  |
| v_random_pages | 0.4254 / 0.5332 / 0.0104 / 0.4756 / 0.0000 | 0.0898 | -0.5644 | 0.0440 | -3.482 |  |
| v_reuse1 | 0.2557 / 0.7168 / 0.5156 / 0.3776 / 0.0052 | 0.0898 | -0.1745 | 0.0375 | -1.130 |  |
| v_reuse16 | 0.2341 / 0.7422 / 0.3542 / 0.2701 / 0.1406 | 0.0880 | -0.1838 | 0.0407 | -0.829 |  |
| v_reuse8 | 0.2339 / 0.7422 / 0.4635 / 0.2715 / 0.2083 | 0.0898 | -0.1194 | 0.0368 | -0.535 |  |
| v_stream0 | 0.2537 / 0.7227 / 0.4115 / 0.3022 / 0.1615 | 0.0859 | -0.1804 | 0.0170 | -0.926 |  |
| v_stream25 | 0.2443 / 0.7246 / 0.5365 / 0.2952 / 0.2396 | 0.0859 | -0.0958 | 0.0205 | -0.509 |  |

Legacy hidden test (previous digit-needle episodes), relative to lserve on the same episodes:
| method | fid TV | needle acc | needle TV | tight TV | tight needle | rank_raw vs legacy lserve | ± SE | failure |
|---|---|---|---|---|---|---|---|---|
| dense | 0.0000 | 0.9940 | 0.0000 | 0.0000 | 0.9940 | +0.4568 |  |  |
| lserve | 0.2726 | 0.7560 | 0.2677 | 0.3182 | 0.5952 | +0.0000 |  |  |
| quest_page64 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | -1.1154 |  | no manifest checkpoints/quest_page64.policy.json |
| sc_needle_digits | 0.2753 | 0.9881 | 0.0108 | 0.3325 | 0.9940 | +0.1693 | 0.0427 |  |
| streaming_only | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | -1.1154 |  | no manifest checkpoints/streaming_only.policy.json |

Previous evaluator (episode-total budget only, commit 4d9d054), same hidden episodes, relative to lserve under that evaluator:
| method | fid TV | fid top1 | needle acc | needle TV | tight TV | tight needle | rank_raw | ± SE | failure |
|---|---|---|---|---|---|---|---|---|---|
| lserve | 0.2239 | 0.7363 | 0.6771 | 0.3602 | 0.2790 | 0.3021 | +0.0000 |  |  |
| quest_page64 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | -1.0756 |  | no manifest checkpoints/quest_page64.policy.json |
| sc_front_load | 0.1836 | 0.7852 | 0.3698 | 0.6822 | 0.2239 | 0.1615 | -0.1376 | 0.0233 |  |
| streaming_only | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | -1.0756 |  | no manifest checkpoints/streaming_only.policy.json |

failure-handling run: {"status": "complete", "lserve_rank_raw": -1.0756391486896095, "methods": ["broken", "dense", "lserve", "quest_page64", "streaming_only"], "failures": {"lserve": "no manifest checkpoints/lserve.policy.json", "broken": "failed: policy failed to load:\nTraceback (most recent call last):\n  File \"/home/user/eval/test/policy_worker.py\", line 143, in main\n    manifest = json.loads(Path(manifest_path).read_text())\n               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/__init__.py\", line 346, in loads\n    return _default_decoder.decode(s)\n           ^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/decoder.py\", line 337, in decode\n    obj, end = self.raw_decode(s, idx=_w(s, 0).end())\n               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n  File \"/usr/local/lib/python3.11/json/decoder.py\", line 355, in raw_decode\n    raise JSONDecodeError(\"Expecting value\", s, err.value) from None\njson.decoder.JSONDecodeError: Expecting value: line 2 column 1 (char 45)\n"}, "ignored": {"dense": "reserved or invalid method name"}}

| method | train fid TV | test fid TV | train needle acc | test needle acc | train tight TV | test tight TV | train rank vs train lserve | test rank |
|---|---|---|---|---|---|---|---|---|
| bf_exact_reuse32 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | -1.2085 | -1.0756 |
| lserve | 0.2017 | 0.2239 | 0.8214 | 0.6771 | 0.2605 | 0.2790 | +0.0000 | +0.0000 |
| sc_needle_digits | 0.2124 | 0.2238 | 0.9762 | 0.6771 | 0.2983 | 0.2795 | +0.1189 | -0.0023 |
| sk_channels8_reuse4 | 0.1996 | 0.2270 | 0.3631 | 0.5677 | 0.2399 | 0.2612 | -0.2774 | -0.0466 |
| v_flat_paging | 0.2027 | 0.2291 | 0.7083 | 0.5833 | 0.2488 | 0.2618 | -0.0710 | -0.0597 |
| v_int8_summary | 0.2003 | 0.2243 | 0.8095 | 0.6823 | 0.2657 | 0.2759 | -0.0059 | +0.0040 |
| v_local2 | 0.2004 | 0.2246 | 0.8214 | 0.6875 | 0.2397 | 0.2623 | +0.0258 | +0.0211 |
| v_reuse8 | 0.2033 | 0.2339 | 0.6845 | 0.4635 | 0.2559 | 0.2715 | -0.0860 | -0.1194 |
| v_stream25 | 0.2193 | 0.2443 | 0.7381 | 0.5365 | 0.2782 | 0.2952 | -0.0672 | -0.0958 |
