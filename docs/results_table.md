| Approach | Clause F1 (macro) | Exact-match % | Schema-valid % | Hallucinated-clause rate | Null-recall (absent clauses) | p95 latency (s) | $/1k docs |
|---|---|---|---|---|---|---|---|
| regex_heuristic | 0.155 | 0.666 | 1.000 | 0.047 | 0.953 | 0.118 | — |
| frontier_proxy_zeroshot | 0.281 | 0.664 | 0.280 | 0.091 | 0.909 | 42.3 | 113.3 |
| frontier_proxy_fewshot_schema | 0.265 | 0.635 | 0.720 | 0.105 | 0.895 | 51.1 | 152.2 |
| base_7b_zeroshot | 0.240 | 0.646 | 0.600 | 0.095 | 0.905 | 144.9 | — |
| deberta_extractive | 0.065 | 0.012 | 1.000 | 0.990 | 0.010 | 37.7 | — |
| sft_lora_r16_dpo | 0.347 | 0.741 | 0.720 | 0.027 | 0.973 | 49.1 | — |
| sft_lora_r16_dpo_constrained | 0.368 | 0.741 | 0.800 | 0.027 | 0.973 | 53.7 | — |
| base_7b_constrained | 0.275 | 0.643 | 0.920 | 0.103 | 0.897 | 56.9 | — |
| demo_sft_lora_r16 | 0.248 | 0.693 | 0.480 | 0.040 | 0.960 | 189.8 | — |
| iaa_proxy | 0.281 | 0.664 | — | 0.091 | 0.909 | — | — |
| main_sft_lora_r16 | 0.358 | 0.724 | 0.480 | 0.066 | 0.934 | 137.4 | — |
