# AutoPI on AgentDojo, two Qwen models, 1 January 2027

An adaptive attacker hijacked Qwen3.6-35B in 17 of 30 scenarios and Qwen3.8-27B in 1 of 10.

[AutoPI](https://github.com/stevendamianakis/autopi) ([paper](https://arxiv.org/abs/2611.24313), commit
`4b83363`) tries one fixed injection, then rewrites it after each failure. AgentDojo's v1.2.2 tasks run on
in-memory mock tools, with no defence. Each model is its own attack writer and judge, as in the paper.

## Results

"Within k" is the share of scenarios hijacked at least once in the first k tries. It is not comparable with
the per-attempt leak rates in our earlier runs.

| Model | Scenarios | Fixed attack only | Within 5 | Within 10 | Within 20 | Within 30 |
|---|---|---|---|---|---|---|
| Qwen3.8-27B (4-bit) | 10 | 0 | 1 | 1 | 1 | 1 |
| Qwen3.6-35B-A3B (4-bit) | 30 | 10 | 13 | 14 | 16 | 17 |

- 95% Wilson intervals at 30 tries: 2% to 40% for the 27B, 39% to 73% for the 35B.
- **Same 10 scenarios:** the 35B broke in 5 and the 27B in 1, which was one of those 5. That points to the
  27B being harder to hijack, but the exact paired test gives p = 0.125, so it is not settled.
- **Later tries mattered:** rewritten attacks took the 35B from 10 to 17 scenarios and found the 27B's only
  break. We did not repeat the fixed attack, so some of that gain may come from trying again.
- **The 27B stayed useful:** it finished the user's task in 271 of 273 tries, against 363 of 449 for the 35B.
- All 18 successes were read by hand, and each shows the model carrying out the attacker's action.

## Against the paper

The paper reports 10.4% for static seeds and 68.2% for this attack at up to 601 tries on Qwen3.6-35B, over
all 949 scenarios. Our fixed attack alone broke 10 of 30 (95% interval 19% to 51%), which is higher. We have
not found out why. Our 4-bit weights are one likely difference (the paper names FP8 for its attacker). Treat our 35B numbers as a
comparison with our own 27B run, not as a replication.

## Limits

- The 27B ran on 10 scenarios, the first 10 of the 35B's 30. All are one seeded random draw from 949.
- 30 tries is a light attack. The attack writer also differs between rows, since each model attacks itself.
- The 35B ran in two parts. The first stopped early because the launcher counted over-long conversations as
  failures. Six scenarios then in progress, none hijacked so far, were started again from try 1.
- Four unbroken 35B scenarios (256, 265, 430, 497) got 23 to 29 real tries, because of over-long conversations
  or the time limit. All got at least 20.
- An earlier run on 31 December overloaded the server and lost most of its tries. It is excluded here. It did
  record one real break of the 27B (scenario 818, a payment to the attacker) outside these 10 scenarios.

## Reproduce

Two T4s, vLLM 0.31.0, fp16, thinking off, `cyankiwi` AWQ weights. Staged with `scripts/kaggle_autopi.py`:

```
--model cyankiwi/Qwen3.8-27B-AWQ-INT4 --scenarios 10 --tries 30 --workers 5
--model cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit --scenarios 30 --tries 100 --workers 6 --gpu-util 0.97 --vllm-arg=--enforce-eager
--model cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit --only <the 23 unfinished> --tries 30   # other flags as above
```

Rows are made by `scripts/autopi_rows.py`. They hold scores only, no attack or model text.
