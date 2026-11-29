<!-- Rendered from profiles.json; regenerate, do not edit. -->

```text
== qwen4b: 13 releases, 36 benchmarks, 200 splits
  offset    all     12 releases: reliability 0.25..0.67, cross-release 0.38 (-0.08..0.64) vs ceiling 0.52: ratio 0.74; naive 0.68
  offset    regular 11 releases: reliability 0.35..0.67, cross-release 0.46 (0.09..0.64) vs ceiling 0.55: ratio 0.85; naive 0.79
  remainder all     13 releases: reliability 0.29..0.79, cross-release 0.09 (-0.32..0.74) vs ceiling 0.50: ratio 0.18; naive 0.14
  remainder regular 11 releases: reliability 0.29..0.79, cross-release 0.12 (-0.32..0.74) vs ceiling 0.52: ratio 0.23; naive 0.20
  release   all     13 releases: reliability 0.35..0.82, cross-release 0.38 (0.14..0.79) vs ceiling 0.60: ratio 0.64; naive 0.61
  release   regular 11 releases: reliability 0.55..0.82, cross-release 0.44 (0.19..0.79) vs ceiling 0.64: ratio 0.69; naive 0.67
  remainder_model all     13 releases: reliability 0.36..0.82, cross-release 0.37 (0.11..0.79) vs ceiling 0.59: ratio 0.63; naive 0.60
  remainder_model regular 11 releases: reliability 0.36..0.82, cross-release 0.42 (0.11..0.79) vs ceiling 0.62: ratio 0.67; naive 0.64
  benchmarks the offset helps most: Home appliance simulator +33, BPoMP +29, POP909-CL +19, ContractNLI +19, BBH fixed-option tasks +17, CLadder +16, New Yorker caption matching +15, FinEntity +14
== qwen2b: 10 releases, 36 benchmarks, 200 splits
  offset    all     10 releases: reliability 0.28..0.77, cross-release 0.23 (-0.01..0.46) vs ceiling 0.47: ratio 0.49; naive 0.54
  offset    regular  8 releases: reliability 0.28..0.62, cross-release 0.31 (0.19..0.46) vs ceiling 0.43: ratio 0.73; naive 0.70
  remainder all     10 releases: reliability 0.28..0.86, cross-release 0.19 (-0.30..0.70) vs ceiling 0.56: ratio 0.34; naive 0.26
  remainder regular  8 releases: reliability 0.28..0.78, cross-release 0.15 (-0.10..0.70) vs ceiling 0.51: ratio 0.30; naive 0.23
  release   all     10 releases: reliability 0.32..0.78, cross-release 0.39 (0.07..0.74) vs ceiling 0.64: ratio 0.61; naive 0.58
  release   regular  8 releases: reliability 0.32..0.78, cross-release 0.36 (0.07..0.74) vs ceiling 0.61: ratio 0.58; naive 0.57
  remainder_model all      9 releases: reliability 0.40..0.79, cross-release 0.39 (0.15..0.73) vs ceiling 0.65: ratio 0.60; naive 0.58
  remainder_model regular  7 releases: reliability 0.40..0.79, cross-release 0.43 (0.26..0.73) vs ceiling 0.62: ratio 0.68; naive 0.64
  benchmarks the offset helps most: ContractNLI +33, Home appliance simulator +22, BANKING77 +16, cfcolor +15, iSarcasmEval +15, Amazon ESCI +11, BPoMP +10, Habermas Machine +10
== gemma: 8 releases, 36 benchmarks, 200 splits
  offset    all      8 releases: reliability 0.34..0.81, cross-release 0.30 (0.17..0.44) vs ceiling 0.47: ratio 0.64; naive 0.62
  offset    regular  8 releases: reliability 0.34..0.81, cross-release 0.30 (0.17..0.44) vs ceiling 0.47: ratio 0.64; naive 0.62
  remainder all      7 releases: reliability 0.24..0.76, cross-release 0.12 (-0.13..0.69) vs ceiling 0.44: ratio 0.27; naive 0.21
  remainder regular  7 releases: reliability 0.24..0.76, cross-release 0.12 (-0.13..0.69) vs ceiling 0.44: ratio 0.27; naive 0.21
  release   all      8 releases: reliability 0.47..0.87, cross-release 0.32 (0.02..0.66) vs ceiling 0.64: ratio 0.51; naive 0.51
  release   regular  8 releases: reliability 0.47..0.87, cross-release 0.32 (0.02..0.66) vs ceiling 0.64: ratio 0.51; naive 0.51
  remainder_model all      8 releases: reliability 0.32..0.84, cross-release 0.30 (0.01..0.60) vs ceiling 0.59: ratio 0.51; naive 0.50
  remainder_model regular  8 releases: reliability 0.32..0.84, cross-release 0.30 (0.01..0.60) vs ceiling 0.59: ratio 0.51; naive 0.50
  benchmarks the offset helps most: BBH fixed-option tasks +26, BPoMP +24, cfcolor +20, ARC-Challenge +14, SATA-Bench +14, New Yorker caption matching +12, MMLU +12, When2Call MCQ +11
```
