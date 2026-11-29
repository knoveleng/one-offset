<!-- Rendered from protocol.json; regenerate, do not edit. -->

```text
verdicts changed by averaging orders: 11 of 31 releases; 3 regressions removed, 8 added
remainder higher on overlap benchmarks for 21 of 27 regular releases; mean +6.9 vs +5.0
skewed benchmarks (both orders): Amazon ESCI, INHOUSE-taxtype, RAGTruth response-level hallucination, iSarcasmEval
regressions >= threshold over all releases: original order 91, orders averaged 96
  H2O-Lightning-4B     orig ['INHOUSE-taxtype', 'SGD/SGD-X', 'SimpleBench']  averaged ['SGD/SGD-X', 'SimpleBench']
  zils-mini            orig []  averaged ['INHOUSE-taxtype']
  EpochEcho-4B         orig ['HoVer claim verification', 'NLI4CT']  averaged ['HoVer claim verification', 'INHOUSE-taxtype', 'NLI4CT']
  torchcast-4B         orig ['PhishNChips phishing decisions']  averaged ['INHOUSE-taxtype', 'PhishNChips phishing decisions']
  Nullmega-LoRA        orig ['Amazon ESCI', 'PhishNChips phishing decisions', 'SGD/SGD-X', 'SimpleBench']  averaged ['PhishNChips phishing decisions', 'SGD/SGD-X', 'SimpleBench']
  d3-nano              orig ['CLadder', 'RouterBench', 'SimpleBench']  averaged ['CLadder', 'INHOUSE-taxtype', 'RouterBench', 'SimpleBench']
  fort-1-2B            orig ['CLadder', 'GPQA Diamond', 'HoVer claim verification', 'New Yorker caption matching', 'PhishNChips phishing decisions']  averaged ['CLadder', 'GPQA Diamond', 'HoVer claim verification', 'INHOUSE-taxtype', 'New Yorker caption matching', 'PhishNChips phishing decisions']
  Jeff-2B              orig ['CLadder', 'GPQA Diamond', 'HoVer claim verification', 'New Yorker caption matching', 'PhishNChips phishing decisions', 'SATA-Bench', 'SimpleBench']  averaged ['CLadder', 'GPQA Diamond', 'HoVer claim verification', 'INHOUSE-taxtype', 'New Yorker caption matching', 'PhishNChips phishing decisions', 'SATA-Bench', 'SimpleBench']
  classone-2B          orig ['CLINC150+OOS', 'FinEntity', 'HoVer claim verification', 'MuSR', 'New Yorker caption matching', 'RAGTruth response-level hallucination', 'When2Call MCQ']  averaged ['CLINC150+OOS', 'FinEntity', 'HoVer claim verification', 'MuSR', 'New Yorker caption matching', 'When2Call MCQ']
  H2O-Lightning-E4B    orig ['SGD/SGD-X']  averaged ['INHOUSE-taxtype', 'SGD/SGD-X']
  Smaug-Decisions      orig ['INHOUSE-topic', 'SGD/SGD-X']  averaged ['INHOUSE-taxtype', 'INHOUSE-topic', 'SGD/SGD-X']
single-class slices: {'ACOS': '99% of 120', 'BRIGHT': '100% of 115', 'ToolRet': '100% of 117'}
overlap >= 20%: ANLI 69%, ContractNLI 98%, HoVer claim verification 26%, NLI4CT 42%, RAGTruth response-level hallucination 36%, SATA-Bench 32%, WinoGrande 24%
  H2O-Lightning-4B     remainder gain on overlap benchmarks +13.7, others +12.5
  StartLux-4B          remainder gain on overlap benchmarks +14.8, others +11.3
  StartLux-4B-AT       remainder gain on overlap benchmarks +10.1, others +11.3
  karpo-4B             remainder gain on overlap benchmarks +20.6, others +13.0
  zils-mini            remainder gain on overlap benchmarks  +7.3, others  +6.1
  d3-mini              remainder gain on overlap benchmarks  +8.2, others  +5.3
  EpochEcho-4B         remainder gain on overlap benchmarks  +5.2, others  +4.1
  torchcast-4B         remainder gain on overlap benchmarks  +6.9, others  +2.8
  rycerzes-4B          remainder gain on overlap benchmarks  +0.4, others  +1.5
  nexus-4B             remainder gain on overlap benchmarks  +1.1, others  +2.6
  Nullmega-LoRA        remainder gain on overlap benchmarks  +0.8, others  +0.1
  StartLux-2B          remainder gain on overlap benchmarks +19.2, others +15.3
  KnowLine-2B          remainder gain on overlap benchmarks +14.3, others +12.5
  d3-nano              remainder gain on overlap benchmarks  +7.9, others  +6.7
  fort-1-2B            remainder gain on overlap benchmarks  +3.6, others  +2.7
  Jeff-2B              remainder gain on overlap benchmarks  +5.6, others  +0.3
  unee-2B              remainder gain on overlap benchmarks  +3.1, others  +0.9
  JevK5-2B             remainder gain on overlap benchmarks  +1.2, others  +1.2
  classone-2B          remainder gain on overlap benchmarks  -1.0, others  -0.2
  H2O-Lightning-E4B    remainder gain on overlap benchmarks +14.2, others  +8.2
  Smaug-Decisions      remainder gain on overlap benchmarks +11.2, others  +5.6
  nischay-1            remainder gain on overlap benchmarks  +6.9, others  +3.2
  linne-sprout         remainder gain on overlap benchmarks  +7.3, others  +1.6
  cue-reflex           remainder gain on overlap benchmarks  -0.1, others  +1.2
  basal-omni           remainder gain on overlap benchmarks  +0.0, others  +4.3
  nirnaya-flash        remainder gain on overlap benchmarks  +1.8, others  +0.9
  jez-large            remainder gain on overlap benchmarks  +1.8, others  -0.6
distillation gain profile vs H2O remainder profile: r = -0.30 over 36 benchmarks
```
