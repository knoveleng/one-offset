<!-- Rendered from calibration.json; regenerate, do not edit. -->

```text
Output-level baselines on the base against the Shared Offset (DI gain, points)

qwen4b: prior +0.7 [-0.4,+1.9]  bias +0.1 [-1.3,+1.4]  prior_bench +4.4 [+2.8,+5.9]  bias_bench +5.0 [+2.8,+7.0]  shared +10.5 [+8.4,+12.6]  shared+prior_bench +10.5 [+8.4,+12.6]
   shared minus: prior +9.7 [+7.7,+11.7]  bias +10.4 [+8.3,+12.4]  prior_bench +6.0 [+4.0,+8.0]  bias_bench +5.5 [+3.3,+7.6]
   label skew: base 0.298  shared 0.168
qwen2b: prior +1.8 [+0.3,+3.2]  bias +1.2 [-0.3,+2.6]  prior_bench +2.6 [+0.3,+4.5]  bias_bench +2.9 [+0.7,+4.9]  shared +8.8 [+6.5,+11.1]  shared+prior_bench +8.8 [+6.7,+11.0]
   shared minus: prior +7.0 [+5.0,+9.2]  bias +7.6 [+5.6,+9.7]  prior_bench +6.2 [+4.1,+8.5]  bias_bench +5.9 [+3.8,+8.1]
   label skew: base 0.361  shared 0.221
gemma: prior +0.6 [-0.7,+1.8]  bias +0.2 [-1.2,+1.7]  prior_bench +1.1 [-0.5,+2.6]  bias_bench +1.3 [-0.5,+3.1]  shared +8.8 [+6.9,+10.8]  shared+prior_bench +9.2 [+7.2,+11.2]
   shared minus: prior +8.3 [+6.5,+10.1]  bias +8.6 [+6.8,+10.5]  prior_bench +7.7 [+5.8,+9.6]  bias_bench +7.5 [+5.6,+9.5]
   label skew: base 0.294  shared 0.157

Redundancy per release (DI items the base gets wrong)

base    release               wrong   off   rem   rel  off&rem              rel-rem  skew base/off/rem/rel
qwen4b  H2O-Lightning-4B       1022   341   565   586      294   +1.0 [ +0.2, +1.8]  0.30/0.17/0.09/0.10
qwen4b  StartLux-4B            1022   383   597   609      338   +0.4 [ -0.6, +1.3]  0.30/0.15/0.10/0.10
qwen4b  StartLux-4B-AT         1022   366   597   602      323   +0.3 [ -0.5, +1.2]  0.30/0.16/0.10/0.09
qwen4b  karpo-4B               1022   298   550   558      242   +2.9 [ +1.5, +4.4]  0.30/0.21/0.14/0.12
qwen4b  zils-mini              1022   319   448   449      258   -0.0 [ -1.4, +1.5]  0.30/0.18/0.14/0.14
qwen4b  d3-mini                1022   329   429   451      254   +1.0 [ -0.1, +2.3]  0.30/0.16/0.16/0.15
qwen4b  EpochEcho-4B           1022   366   425   454      289   +1.1 [ -0.1, +2.4]  0.30/0.16/0.14/0.14
qwen4b  torchcast-4B           1022   335   423   416      278   -0.3 [ -1.4, +0.9]  0.30/0.17/0.16/0.15
qwen4b  rycerzes-4B            1022   364   362   414      306   +2.2 [ +0.7, +3.6]  0.30/0.17/0.15/0.15
qwen4b  nexus-4B               1022   263   307   329      207   +1.8 [ +0.8, +2.7]  0.30/0.21/0.18/0.18
qwen4b  akiray1-bbh            1022    78   234   256       65   +1.1 [ +0.3, +1.9]  0.30/0.29/0.24/0.23
qwen4b  Nullmega-LoRA          1022   203   127   236      105   +2.9 [ +1.7, +4.2]  0.30/0.24/0.27/0.23
qwen4b  Intern-Decision-4B     1022   115   202   230       85   +0.9 [ -0.2, +2.1]  0.30/0.29/0.24/0.23
qwen2b  joey-1                 1191   442   624   728      369  +10.0 [ +8.0,+12.0]  0.36/0.67/0.30/0.12
qwen2b  StartLux-2B            1191   449   689   693      377   +0.5 [ -0.6, +1.5]  0.36/0.24/0.11/0.10
qwen2b  karpo-2B               1191   434   654   666      354   +5.1 [ +2.8, +7.4]  0.36/0.46/0.26/0.11
qwen2b  KnowLine-2B            1191   397   556   627      312   +2.9 [ +1.7, +4.2]  0.36/0.26/0.17/0.14
qwen2b  d3-nano                1191   413   514   534      310   +0.5 [ -1.0, +1.8]  0.36/0.25/0.19/0.17
qwen2b  fort-1-2B              1191   379   496   497      330   -1.2 [ -2.3, -0.0]  0.36/0.24/0.23/0.23
qwen2b  Jeff-2B                1191   398   502   501      308   -1.1 [ -2.2, +0.1]  0.36/0.24/0.21/0.21
qwen2b  unee-2B                1191   393   456   467      310   +0.8 [ -0.4, +2.0]  0.36/0.26/0.25/0.23
qwen2b  JevK5-2B               1191   193   147   235      123   +1.6 [ +0.4, +3.0]  0.36/0.32/0.37/0.33
qwen2b  classone-2B            1191   244   118   304      103   +2.9 [ +1.2, +4.5]  0.36/0.29/0.34/0.28
gemma   H2O-Lightning-E4B      1006   316   500   502      262   +0.3 [ -0.6, +1.2]  0.29/0.16/0.12/0.11
gemma   Smaug-Decisions        1006   339   458   473      272   +0.6 [ -0.5, +1.6]  0.29/0.18/0.12/0.12
gemma   nischay-1              1006   310   268   392      181   +4.9 [ +3.3, +6.5]  0.29/0.17/0.23/0.15
gemma   linne-sprout           1006   290   376   384      259   -0.4 [ -1.6, +0.7]  0.29/0.17/0.16/0.16
gemma   cue-reflex             1006   318   316   363      266   +1.4 [ -0.0, +2.7]  0.29/0.15/0.15/0.15
gemma   basal-omni             1006   200   230   317      165   +2.9 [ +1.6, +4.2]  0.29/0.24/0.22/0.21
gemma   nirnaya-flash          1006   283   333   357      207   -0.3 [ -1.5, +0.8]  0.29/0.24/0.23/0.23
gemma   jez-large              1006   155   162   187      107   +0.5 [ -0.7, +1.7]  0.29/0.26/0.26/0.26
```
