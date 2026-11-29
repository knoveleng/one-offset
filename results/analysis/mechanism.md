<!-- Rendered from mechanism.json; regenerate, do not edit. -->

```text
== Qwen3.5-4B (rank-1 lr 0.001, n=6551)
  trained  base 55.6 r64 77.8 r1 78.6; r1-r64 +0.8 [-2.5,+4.4]
  di       base 51.1 r64 61.1 r1 60.1; r1-r64 -1.0 [-2.2,+0.2]
  jev      base 76.8 r64 84.0 r1 84.0; r1-r64 +0.0 [-3.0,+2.9]
  share of r1 gain offset                 trained    70%  di    60%  jev   125%
  share of r1 gain offset2                trained    72%  di    75%  jev   134%
  share of r1 gain remainder              trained    98%  di    93%  jev   103%
  share of r1 gain span_opt+tail          trained    67%  di    81%  jev   127%
  share of r1 gain span_pre               trained    59%  di    27%  jev    67%
  share of r1 gain trained_offset         trained    76%  di    77%  jev    94%
  share of r1 gain trained_offset_seed1   trained    87%  di    66%  jev   107%
== Nemotron-3-Nano-4B (rank-1 lr 0.0003, n=6551)
  trained  base 53.3 r64 67.2 r1 66.7; r1-r64 -0.6 [-4.2,+3.3]
  di       base 50.7 r64 55.2 r1 53.7; r1-r64 -1.5 [-2.6,-0.6]
  jev      base 79.1 r64 79.7 r1 79.9; r1-r64 +0.2 [-1.8,+1.8]
  share of r1 gain offset                 trained    67%  di    79%  jev   318%
  share of r1 gain offset2                trained    75%  di   100%  jev   218%
  share of r1 gain remainder              trained    56%  di    58%  jev   235%
  share of r1 gain span_opt+tail          trained    77%  di    97%  jev   300%
  share of r1 gain span_pre               trained    52%  di    45%  jev   135%
  share of r1 gain trained_offset         trained    54%  di    81%  jev   -82%
  share of r1 gain trained_offset_seed1   trained    54%  di    81%  jev  -206%
== LFM3-VL-2B (rank-1 lr 0.001, n=6551)
  trained  base 45.3 r64 61.1 r1 61.1; r1-r64 +0.0 [-3.1,+3.3]
  di       base 44.4 r64 51.7 r1 52.3; r1-r64 +0.6 [-0.5,+1.8]
  jev      base 69.6 r64 78.0 r1 76.7; r1-r64 -1.2 [-4.5,+2.0]
  share of r1 gain offset                 trained    86%  di    87%  jev   117%
  share of r1 gain offset2                trained    79%  di    91%  jev   117%
  share of r1 gain remainder              trained    91%  di    86%  jev   111%
  share of r1 gain span_opt+tail          trained    89%  di    83%  jev   126%
  share of r1 gain span_pre               trained     7%  di    22%  jev    35%
  share of r1 gain trained_offset         trained    79%  di    67%  jev    70%
  share of r1 gain trained_offset_seed1   trained    82%  di    63%  jev    65%
```
