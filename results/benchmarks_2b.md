| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | MTL,BLAS   |       4 |           pp512 |      1469.87 ± 12.13 |
| qwen35 2B BF16                 |   3.62 GiB |     1.94 B | MTL,BLAS   |       4 |           tg128 |         32.44 ± 0.27 |
| qwen35 2B Q8_0                 |   1.92 GiB |     1.94 B | MTL,BLAS   |       4 |           pp512 |       2779.93 ± 7.14 |
| qwen35 2B Q8_0                 |   1.92 GiB |     1.94 B | MTL,BLAS   |       4 |           tg128 |         55.17 ± 0.41 |
| qwen35 2B Q4_K - Medium        |   1.22 GiB |     1.94 B | MTL,BLAS   |       4 |           pp512 |      2675.92 ± 14.15 |
| qwen35 2B Q4_K - Medium        |   1.22 GiB |     1.94 B | MTL,BLAS   |       4 |           tg128 |         82.69 ± 0.99 |
| qwen35 2B Q2_K - Medium        | 951.03 MiB |     1.94 B | MTL,BLAS   |       4 |           pp512 |       2771.40 ± 7.23 |
| qwen35 2B Q2_K - Medium        | 951.03 MiB |     1.94 B | MTL,BLAS   |       4 |           tg128 |        102.69 ± 1.08 |

build: 17cc84664 (13349)
