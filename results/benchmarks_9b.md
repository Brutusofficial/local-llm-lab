| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | MTL,BLAS   |       4 |           pp512 |       591.11 ± 18.63 |
| qwen35 9B Q4_K - Medium        |   5.28 GiB |     8.95 B | MTL,BLAS   |       4 |           tg128 |         21.94 ± 0.48 |

build: 17cc84664 (13349)
