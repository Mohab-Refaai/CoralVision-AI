# CoralscapesV2 validation report

- Root: `D:\Projects\CoralVision-AI\data\raw\coralscapesV2`
- Status: **PASS**
- Image sizes (W x H): {'2048x1024': 2433}
- Site overlap between splits: {'train&validation': ['site30'], 'train&test': [], 'validation&test': []}

| Split | Rows | Checked | Sites | Classes present | Unlabeled px | Alive | Bleached | Dead | Algae-covered |
|---|---|---|---|---|---|---|---|---|---|
| train | 1790 | 1790 | 34 | 95 | 12.67% | 20.78% | 0.77% | 3.78% | 0.76% |
| validation | 170 | 170 | 3 | 80 | 13.24% | 10.79% | 1.12% | 7.67% | 0.11% |
| test | 473 | 473 | 5 | 84 | 15.00% | 11.05% | 1.01% | 2.95% | 0.33% |

## Errors

None.

## Warnings

- byte-identical image site23_000152_017682 (test) == site23_000097_017682 (test), different label file
