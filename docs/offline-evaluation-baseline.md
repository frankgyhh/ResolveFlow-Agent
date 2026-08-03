# ResolveFlow Offline Evaluation

> This report uses a synthetic regression set. It is not a production-quality claim.

## Run configuration

- Dataset: `data/resolveflow_eval.json`
- Dataset SHA-256: `16463cf7c7bf3fa6ff26db65f3b5ab1495efa66a92cba36ffcdeb74f8290ba47`
- Cases: 13
- Triage mode: `rule`
- Generation mode: `template`
- Model: `none`

## Metrics

| Metric | Value |
| --- | ---: |
| Triage accuracy | 1.0000 |
| Priority accuracy | 1.0000 |
| Action routing accuracy | 1.0000 |
| Retrieval Recall@3 | 1.0000 |
| Retrieval Top-1 accuracy | 1.0000 |
| Retrieval MRR | 1.0000 |
| Field extraction Precision | 1.0000 |
| Field extraction Recall | 1.0000 |
| Field extraction F1 | 1.0000 |
| Approval gate F1 | 1.0000 |
| Evidence citation accuracy | 1.0000 |
| Workflow success rate | 1.0000 |
| Average latency | 6.15 ms |
| P50 latency | 5.54 ms |
| P95 latency | 14.16 ms |

## Case results

| Case | Result | Failed checks | Latency |
| --- | --- | --- | ---: |
| billing-entitlement-sync | PASS | - | 14.16 ms |
| refund-duplicate-charge | PASS | - | 6.60 ms |
| account-login-lock | PASS | - | 3.89 ms |
| account-auth-403 | PASS | - | 3.44 ms |
| technical-outage | PASS | - | 4.01 ms |
| customer-complaint | PASS | - | 2.95 ms |
| refund-duplicate-charge-synonym | PASS | - | 4.14 ms |
| refund-process-information | PASS | - | 4.76 ms |
| billing-electronic-invoice | PASS | - | 7.64 ms |
| account-password-code | PASS | - | 6.22 ms |
| technical-api-timeout | PASS | - | 5.54 ms |
| technical-security-leak | PASS | - | 8.73 ms |
| general-data-export | PASS | - | 7.84 ms |

## Interpretation boundary

Use these results only to detect engineering regressions. Publish model-quality claims only after an anonymized, independently labelled blind evaluation.
