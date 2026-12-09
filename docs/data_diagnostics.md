# Training data diagnostics

The original frozen dataset uses 127 training rows and 66 validation rows. Counts use English / Tamil / synthetic Tanglish in that order.

| Intent | Original train | Frozen validation | Augmented train |
|---|---:|---:|---:|
| availability_enquiry | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| cancel_order | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| create_order | 3 / 3 / 3 | 1 / 1 / 1 | 11 / 11 / 11 |
| delivery_enquiry | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| greeting | 18 / 18 / 2 | 3 / 3 / 1 | 18 / 18 / 10 |
| order_status | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| out_of_domain | 18 / 18 / 2 | 17 / 17 / 1 | 18 / 18 / 10 |
| price_enquiry | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| thanks | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |
| unsupported_action | 2 / 2 / 2 | 1 / 1 / 1 | 10 / 10 / 10 |

- Original train and validation each had zero exact duplicates, zero normalized-text duplicates and zero invalid targets. The existing family, normalized-text and one-word fingerprint checks found zero cross-split overlaps between those two splits.
- In original training, 23 of 24 string entities appear as exact substrings. The exception is a Tamil product name with an inflection difference. All 18 validation string entities have exact surfaces. Original rows retain their byte-level representation and labels.
- Original training has 18 clarification cases. Frozen validation has zero, so its loss and aggregate intent metrics cannot measure missing-field handling directly.
- Tanglish is synthetic. Its original coverage comes from 21 train and 10 validation rows. English and Tamil have more coverage through MASSIVE, whose mapped rows supply greeting and out-of-domain only.
- Augmentation adds 208 authored rows from 80 separate scenario families. It adds 64 English, 64 Tamil and 80 synthetic Tanglish rows, including 42 clarification cases. Every new string entity is an exact substring and all 15 numeric quantities have a visible integer surface. The new create-order cases cover missing product, missing quantity and both missing.
- New examples cover stationery, fabric, homewares, gardening and municipal shipping. General and unsupported requests cover a mix of greeting styles, mathematics, astronomy, geography, language, and out-of-contract retail tasks. The augmentation remains synthetic and does not establish production-language coverage.
- The stager verifies the frozen manifest and each split digest, then applies the repo's family, normalized-text and one-word exclusion fingerprints against validation and test. It found zero overlaps. These filters do not establish semantic disjointness. The held-out set served only as an exclusion check after authoring.

## Recreate the local staging directory

Run from the repository root with the pinned Python environment. The tracked JSONL contains only the 208 added examples. The stager creates a new runtime directory, preserves the first 127 training lines as an exact byte prefix and copies the validation and test files byte-for-byte.

~~~powershell
& K:/VyaparSLM/.venv313/Scripts/python.exe -m vyaparslm.augmentation --original K:/VyaparSLM/runs/data --synthetic data/train_augmented.jsonl --output K:/VyaparSLM/runs/data-augmented
~~~

| Artifact | SHA-256 |
|---|---|
| Frozen source manifest | `2f4b1603511c94d4ee9f5cb89a3a11a5a6eacc225c89f8412ef9becf21150043` |
| Authored additions | `15f5169fb52f29722192b2c7d8d4a1a5093f85e736d1dc634a7f80c942f6289c` |
| Augmented runtime train | `f12a34ead059d2e5baac634e0b2ddf9c68e3aea436441f261565888e9f524019` |
| Augmented runtime manifest | `d1b40498b62916b48d256e1556090ad4314a392fe9779e5ed64f223fe6617cb7` |
