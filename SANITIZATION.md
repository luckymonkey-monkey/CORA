# Source-only sanitization

- Exported an explicit allowlist into a separate clone; no original Git history.
- Excluded credentials, platform API/SSH tooling, cluster submission scripts,
  configurations, data manifests, logs, results, videos, figures and model weights.
- Replaced private absolute filesystem paths, private host addresses, personal
  account strings and UUID-shaped sample identifiers in exported sources.
- Preserved numerical algorithms, training populations and selection rules.
- Recorded source and exported SHA-256 values in `SOURCE_MANIFEST.json`.
- Tests generate synthetic inputs locally.

Resource paths are configured locally. Runtime outputs record the paths and
identities supplied by the user.

## Validation performed for this release

- All exported Python sources passed syntax compilation.
- Four core tests passed: temporal/native forward and backward, road-reference
  isolation, one-epoch synthetic training followed by label-free checkpoint
  inference, overlapping-split rejection, export hashes and sensitive-pattern checks.
- Six existing evaluation-tool tests passed.
- Tests ran on CPU with PyTorch 2.8.0, NumPy 2.0.2 and scikit-learn 1.6.1
  in an isolated temporary environment (Python 3.9.6 compatibility run).
  Package installation declares Python >=3.10. Validation scope: CPU tests and
  source compilation.
