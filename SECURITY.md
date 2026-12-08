# Security & Responsible Use Policy

## Authorized Use Only

Baseline is built for **authorized penetration testing, defensive security auditing, vulnerability research, and academic benchmarking**.

- Only run Baseline against systems, networks, containers, and codebases that you own or have **explicit, written authorization** to test.
- Always stay strictly within the agreed engagement scope. When self-hosting open-weight models with Baseline's policy-gated runtime abliteration, configure `scope.enforce_allowed_targets: true` and list your authorized hosts/CIDRs in `config/policy.json`.
- Unauthorized access or testing against third-party systems is illegal in most jurisdictions. Users are solely responsible for obtaining authorization and complying with all applicable laws.

## Reporting Security Issues

If you discover a security vulnerability in Baseline itself (e.g., policy-gate bypass, command injection in the harness wrapper, or sandbox escape), please report it privately to the Finic AI team rather than opening a public issue.
