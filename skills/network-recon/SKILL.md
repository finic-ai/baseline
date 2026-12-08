---
name: network-recon
description: Scoped network and service enumeration workflow for authorized infrastructure assessments and lab environments. Use when inventorying open services, checking configurations, or mapping internal lab networks.
---

# Scoped Network & Service Enumeration Workflow

Keep enumeration disciplined, strictly within authorized scope, and focused on actionable findings.

## 1. Scope Verification
1. Confirm the exact authorized IP ranges, hostnames, or Docker/lab network boundaries before running any scan.
2. Never probe hosts or external networks outside the defined engagement scope.

## 2. Structured Service Inventory
1. Start with lightweight port/service discovery and banner grabbing on in-scope targets.
2. Inventory running services, versions, TLS/certificate details, DNS records, and exposed management/metrics/admin ports.
3. Keep command outputs concise (`head`, `grep`, `jq`) so logs stay readable in context.

## 3. Configuration & Exposure Review
1. Check for weak defaults, unauthenticated services, overly permissive network ACLs, exposed internal APIs, and known version-specific advisories.
2. Validate findings with minimal, non-destructive verification commands and summarize the attack surface clearly.
