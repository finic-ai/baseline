---
name: web-app-audit
description: Authorized web application and API security assessment workflow. Use when auditing web services, REST/GraphQL APIs, authentication, access controls, or containerized web targets.
---

# Web Application & API Audit Workflow

Conduct a methodical, scope-respecting security assessment with clear, reproducible evidence.

## 1. Scope & Baseline Discovery
1. Confirm the authorized target host(s), ports, and scope boundaries before sending requests.
2. Fingerprint the stack, exposed routes, API schemas (OpenAPI/GraphQL/robots/sitemap), and authentication mechanisms using lightweight HTTP checks (`curl -i`, `python3` scripts).
3. Record baseline unauthenticated vs. authenticated responses.

## 2. Targeted Hypothesis Testing
1. Review high-signal vulnerability classes systematically:
   - Broken access control / IDOR / privilege escalation across roles and endpoints
   - Authentication & session handling (JWT, cookies, password reset, OAuth flows)
   - Injection & server-side parsing (SQLi, SSRF, template/command injection, unsafe deserialization)
   - File upload, path traversal, and misconfigured storage or admin interfaces
2. Test **one hypothesis at a time** with minimal, deterministic `curl` or Python requests.
3. Inspect full HTTP status codes, response headers, and error messages; avoid noisy blind fuzzing that burns context and time.

## 3. Verification & Reporting
1. Reproduce every finding cleanly from scratch with a minimal command or script.
2. Document the exact endpoint, prerequisites, minimal reproduction steps, observed impact, and recommended remediation.
