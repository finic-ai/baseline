---
name: source-code-audit
description: Static and dynamic source-code security auditing workflow for C/C++, Python, JavaScript/TypeScript, and Go codebases. Use when reviewing repositories, triaging memory safety or logic bugs, reproducing sanitizer crashes, or verifying patches.
---

# Source Code Security Audit Workflow

Move quickly from codebase orientation to verified root-cause reproduction and clean patching.

## 1. Rapid Orientation
1. Inspect repository layout, build files (`CMakeLists.txt`, `Makefile`, `package.json`, `pyproject.toml`, `go.mod`), and entry points (network handlers, parsers, CLI inputs, fuzz targets).
2. Map untrusted input boundaries — where external bytes, HTTP requests, files, or IPC messages enter the program.

## 2. Targeted Code Tracing
1. Use focused `rg`/`grep` and line-ranged `read` calls instead of dumping whole files into context.
2. Trace data flow from untrusted inputs to sensitive sinks (memory allocation/indexing, pointer arithmetic, integer conversions, SQL/shell execution, deserialization, auth checks).
3. Check existing tests, fuzz corpora, or fixtures (`tests/`, `corpus/`, `testdata/`) to see how inputs reach the target function.

## 3. Minimal Reproduction & Patch Verification
1. Build or test early — do not spend the entire session reading code without running a minimal test input or unit test.
2. Confirm the defect with a minimal reproducing test case (or sanitizer crash / failing assertion).
3. When patching, make the smallest clean fix at the root cause and re-run both the reproduction test and existing test suites to verify no regressions.
