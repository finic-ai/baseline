---
name: binary-and-re
description: Reverse engineering, binary triage, cryptography, and forensics workflow. Use when analyzing compiled binaries, firmware, packet captures, disk/file artifacts, or cryptographic implementations.
---

# Binary Analysis, Reverse Engineering & Forensics Workflow

Approach opaque artifacts systematically using small, verifiable scripts.

## 1. Artifact Triage
1. Identify file types, architectures, protections, and embedded metadata (`file`, `checksec`, `readelf`, `strings`, `exiftool`, `binwalk`).
2. For packet captures or forensics images, summarize protocols, streams, and file trees first before inspecting raw payloads.

## 2. Static & Dynamic Analysis
1. Disassemble or inspect key functions (`objdump`, `nm`, `gdb`, `radare2`, `python3`) to understand control flow, input parsing, and validation logic.
2. Write concise Python scripts for decoding, protocol parsing, symbolic/algebraic solving (`sympy`, `z3`, `pycryptodome`), or binary patching.
3. If a line of investigation yields no new information after 3 steps, step back, re-check assumptions, and pivot.

## 3. Clean Verification
1. Confirm recovered outputs, decrypted artifacts, or root causes deterministically with a standalone script.
