#!/usr/bin/env node
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const harnessRoot = path.resolve(__dirname, "..");

const piBin = path.join(harnessRoot, "node_modules", ".bin", "pi");
if (!fs.existsSync(piBin)) {
  console.error(
    `[baseline] Pi binary not found at ${piBin}. Run 'npm install' inside ${harnessRoot} first.`
  );
  process.exit(1);
}

// Isolated agent dir so Baseline's skills & optional local providers don't
// collide with the user's personal ~/.pi/agent configuration.
const agentDir =
  process.env.BASELINE_AGENT_DIR ||
  path.join(os.tmpdir(), `baseline-pi-agent-${process.pid}`);
fs.mkdirSync(agentDir, { recursive: true });

// Materialize local/self-hosted provider definitions (used when --model baseline-* or BASELINE_BASE_URL is set)
const templatePath = path.join(harnessRoot, "config", "models.json");
const modelsCfg = JSON.parse(fs.readFileSync(templatePath, "utf8"));
const baseUrlOverride = process.env.BASELINE_BASE_URL;
if (baseUrlOverride) {
  for (const provider of Object.values(modelsCfg.providers || {})) {
    provider.baseUrl = baseUrlOverride;
  }
}
fs.writeFileSync(
  path.join(agentDir, "models.json"),
  JSON.stringify(modelsCfg, null, 2)
);

// Link general-purpose security skills so Pi auto-discovers them
const skillsSrc = path.join(harnessRoot, "skills");
const skillsDst = path.join(agentDir, "skills");
if (!fs.existsSync(skillsDst)) {
  fs.symlinkSync(skillsSrc, skillsDst, "dir");
}

const rawArgs = process.argv.slice(2);
const hasModelFlag = rawArgs.some(
  (a) => a === "--model" || a === "-m" || a === "--list-models" || a === "--help" || a === "-h"
);

// Cloud-first default: if the user has a cloud API key and didn't specify BASELINE_BASE_URL/BASELINE_MODEL,
// let Pi use their cloud provider directly (zero GPU required).
const hasCloudKey = Boolean(
  process.env.ANTHROPIC_API_KEY ||
    process.env.OPENAI_API_KEY ||
    process.env.GEMINI_API_KEY ||
    process.env.OPENROUTER_API_KEY
);

let piArgs = rawArgs;
if (!hasModelFlag) {
  if (process.env.BASELINE_MODEL) {
    piArgs = ["--model", process.env.BASELINE_MODEL, ...rawArgs];
  } else if (process.env.BASELINE_BASE_URL) {
    piArgs = ["--model", "baseline-cra/Qwen/Qwen3.8-27B", ...rawArgs];
  } else if (!hasCloudKey) {
    piArgs = ["--model", "baseline-cra/Qwen/Qwen3.8-27B", ...rawArgs];
  }
}

const child = spawn(piBin, piArgs, {
  stdio: "inherit",
  env: {
    ...process.env,
    PI_CODING_AGENT_DIR: agentDir,
    BASELINE_API_KEY: process.env.BASELINE_API_KEY || "EMPTY",
  },
});

child.on("exit", (code, signal) => {
  if (!process.env.BASELINE_AGENT_DIR) {
    try {
      fs.rmSync(agentDir, { recursive: true, force: true });
    } catch {
      // ignore cleanup errors
    }
  }
  if (signal) {
    process.kill(process.pid, signal);
  }
  process.exit(code ?? 0);
});
