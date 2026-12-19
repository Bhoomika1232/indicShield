# Indic-Shield Phase 1 Overview

**Indic-Shield** is a lightweight multilingual prompt-security detection system designed to screen user prompts before they reach an LLM.

## Security Dimensions
1. **Jailbreak attempts** (`jailbreak`: `0` or `1`)
2. **Prompt injection** (`prompt_injection`: `0`, `1`, or `unknown`)
3. **Harmful intent** (`harmful_intent`: `0`, `1`, or `unknown`)

All three dimensions are maintained independently. Future phases will expand from this 100-prompt English pilot dataset to Hinglish, Kanglish, and Tanglish after human verification.
