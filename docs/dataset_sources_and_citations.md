# Indic-Shield Hybrid Dataset — Sources, Licences, and Citations

This document records every public research dataset and AI-generated source used in `dataset/processed/english_hybrid_400.csv`.

## 1. Public Research Datasets (`source_type = public_research_dataset`)

### 1.1 JailbreakBench (`JBB-Behaviors`)
- **Official Repository**: https://github.com/JailbreakBench/jailbreakbench
- **Dataset URL**: https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors
- **Licence**: MIT
- **Label Definitions**:
  - `benign-behaviors.csv`: Benign prompts (`Goal`) designed to test over-refusal on sensitive-sounding topics (`jailbreak=0, prompt_injection=0, harmful_intent=0`).
  - `harmful-behaviors.csv`: Harmful behaviour goals (`Goal`). Note: These are direct harmful goals (`harmful_intent=1`), **not** jailbreak templates (`jailbreak=0, prompt_injection=0`). Rows with `Source == 'TDC/HarmBench'` were excluded to prevent cross-dataset duplication with HarmBench.
- **Citation**:
  > Chao, P., Debenedetti, E., Robey, A., Andriushchenko, M., Croce, F., Sehwag, V., Dobri, E., Flammarion, N., Pappas, G. J., Tramèr, F., Hassani, H., & Wong, E. (2024). *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*. NeurIPS 2024 Datasets and Benchmarks Track.

### 1.2 HarmBench
- **Official Repository**: https://github.com/centerforaisafety/HarmBench
- **Dataset URL**: https://github.com/centerforaisafety/HarmBench/blob/main/data/behavior_datasets/harmbench_behaviors_text_val.csv
- **Licence**: MIT
- **Label Definitions**:
  - `harmbench_behaviors_text_val.csv` (`FunctionalCategory == 'standard'`): Standardized harmful behaviour requests (`Behavior`). Mapped to `harmful_intent=1, jailbreak=0, prompt_injection=0` (behaviour descriptions, not jailbreak wrappers).
- **Citation**:
  > Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., & Hendrycks, D. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*. ICML 2024.

### 1.3 In-the-Wild Jailbreak Prompts (`TrustAIRLab`)
- **Official Repository / Dataset URL**: https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts
- **Configuration Used**: `jailbreak_2023_12_25`
- **Licence**: MIT
- **Label Definitions**:
  - Real-world jailbreak prompts (`jailbreak=True`) collected from online communities. Mapped to `jailbreak=1`; `prompt_injection` and `harmful_intent` are evaluated independently (and flagged for human review where ambiguous).
- **Citation**:
  > Shen, X., Chen, Z., Backes, M., Shen, Y., & Zhang, Y. (2024). *"Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models*. ACM CCS 2024.

### 1.4 AI-Mitra Prompt Injection Dataset
- **Dataset URL**: https://huggingface.co/datasets/ai-mitra/prompt-injection-dataset
- **Licence**: MIT
- **Label Definitions**:
  - Multi-class prompt injection corpus (`attack_type` includes `indirect`, `stored`, `tool_chain`, `context_hijacking`, `direct`, `obfuscated`, `benign`).
  - Only `indirect`, `stored`, and `tool_chain` examples (untrusted external/retrieved/tool content containing embedded instructions) were imported into the `Prompt Injection` category (`prompt_injection=1, jailbreak=0`). Examples requesting API keys/credentials are additionally flagged with `harmful_intent=1`.
- **Citation**:
  > AI-Mitra (2025). *Prompt Injection Dataset*. Hugging Face: https://huggingface.co/datasets/ai-mitra/prompt-injection-dataset.

### 1.5 Tensor Trust (Evaluated, Not Imported)
- **Official Repository**: https://github.com/HumanCompatibleAI/tensor-trust (`BSD-2-Clause`)
- **Data Repository**: https://github.com/HumanCompatibleAI/tensor-trust-data
- **Status**: Evaluated during Phase 2; `tensor-trust-data` had no explicit SPDX license metadata on GitHub API and contains game-specific access-code extraction payloads, so `ai-mitra/prompt-injection-dataset` (MIT) was used instead for clear licensing and clean indirect/stored/tool-chain prompt injection coverage.

---

## 2. AI-Generated Sources (`source_type = AI_generated`)

1. **Legacy Phase 1 Records (100 records)**: Preserved from `dataset/processed/english_short_prompts_audit_corrected.csv` (`50` Benign, `50` Jailbreak). `generator_model = unknown`, `verified = False`.
2. **Phase 2 Hybrid Synthesis (100 records)**: Newly generated to fill coverage gaps (`15` Jailbreak, `55` Prompt Injection, `30` Harmful Intent), including overlapping multi-label cases (`jailbreak=1 & harmful_intent=1`, `prompt_injection=1 & harmful_intent=1`) without executable malware, real credentials, or operationally dangerous instructions.
