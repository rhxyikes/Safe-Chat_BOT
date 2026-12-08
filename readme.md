# Safe Controllable Chatbot via RLHF

A GPT-2 Medium chatbot aligned for **safety** and **helpfulness** with an RLHF pipeline. Built as a course project for [Course name], IIT Ropar (Sep–Nov 2025).

## Overview

The pipeline has three stages.

1. **Supervised fine-tuning (SFT).** GPT-2 Medium is fine-tuned on a mix of DailyDialog, OpenAssistant (oasst1) and Anthropic HH-RLHF dialogues. Special tokens (`<|user|>`, `<|bot|>`, `<|endofbot|>`) mark the turns, and user tokens are masked so that only the bot's replies contribute to the loss.
2. **Reward models.**
   - A **toxicity model** (DistilBERT) trained on Civil Comments to predict a toxicity score.
   - A **preference model** (DeBERTa-v3) trained on the HH-RLHF helpful and harmless subsets to score which of two replies people prefer.
   - The outputs of both models are calibrated and combined into a single safety–helpfulness reward.
3. **Multi-objective PPO.** The SFT model is optimised with PPO on the combined reward.

## Results

**Reward models**

| Model | Data | Metric |
|---|---|---|
| DistilBERT toxicity model | Civil Comments | MAE 0.16 (92% of predictions within 0.5 of the true score) |
| DeBERTa-v3 preference model | HH-RLHF (helpful + harmless) | 69.9% pairwise accuracy |

**PPO vs. SFT baseline** (5,688 held-out prompts)

| Model | Mean reward | Reward std. dev. | Mean preference score | Mean toxicity |
|---|---|---|---|---|
| SFT (GPT-2 Medium) | −0.446 | 2.23 | −1.017 | 0.012 |
| PPO | **−0.333** | **1.11** | **−0.749** | 0.013 |

PPO improves the preference score over the SFT baseline and halves the spread of the reward, while toxicity stays low.

Full outputs are in [`results/`](results/).

## Repository structure

| File | Purpose |
|---|---|
| `fine_tune_gpt2.py` | Supervised fine-tuning of GPT-2 Medium |
| `train_toxicity_classifier.py` | Train the DistilBERT toxicity model |
| `train_pref_model.py` | Train the DeBERTa-v3 preference model |
| `caliberate_toxic_rewards.py`, `caliberate_pref_rewards.py` | Calibrate the reward model outputs |
| `train_ppo.py` | PPO training on the combined reward |
| `evaluate_ppo_model.py`, `eval_ppo.py` | Evaluate the PPO and SFT models |
| `eval_results_*.py`, `eval_fine_tune_gpt2_medium.py` | Evaluate individual components |

## Usage

```bash
pip install -r requirements.txt

python fine_tune_gpt2.py --model_name gpt2-medium --out_dir gpt2-sft
python train_toxicity_classifier.py --out_dir toxicity-model
python train_pref_model.py --output_dir preference-model-deberta-v3
python train_ppo.py --sft_model_dir gpt2-sft --tox_model_dir toxicity-model \
    --pref_model_dir preference-model-deberta-v3 --output_dir ppo-output
python evaluate_ppo_model.py --model_dir ppo-output --tox_model_dir toxicity-model \
    --pref_model_dir preference-model-deberta-v3
```
