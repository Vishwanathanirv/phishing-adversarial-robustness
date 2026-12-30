# Adversarial Robustness of Phishing URL Detectors

Multi-attack, multi-model evaluation of phishing URL classifiers under
feature-mutability-aware adversarial threat models.

**Author:** Vishwanathan R  
**Methodology:** Aung & Yamana (WI-IAT 2021, JIP 2024)

## Overview

This project evaluates how robust machine-learning phishing URL detectors are
to adversarial perturbations when the attacker is constrained by realistic
feature mutability.  Not every URL feature can be freely changed by an attacker:
some are *permitted* (e.g., domain choice, path structure), some are *excluded*
(e.g., valid HTTPS certificate), and some are *dependent* (computed from
permitted features and must be recomputed after perturbation).

### Key contributions

1. **Feature-mutability taxonomy** — 29 URL features classified as permitted,
   excluded, or dependent.
2. **Constrained vs. unconstrained attacks** — PGD, FGSM, and MI-FGSM under
   both threat models.
3. **Multi-model comparison** — MLP, Random Forest, and Gradient Boosting.
4. **Bootstrap confidence intervals** — 1 000-sample CIs on adversarial metrics.
5. **Permutation feature importance** coloured by mutability class.
6. **Feature-subset ablation** — accuracy with permitted-only, dependent-only,
   and complementary subsets.
7. **Adversarial transferability** — cross-model evasion rates.
8. **Adversarial training** — PGD-based adversarial training defence.

## Repository structure

```
├── feature_extraction.py      # 29-feature URL extraction
├── feature_mutability.py      # Permitted / excluded / dependent classification
├── run_experiment.py          # Core PGD experiment (MLP)
├── extended_experiment.py     # Multi-attack, multi-model extended experiment
├── requirements.txt
├── results/
│   ├── comprehensive_results.png
│   ├── feature_analysis.png
│   ├── experiment_results.json
│   └── extended/
│       ├── ablation_study.png
│       ├── confidence_intervals.png
│       ├── feature_importance.png
│       ├── model_comparison.png
│       ├── multi_attack_comparison.png
│       ├── transferability.png
│       └── metrics.json
```

## Quick start

```bash
pip install -r requirements.txt
python run_experiment.py          # core experiment
python extended_experiment.py     # extended multi-attack evaluation
```

## Results summary

| Attack | ε   | Constrained Acc | Unconstrained Acc |
|--------|-----|-----------------|-------------------|
| PGD    | 0.5 | 0.827           | 0.760             |
| PGD    | 1.0 | 0.080           | 0.056             |
| FGSM   | 0.5 | 0.907           | 0.849             |
| MI-FGSM| 0.5 | 0.889           | 0.826             |

Constrained attacks (respecting feature mutability) consistently achieve lower
evasion rates than unconstrained attacks, confirming that realistic threat
modelling matters for phishing detector evaluation.

## License

MIT
