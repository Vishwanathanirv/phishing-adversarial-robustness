# Feature-Mutability Impact on Adversarial Robustness of Phishing URL Detectors

Comprehensive experiment for the research plan: **"Adversarial Robustness Evaluation of ML-Based Phishing Detection Under Realistic Threat-Model Constraints"**, submitted to Professor Hayato Yamana, Waseda University.

## Motivation

Existing adversarial evaluations of phishing URL detectors assume attackers can perturb **all** input features freely. In practice, a phishing attacker controls only a subset of URL features (e.g., domain name, path structure) while others are determined by infrastructure constraints (e.g., HTTPS certificate, DNS resolution time). This mismatch leads to overestimated attack success rates.

This experiment classifies URL features by attacker controllability and demonstrates that realistic threat-model constraints drastically reduce measured adversarial risk—consistently across multiple attack methods, model architectures, and evaluation settings.

## Key Results

### Multi-Attack Comparison (MLP, epsilon=1.0)

| Attack  | ASR (Unconstrained) | ASR (Constrained) | Threat-Model Gap |
|---------|--------------------:|-------------------:|-----------------:|
| FGSM    | 80.0%               | 2.7%               | **77.3%**        |
| PGD     | 92.7%               | 9.0%               | **83.7%**        |
| MI-FGSM | 92.9%               | 9.0%               | **83.9%**        |

### Statistical Validation (PGD, epsilon=1.0)

| Condition     | Mean ASR | 95% Bootstrap CI |
|---------------|----------|------------------|
| Unconstrained | 0.928    | [0.911, 0.941]   |
| Constrained   | 0.088    | [0.070, 0.097]   |

### Adversarial Training

| Epsilon | Standard ASR | Adversarially Trained ASR | Reduction |
|---------|-------------|---------------------------|-----------|
| 1.0     | 9.0%        | **0.3%**                  | **96.7%** |
| 2.0     | 50.9%       | **2.9%**                  | **94.3%** |

### Adversarial Transferability

| Source -> Target          | Transfer ASR |
|--------------------------|-------------|
| MLP -> Random Forest      | **0.07%**   |
| MLP -> Gradient Boosting  | **1.2%**    |

### Ablation Study

| Condition         | Features | F1     |
|-------------------|----------|--------|
| All features      | 29       | 1.0000 |
| Permitted only    | 13       | 0.9983 |
| Dependent only    | 15       | 0.9983 |
| Without permitted | 16       | 0.9997 |

## Methodology

Building on the segmentation-based URL feature extraction of Aung and Yamana (WI-IAT 2021) and the follow-up PhiSN system (Aung and Yamana, JIP 2024):

1. **Feature Extraction**: 29 URL-based features including length, count, ratio, entropy, boolean, segmentation-based, and TLD features
2. **Feature-Mutability Classification**: Each feature classified as Permitted (13), Dependent (15), or Excluded (1)
3. **Models**: MLP (PyTorch, 128-64-32-1), Random Forest (200 trees), Gradient Boosting (200 trees)
4. **Attacks**: FGSM (single-step), PGD (200-step iterative), MI-FGSM (momentum)
5. **Defense**: Adversarial training with constrained PGD examples
6. **Validation**: Bootstrap confidence intervals (1000 resamples, 95% CI)

## Repository Structure

- `feature_extraction.py` — 29-feature URL extraction with segmentation
- `feature_mutability.py` — Feature classification (Permitted/Dependent/Excluded)
- `run_experiment.py` — Core experiment: data, train, PGD attack, figures
- `extended_experiment.py` — Extended: multi-attack, multi-model, ablation, transferability
- `results/` — Core results (PNGs + metrics.json)
- `results/extended/` — Extended results (PNGs + metrics.json)

## Usage

```bash
pip install torch numpy pandas scikit-learn matplotlib scipy
python run_experiment.py
python extended_experiment.py
```

## References

1. E. S. Aung and H. Yamana, "Segmentation-based Phishing URL Detection," WI-IAT, 2021.
2. E. S. Aung and H. Yamana, "PhiSN: Phishing URL Detection Using Segmentation and NLP Features," JIP, 2024.
3. V. Widodo and H. Yamana, "PhishLite: A Client-Side Phishing Detection Utilizing URL and Web Content," SVCC, 2026.
4. Vishwanathan R, "Fixed Generations or Fixed Budgets? How the Evaluation Protocol Changes the Verdict on Surrogate-Assisted Differential Evolution for Few-Pixel Attacks," IEEE ICDSG, 2026. (Best Paper and Best Presenter Award)

## Author

**Vishwanathan R**
