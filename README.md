# Adversarial ML Attacks on 6G RF Beamforming Systems

**Author:** Usama Mustafa
**Domain:** 6G physical-layer security · Adversarial machine learning
**Stack:** Python · TensorFlow · DeepMIMO · NumPy

An empirical study of how adversarial perturbations degrade AI-driven 6G RF beamforming, and how adversarial training restores robustness.

---

## Motivation

Sixth-generation wireless systems delegate critical physical-layer decisions — beamforming, scheduling, interference management — to learned models. Once a neural network sits inside the radio control loop, its inputs become a new attack surface. This project asks: how fragile are these models, and what defends them?

## Contributions

1. **Adversarial vulnerability analysis** of DNN beamforming predictors under FGSM and PGD attacks across multiple perturbation strengths (ε).
2. **Synthetic IQ dataset generation** with realistic 6G channel impairments — supports reproducible benchmarking without proprietary datasets.
3. **DeepMIMO integration** for evaluation under ray-traced, geometry-consistent 6G channel conditions.
4. **Empirical defense evaluation** showing adversarial training improves robustness by up to 4.94% (MSE reduction) while preserving normal-case performance.
5. **Generalization analysis** measuring how adversarially trained models behave on unseen perturbation levels.

## Attack models

| Attack | Description | Key parameter |
|---|---|---|
| FGSM | Fast Gradient Sign Method — single-step L∞ perturbation | ε |
| PGD | Projected Gradient Descent — iterative, multi-step | ε, α, iterations |

Both attacks target the MSE loss of the beamforming task, perturbing IQ inputs to degrade codeword selection accuracy.

## Results (MSE — lower is better)

| Scenario | MSE |
|---|---|
| Normal training (no attack) | 0.0909 |
| Under FGSM attack (ε = 0.1) | 0.0916 |
| Under PGD attack (ε = 0.1) | 0.0921 |
| Adversarial training defense | **0.0864** (+4.94% improvement) |

Adversarial training acts as an implicit regularizer here — defended models outperform the standard baseline on clean data.

## Pipeline

```
IQ dataset (synthetic + DeepMIMO) → Beamforming DNN → FGSM / PGD attack → Adversarial training → Robustness evaluation
```

Modulation set: BPSK, QPSK, 8PSK, 16QAM, 64QAM. SNR range: 5–25 dB. Channel impairments: AWGN, frequency offsets, phase offsets.

## Run

```bash
pip install -r requirements.txt
python main.py
```

Outputs are written to `results/`. Architecture diagrams: `methodlogy_framework_diagram.py`.

## License

MIT
