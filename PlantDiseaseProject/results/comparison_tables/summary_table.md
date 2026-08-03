# Strategy Evaluation Matrix

| Experimental Run | Source Domain Accuracy (Lab) | Target Test Accuracy (Field) | Relative Accuracy Delta | Parameters Count (M) | Inference Latency (ms/img) |
|---|---|---|---|---|---|
| **Phase 3: Baseline** | **96.42%** | **27.89%** | *Baseline* | **2.23M** | **4.84 ms** |
| **Phase 5, Exp 1: Augmentation** | 94.25% | 38.78% | **+10.89%** | 2.23M | 4.68 ms |
| **Phase 5, Exp 2: Fine-Tuning** | - | 41.61% | **+13.72%** | 2.23M | 4.56 ms |
| **Phase 5, Exp 3: Recomposition** | 77.05% | 21.09% | **-6.80%** | 2.23M | 4.49 ms |
| **Phase 5, Exp 4: FMDA (Few-Shot Metric)** | 51.85% | 48.19% | **+20.30%** | 2.23M | 4.66 ms |
| **Phase 5, Exp 5: MSUN (Subdomain LMMD)** | - | **56.01%** | **+28.12%** | **2.23M** | **4.43 ms** |
| **Phase 5, Exp 6: Hybrid CNN+MViT+WDA** | - | 46.83% | **+18.94%** | 10.11M | 5.76 ms |
