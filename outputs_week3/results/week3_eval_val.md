| mo_hinh                            |   val_macro_f1 |   accuracy |   macroF1_realwaste |   macroF1_trashnet |
|:-----------------------------------|---------------:|-----------:|--------------------:|-------------------:|
| mobilenetv3 fine-tune (seed 0)     |         0.8798 |     0.8802 |              0.8619 |             0.9037 |
| Embedding+LR (mobilenetv3)         |         0.8678 |     0.8691 |              0.8622 |             0.8742 |
| Embedding+LR (efficientnet_b0)     |         0.8624 |     0.8654 |              0.8184 |             0.9119 |
| efficientnet_b0 fine-tune (seed 0) |         0.8596 |     0.858  |              0.8462 |             0.8756 |
| SVM baseline (HSV+HOG+LBP)         |         0.7482 |     0.7494 |              0.7604 |             0.7359 |