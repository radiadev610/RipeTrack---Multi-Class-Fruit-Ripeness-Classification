# RipeTrack: Multi-Class Fruit Ripeness Classification via Transfer Learning

An empirical benchmark evaluating deep convolutional transfer learning architectures (InceptionV3, VGG19, and Xception) for automated post-harvest fruit maturity grading across three stages: Unripe, Ripe, and Overripe.

Status: Research manuscript in preparation (Department of Computer Engineering, Marwadi University).

## 1. Overview & Motivation
Manual post-harvest sorting is subjective, labor-intensive, and inconsistent under industrial throughput demands. RipeTrack evaluates lightweight transfer learning pipelines capable of generalizing across unstructured orientations and illumination fluctuations while freezing over 97% of backbone parameters for edge-deployable sorting lines.

Pipeline Architecture:
* Input & Preprocessing: Standardized 224 x 224 x 3 RGB tensors normalized to [0.0, 1.0].
* Stochastic Augmentation (Train Only): Random affine rotations (±30°), spatial translations (±10%), shear (0.1), zoom ([0.9, 1.1]), horizontal flips (p=0.5), and photometric brightness scaling (0.8 to 1.2).
* Frozen Feature Extractors: ImageNet-pretrained backbones (InceptionV3, VGG19, Xception) with frozen convolutional weights.
* Custom Classification Head: GlobalAveragePooling2D -> Dense(256, ReLU) -> Dropout(0.2) -> Dense(128, ReLU) -> Softmax(3).
* Optimization: Adam (learning rate 0.001, beta1=0.9, beta2=0.999), Categorical Cross-Entropy, batch size 64, 30 epochs.

## 2. Dataset & Baseline Attribution
* Dataset Corpus: 4,614 RGB fruit images partitioned prior to augmentation into Train (3,992), Validation (442), and Class-Balanced Test (180; 60 per class) splits.
* Source & Baseline Reference: Adapted and extended from the Kaggle Fruit Ripeness Detection Transfer Learning benchmark (`https://www.kaggle.com/code/asadullahprl/fruit-ripeness-detection-transfer-learning/notebook`).

## 3. Experimental Results

### Architectural Complexity & Parameter Partitioning
| Backbone | Total Params | Trainable Params | Frozen Params | Trainable % |
| :--- | :---: | :---: | :---: | :---: |
| InceptionV3 | 22,360,611 | 557,827 | 21,802,784 | 2.49% |
| VGG19 | 20,188,995 | 164,611 | 20,024,384 | 0.81% |
| Xception | 21,419,307 | 557,827 | 20,861,480 | 2.60% |

### Held-Out Test Set Performance (InceptionV3, N = 180)
| Class | Precision (%) | Recall (%) | F1-Score (%) | Support |
| :--- | :---: | :---: | :---: | :---: |
| Unripe | 96.61 | 95.00 | 95.80 | 60 |
| Ripe | 85.48 | 88.33 | 86.88 | 60 |
| Overripe | 91.53 | 90.00 | 90.76 | 60 |
| Macro Average | 91.21 | 91.11 | 91.15 | 180 |

Note: Across training and validation splits, InceptionV3 achieved 92.96% train accuracy, 0.9895 train OvR AUC, and 0.8970 validation AUC, outperforming VGG19 and Xception in convergence speed and parameter efficiency.

## 4. Key Analytical Findings
* Augmentation Ablation: Adding affine and photometric perturbations reduced the InceptionV3 train-validation generalization gap from 28.70% to 18.53%, lifting validation AUC from 0.8214 to 0.8970.
* Error Boundary Analysis: Zero misclassifications occurred between diametrically opposite classes (Unripe vs. Overripe). Residual errors clustered along the Ripe and Overripe boundary due to specular lighting glare on waxy surfaces and localized bruising mimicking enzymatic browning.
* CPU Latency Profiling: InceptionV3's factorized convolutions executed in roughly 240 to 270 seconds per epoch on CPU, compared to VGG19's memory-bandwidth-heavy 3x3 stacks (roughly 1,300 to 2,700 seconds per epoch).

## 5. Repository Contents
* `notebooks/fruit_ripeness_benchmark.ipynb`: Complete end-to-end training, evaluation, confusion matrix, and ROC curve outputs.
* `requirements.txt`: Python environment dependencies.

## Author
Dev J. Radia
B.Tech ICT, Marwadi University
Email: radiadev@gmail.com
