# 머신러닝 및 실습(1)

---

## PRML 집중 학습 계획 (2025.10.14 ~ 12.08)

| 주차  | 날짜          | 학습 범위                       | 주요 내용 및 학습 목표                                                     | 실습/복습 팁                                 |
| --- | ----------- | --------------------------- | ----------------------------------------------------------------- | --------------------------------------- |
| 1주차 | 10.14~10.20 | 1장 소개 + 2장 확률 분포            | - PRML 개요 및 머신러닝의 베이지안 접근법 이해 <br> - 확률 기본, 베이즈 정리, 정규·베르누이·베타 분포 | - 확률분포 그래프 그리기 <br> - 간단한 베이지안 계산 문제 풀기 |
| 2주차 | 10.21~10.27 | 3장 선형 회귀                    | - 최소제곱법과 베이지안 선형 회귀 이해 <br> - 사후분포와 예측 분포 도출                      | - 베이지안 선형회귀 직접 계산해보기 <br> - 코드로 구현해보기   |
| 3주차 | 10.28~11.03 | 4장 선형 분류                    | - 로지스틱 회귀, 소프트맥스 함수 이해 <br> - 베이지안 분류기, 라플라스 근사                   | - 로지스틱 회귀 경계 시각화 <br> - 소프트맥스 구현 실습     |
| 4주차 | 11.04~11.10 | 5장 신경망 + 6장 커널              | - 다층퍼셉트론 구조 및 역전파 이해 <br> - 커널 함수, SVM 핵심 개념                      | - 간단한 MLP 구현 실습 <br> - SVM margin 시각화   |
| 5주차 | 11.11~11.17 | 7장 희소 커널 머신 + 8장 그래픽 모델     | - RVM과 SVM 차이점 <br> - 베이지안 네트워크, 조건부 독립성 이해                       | - 그래픽 모델 그리기 <br> - 독립성 문제 연습           |
| 6주차 | 11.18~11.24 | 9장 혼합 모델과 EM + 10장 근사 추론    | - GMM, EM 알고리즘 완전 이해 <br> - 변분 추론, KL divergence 직관적 이해           | - GMM 클러스터링 구현 <br> - EM 단계 유도 복습       |
| 7주차 | 11.25~12.01 | 11장 샘플링 + 12장 잠재 변수         | - MCMC, Gibbs 샘플링 <br> - PCA, PPCA, Factor Analysis 차이점 이해        | - MCMC 샘플러 구현 <br> - PCA 데이터 변환 실습      |
| 8주차 | 12.02~12.08 | 13장 순차 데이터 + 14장 모델 결합 + 복습 | - HMM, Forward-Backward, Viterbi <br> - 앙상블 학습 핵심 정리              | - HMM 파라미터 계산 실습 <br> - 전체 요약 정리 및 퀴즈   |

---

### 복습 팁

* 매주 일요일 저녁에 해당 주 핵심 개념 정리 & 오답노트 작성
* 2주마다 개념 및 수식 퀴즈로 복습
* 마지막 주에 한 페이지 핵심 요약 정리

---

Christopher M. Bishop

## Pattern Recognition and

## Machine Learning

Contents
Preface vii
Mathematical notation xi
Contents xiii

1 Introduction 1
 1.1 Example: Polynomial Curve Fitting . . . . . . . . . . . . . . . . . . . . 4<br>
 1.2 Probability Theory . . . . . . . . . . . . . . . . . . . . . . . . . . . 12<br>
  1.2.1 Probability densities . . . . . . . . . . . . . . . . . . . . . . . 17<br>
  1.2.2 Expectations and covariances . . . . . . . . . . . . . . . . . . . 19<br>
  1.2.3 Bayesian probabilities . . . . . . . . . . . . . . . . . . . . . . . 21<br>
  1.2.4 The Gaussian distribution . . . . . . . . . . . . . . . . . . . . . 24<br>
  1.2.5 Curve fitting re-visited . . . . . . . . . . . . . . . . . . . . . . 28<br>
  1.2.6 Bayesian curve fitting . . . . . . . . . . . . . . . . . . . . . . 30<br>
 1.3 Model Selection . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 32<br>
 1.4 The Curse of Dimensionality . . . . . . . . . . . . . . . . . . . . . . 33<br>
 1.5 Decision Theory . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38<br>
  1.5.1 Minimizing the misclassification rate . . . . . . . . . . . . . . 39<br>
  1.5.2 Minimizing the expected loss . . . . . . . . . . . . . . . . . . . 41<br>
  1.5.3 The reject option . . . . . . . . . . . . . . . . . . . . . . . . . 42<br>
  1.5.4 Inference and decision . . . . . . . . . . . . . . . . . . . . . . . 42<br>
  1.5.5 Loss functions for regression . . . . . . . . . . . . . . . . . . . 46<br>
 1.6 Information Theory . . . . . . . . . . . . . . . . . . . . . . . . . . . 48<br>
  1.6.1 Relative entropy and mutual information . . . . . . . . . . . . 55<br>
 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58<br>

2 Probability Distributions 67<br>
 2.1 Binary Variables . . . . . . . . . . . . . . . . . . . . . . . . . . . . 68<br>
  2.1.1 The beta distribution . . . . . . . . . . . . . . . . . . . . . . . 71<br>
 2.2 Multinomial Variables . . . . . . . . . . . . . . . . . . . . . . . . . 74<br>
  2.2.1 The Dirichlet distribution . . . . . . . . . . . . . . . . . . . . 76<br>
 2.3 The Gaussian Distribution . . . . . . . . . . . . . . . . . . . . . . . 78<br>
  2.3.1 Conditional Gaussian distributions . . . . . . . . . . . . . . . 85<br>
  2.3.2 Marginal Gaussian distributions . . . . . . . . . . . . . . . . . 88<br>
  2.3.3 Bayes’ theorem for Gaussian variables . . . . . . . . . . . . . . 90<br>
  2.3.4 Maximum likelihood for the Gaussian . . . . . . . . . . . . . . 93<br>
  2.3.5 Sequential estimation . . . . . . . . . . . . . . . . . . . . . . . 94<br>
  2.3.6 Bayesian inference for the Gaussian . . . . . . . . . . . . . . . 97<br>
  2.3.7 Student’s t-distribution . . . . . . . . . . . . . . . . . . . . . 102<br>
  2.3.8 Periodic variables . . . . . . . . . . . . . . . . . . . . . . . . 105<br>
  2.3.9 Mixtures of Gaussians . . . . . . . . . . . . . . . . . . . . . . . 110<br>
 2.4 The Exponential Family . . . . . . . . . . . . . . . . . . . . . . . . 113<br>
  2.4.1 Maximum likelihood and sufficient statistics . . . . . . . . . . 116<br>
  2.4.2 Conjugate priors . . . . . . . . . . . . . . . . . . . . . . . . . . 117<br>
  2.4.3 Noninformative priors . . . . . . . . . . . . . . . . . . . . . . . 117<br>
 2.5 Nonparametric Methods . . . . . . . . . . . . . . . . . . . . . . . . . 120<br>
  2.5.1 Kernel density estimators . . . . . . . . . . . . . . . . . . . . 122<br>
  2.5.2 Nearest-neighbour methods . . . . . . . . . . . . . . . . . . . . 124<br>
 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 127<br>

3 Linear Models for Regression 137<br>
 3.1 Linear Basis Function Models . . . . . . . . . . . . . . . . . . . . . 138<br>
  3.1.1 Maximum likelihood and least squares . . . . . . . . . . . . . . 140<br>
  3.1.2 Geometry of least squares . . . . . . . . . . . . . . . . . . . . 143<br>
  3.1.3 Sequential learning . . . . . . . . . . . . . . . . . . . . . . . . 143<br>
  3.1.4 Regularized least squares . . . . . . . . . . . . . . . . . . . . 144<br>
  3.1.5 Multiple outputs . . . . . . . . . . . . . . . . . . . . . . . . . 146<br>
 3.2 The Bias-Variance Decomposition . . . . . . . . . . . . . . . . . . . 147<br>
 3.3 Bayesian Linear Regression . . . . . . . . . . . . . . . . . . . . . . 152<br>
  3.3.1 Parameter distribution . . . . . . . . . . . . . . . . . . . . . . 152<br>
  3.3.2 Predictive distribution . . . . . . . . . . . . . . . . . . . . . . 156<br>
  3.3.3 Equivalent kernel . . . . . . . . . . . . . . . . . . . . . . . . . 159<br>
 3.4 Bayesian Model Comparison . . . . . . . . . . . . . . . . . . . . . . 161<br>
 3.5 The Evidence Approximation . . . . . . . . . . . . . . . . . . . . . 165<br>
  3.5.1 Evaluation of the evidence function . . . . . . . . . . . . . . . 166<br>
  3.5.2 Maximizing the evidence function . . . . . . . . . . . . . . . . 168<br>
  3.5.3 Effective number of parameters . . . . . . . . . . . . . . . . . 170<br>
 3.6 Limitations of Fixed Basis Functions . . . . . . . . . . . . . . . . . 172<br>
 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 173<br>

4 Linear Models for Classification 179<br>
 4.1 Discriminant Functions . . . . . . . . . . . . . . . . . . . . . . . . 181<br>
  4.1.1 Two classes . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 181<br>
  4.1.2 Multiple classes . . . . . . . . . . . . . . . . . . . . . . . . . . 182<br>
  4.1.3 Least squares for classification . . . . . . . . . . . . . . . . . 184<br>
  4.1.4 Fisher’s linear discriminant . . . . . . . . . . . . . . . . . . . 186<br>
  4.1.5 Relation to least squares . . . . . . . . . . . . . . . . . . . . 189<br>
  4.1.6 Fisher’s discriminant for multiple classes . . . . . . . . . . . 191<br>
  4.1.7 The perceptron algorithm . . . . . . . . . . . . . . . . . . . . . 192<br>
 4.2 Probabilistic Generative Models . . . . . . . . . . . . . . . . . . . 196<br>
  4.2.1 Continuous inputs . . . . . . . . . . . . . . . . . . . . . . . . . 198<br>
  4.2.2 Maximum likelihood solution . . . . . . . . . . . . . . . . . . 200<br>
  4.2.3 Discrete features . . . . . . . . . . . . . . . . . . . . . . . . . 202<br>
  4.2.4 Exponential family . . . . . . . . . . . . . . . . . . . . . . . . 202<br>
 4.3 Probabilistic Discriminative Models . . . . . . . . . . . . . . . . . . 203<br>
  4.3.1 Fixed basis functions . . . . . . . . . . . . . . . . . . . . . . . 204<br>
  4.3.2 Logistic regression . . . . . . . . . . . . . . . . . . . . . . . . 205<br>
  4.3.3 Iterative reweighted least squares . . . . . . . . . . . . . . . . 207<br>
  4.3.4 Multiclass logistic regression . . . . . . . . . . . . . . . . . . . 209<br>
  4.3.5 Probit regression . . . . . . . . . . . . . . . . . . . . . . . . . 210<br>
  4.3.6 Canonical link functions . . . . . . . . . . . . . . . . . . . . . 212<br>
 4.4 The Laplace Approximation . . . . . . . . . . . . . . . . . . . . . . 213<br>
  4.4.1 Model comparison and BIC . . . . . . . . . . . . . . . . . . . . . 216<br>
 4.5 Bayesian Logistic Regression . . . . . . . . . . . . . . . . . . . . . 217<br>
  4.5.1 Laplace approximation . . . . . . . . . . . . . . . . . . . . . . . 217<br>
  4.5.2 Predictive distribution . . . . . . . . . . . . . . . . . . . . . . 218<br>
 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 220<br>

5 Neural Networks 225<br>
 5.1 Feed-forward Network Functions . . . . . . . . . . . . . . . . . . . 227<br>
 5.2 Network Training . . . . . . . . . . . . . . . . . . . . . . . . . . . . 232<br>
  5.2.1 Parameter optimization . . . . . . . . . . . . . . . . . . . . . . 236<br>
  5.2.2 Local quadratic approximation . . . . . . . . . . . . . . . . . . 237<br>
  5.2.3 Use of gradient information . . . . . . . . . . . . . . . . . . . 239<br>
  5.2.4 Gradient descent optimization . . . . . . . . . . . . . . . . . . 240<br>
 5.3 Error Backpropagation . . . . . . . . . . . . . . . . . . . . . . . . . 241<br>
  5.3.1 Evaluation of error-function derivatives . . . . . . . . . . . . . 242<br>
  5.3.2 A simple example . . . . . . . . . . . . . . . . . . . . . . . . . 245<br>
  5.3.3 Efficiency of backpropagation . . . . . . . . . . . . . . . . . . . 246<br>
  5.3.4 The Jacobian matrix . . . . . . . . . . . . . . . . . . . . . . . 247<br>
 5.4 The Hessian Matrix . . . . . . . . . . . . . . . . . . . . . . . . . . . 249<br>
  5.4.1 Diagonal approximation . . . . . . . . . . . . . . . . . . . . . 250<br>
  5.4.2 Outer product approximation . . . . . . . . . . . . . . . . . . . 251<br>
  5.4.3 Inverse Hessian . . . . . . . . . . . . . . . . . . . . . . . . . 252<br>
  5.4.4 Finite differences . . . . . . . . . . . . . . . . . . . . . . . . . 252<br>
  5.4.5 Exact evaluation of the Hessian . . . . . . . . . . . . . . . . . 253<br>
  5.4.6 Fast multiplication by the Hessian . . . . . . . . . . . . . . . 254<br>
 5.5 Regularization in Neural Networks . . . . . . . . . . . . . . . . . . . 256<br>
  5.5.1 Consistent Gaussian priors . . . . . . . . . . . . . . . . . . . . 257<br>
  5.5.2 Early stopping . . . . . . . . . . . . . . . . . . . . . . . . . . . 259<br>
  5.5.3 Invariances . . . . . . . . . . . . . . . . . . . . . . . . . . . . 261<br>
  5.5.4 Tangent propagation . . . . . . . . . . . . . . . . . . . . . . . 263<br>
  5.5.5 Training with transformed data . . . . . . . . . . . . . . . . . . 265<br>
  5.5.6 Convolutional networks . . . . . . . . . . . . . . . . . . . . . . 267<br>
  5.5.7 Soft weight sharing . . . . . . . . . . . . . . . . . . . . . . . . 269<br>
 5.6 Mixture Density Networks . . . . . . . . . . . . . . . . . . . . . . . 272<br>
 5.7 Bayesian Neural Networks . . . . . . . . . . . . . . . . . . . . . . 277<br>
  5.7.1 Posterior parameter distribution . . . . . . . . . . . . . . . . . 278<br>
  5.7.2 Hyperparameter optimization . . . . . . . . . . . . . . . . . . . 280<br>
  5.7.3 Bayesian neural networks for classification . . . . . . . . . . . . 281<br>
 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 284<br>

6 Kernel Methods 291<br>
 6.1 Dual Representations . . . . . . . . . . . . . . . . . . . . . . . . . . 293<br>
 6.2 Constructing Kernels . . . . . . . . . . . . . . . . . . . . . . . . . . 294<br>
 6.3 Radial Basis Function Networks . . . . . . . . . . . . . . . . . . . . 299<br>
  6.3.1 Nadaraya-Watson model . . . . . . . . . . . . . . . . . . . . . . 301<br>
 6.4 Gaussian Processes . . . . . . . . . . . . . . . . . . . . . . . . . . . 303<br>
  6.4.1 Linear regression revisited . . . . . . . . . . . . . . . . . . . . 304<br>
  6.4.2 Gaussian processes for regression . . . . . . . . . . . . . . . . 306<br>
  6.4.3 Learning the hyperparameters . . . . . . . . . . . . . . . . . . 311<br>
  6.4.4 Automatic relevance determination . . . . . . . . . . . . . . . . 312<br>
  6.4.5 Gaussian processes for classification . . . . . . . . . . . . . . . 313<br>
  6.4.6 Laplace approximation . . . . . . . . . . . . . . . . . . . . . . . 315<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 320<br>

7 Sparse Kernel Machines 325<br>
 7.1 Maximum Margin Classifiers . . . . . . . . . . . . . . . . . . . . . . 326<br>
  7.1.1 Overlapping class distributions . . . . . . . . . . . . . . . . . 331<br>
  7.1.2 Relation to logistic regression . . . . . . . . . . . . . . . . . 336<br>
  7.1.3 Multiclass SVMs . . . . . . . . . . . . . . . . . . . . . . . . . 338<br>
  7.1.4 SVMs for regression . . . . . . . . . . . . . . . . . . . . . . . 339<br>
  7.1.5 Computational learning theory . . . . . . . . . . . . . . . . . . 344<br>
 7.2 Relevance Vector Machines . . . . . . . . . . . . . . . . . . . . . . 345<br>
  7.2.1 RVM for regression . . . . . . . . . . . . . . . . . . . . . . . . 345<br>
  7.2.2 Analysis of sparsity . . . . . . . . . . . . . . . . . . . . . . . 349<br>
  7.2.3 RVM for classification . . . . . . . . . . . . . . . . . . . . . . 353<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 357<br>

8 Graphical Models 359<br>
 8.1 Bayesian Networks . . . . . . . . . . . . . . . . . . . . . . . . . . . 360<br>
  8.1.1 Example: Polynomial regression . . . . . . . . . . . . . . . . . 362<br>
  8.1.2 Generative models . . . . . . . . . . . . . . . . . . . . . . . . 365<br>
  8.1.3 Discrete variables . . . . . . . . . . . . . . . . . . . . . . . . 366<br>
  8.1.4 Linear‑Gaussian models . . . . . . . . . . . . . . . . . . . . . . 370<br>
 8.2 Conditional Independence . . . . . . . . . . . . . . . . . . . . . . . 372<br>
  8.2.1 Three example graphs . . . . . . . . . . . . . . . . . . . . . . 373<br>
  8.2.2 D‑separation . . . . . . . . . . . . . . . . . . . . . . . . . . . . 378<br>
 8.3 Markov Random Fields . . . . . . . . . . . . . . . . . . . . . . . . . 383<br>
  8.3.1 Conditional independence properties . . . . . . . . . . . . . . 383<br>
  8.3.2 Factorization properties . . . . . . . . . . . . . . . . . . . . . 384<br>
  8.3.3 Illustration: Image de‑noising . . . . . . . . . . . . . . . . . . 387<br>
  8.3.4 Relation to directed graphs . . . . . . . . . . . . . . . . . . . . 390<br>
 8.4 Inference in Graphical Models . . . . . . . . . . . . . . . . . . . . 393<br>
  8.4.1 Inference on a chain . . . . . . . . . . . . . . . . . . . . . . . . 394<br>
  8.4.2 Trees . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 398<br>
  8.4.3 Factor graphs . . . . . . . . . . . . . . . . . . . . . . . . . . . 399<br>
  8.4.4 The sum‑product algorithm . . . . . . . . . . . . . . . . . . . . 402<br>
  8.4.5 The max‑sum algorithm . . . . . . . . . . . . . . . . . . . . . . . 411<br>
  8.4.6 Exact inference in general graphs . . . . . . . . . . . . . . . . . 416<br>
  8.4.7 Loopy belief propagation . . . . . . . . . . . . . . . . . . . . . 417<br>
  8.4.8 Learning the graph structure . . . . . . . . . . . . . . . . . . . 418<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 418<br>

9 Mixture Models and EM 423<br>
 9.1 K‑means Clustering . . . . . . . . . . . . . . . . . . . . . . . . . . . 424<br>
  9.1.1 Image segmentation and compression . . . . . . . . . . . . . . . 428<br>
 9.2 Mixtures of Gaussians . . . . . . . . . . . . . . . . . . . . . . . . . 430<br>
  9.2.1 Maximum likelihood . . . . . . . . . . . . . . . . . . . . . . . . 432<br>
  9.2.2 EM for Gaussian mixtures . . . . . . . . . . . . . . . . . . . . . 435<br>
 9.3 An Alternative View of EM . . . . . . . . . . . . . . . . . . . . . . . 439<br>
  9.3.1 Gaussian mixtures revisited . . . . . . . . . . . . . . . . . . . 441<br>
  9.3.2 Relation to K‑means . . . . . . . . . . . . . . . . . . . . . . . . 443<br>
  9.3.3 Mixtures of Bernoulli distributions . . . . . . . . . . . . . . . . 444<br>
  9.3.4 EM for Bayesian linear regression . . . . . . . . . . . . . . . . 448<br>
 9.4 The EM Algorithm in General . . . . . . . . . . . . . . . . . . . . . 450<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 455<br>

10 Approximate Inference 461<br>
 10.1 Variational Inference . . . . . . . . . . . . . . . . . . . . . . . . . 462<br>
  10.1.1 Factorized distributions . . . . . . . . . . . . . . . . . . . . . 464<br>
  10.1.2 Properties of factorized approximations . . . . . . . . . . . . . 466<br>
  10.1.3 Example: The univariate Gaussian . . . . . . . . . . . . . . . 470<br>
  10.1.4 Model comparison . . . . . . . . . . . . . . . . . . . . . . . . . 473<br>
  10.1.5 Induced factorizations . . . . . . . . . . . . . . . . . . . . . . 485<br>
  10.2 Illustration: Variational Mixture of Gaussians . . . . . . . . . 474<br>
   10.2.1 Variational distribution . . . . . . . . . . . . . . . . . . . . . 475<br>
   10.2.2 Variational lower bound . . . . . . . . . . . . . . . . . . . . . 481<br>
   10.2.3 Predictive density . . . . . . . . . . . . . . . . . . . . . . . . 482<br>
  10.2.4 Determining the number of components . . . . . . . . . . . . . 483<br>
  10.3 Variational Linear Regression . . . . . . . . . . . . . . . . . . . . 486<br>
   10.3.1 Variational distribution . . . . . . . . . . . . . . . . . . . . . 486<br>
   10.3.2 Predictive distribution . . . . . . . . . . . . . . . . . . . . . 488<br>
  10.3.3 Lower bound . . . . . . . . . . . . . . . . . . . . . . . . . . . 489<br>
  10.4 Exponential Family Distributions . . . . . . . . . . . . . . . . . . 490<br>
  10.4.1 Variational message passing . . . . . . . . . . . . . . . . . . . 491<br>
  10.5 Local Variational Methods . . . . . . . . . . . . . . . . . . . . . . 493<br>
  10.6 Variational Logistic Regression . . . . . . . . . . . . . . . . . . . 498<br>
  10.6.1 Variational posterior distribution . . . . . . . . . . . . . . . . 498<br>
  10.6.2 Optimizing the variational parameters . . . . . . . . . . . . . 500<br>
  10.6.3 Inference of hyperparameters . . . . . . . . . . . . . . . . . . 502<br>
  10.7 Expectation Propagation . . . . . . . . . . . . . . . . . . . . . . . 505<br>
  10.7.1 Example: The clutter problem . . . . . . . . . . . . . . . . . . 511<br>
  10.7.2 Expectation propagation on graphs . . . . . . . . . . . . . . . . 513<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 517<br>

11 Sampling Methods 523<br>
 11.1 Basic Sampling Algorithms . . . . . . . . . . . . . . . . . . . . . . 526<br>
  11.1.1 Standard distributions . . . . . . . . . . . . . . . . . . . . . . 526<br>
  11.1.2 Rejection sampling . . . . . . . . . . . . . . . . . . . . . . . . 528<br>
  11.1.3 Adaptive rejection sampling . . . . . . . . . . . . . . . . . . . 530<br>
  11.1.4 Importance sampling . . . . . . . . . . . . . . . . . . . . . . . 532<br>
  11.1.5 Sampling‑importance‑resampling . . . . . . . . . . . . . . . . 534<br>
  11.1.6 Sampling and the EM algorithm . . . . . . . . . . . . . . . . . 536<br>
 11.2 Markov Chain Monte Carlo . . . . . . . . . . . . . . . . . . . . . . 537<br>
  11.2.1 Markov chains . . . . . . . . . . . . . . . . . . . . . . . . . . 539<br>
  11.2.2 The Metropolis‑Hastings algorithm . . . . . . . . . . . . . . . 541<br>
 11.3 Gibbs Sampling . . . . . . . . . . . . . . . . . . . . . . . . . . . . 542<br>
 11.4 Slice Sampling . . . . . . . . . . . . . . . . . . . . . . . . . . . . 546<br>
 11.5 The Hybrid Monte Carlo Algorithm . . . . . . . . . . . . . . . . . 548<br>
  11.5.1 Dynamical systems . . . . . . . . . . . . . . . . . . . . . . . . 548<br>
  11.5.2 Hybrid Monte Carlo . . . . . . . . . . . . . . . . . . . . . . . . 552<br>
 11.6 Estimating the Partition Function . . . . . . . . . . . . . . . . . . 554<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 556<br>

12 Continuous Latent Variables 559<br>
 12.1 Principal Component Analysis . . . . . . . . . . . . . . . . . . . . 561<br>
  12.1.1 Maximum variance formulation . . . . . . . . . . . . . . . . . . 561<br>
  12.1.2 Minimum‐error formulation . . . . . . . . . . . . . . . . . . . . 563<br>
  12.1.3 Applications of PCA . . . . . . . . . . . . . . . . . . . . . . . 565<br>
  12.1.4 PCA for high‐dimensional data . . . . . . . . . . . . . . . . . . 569<br>
 12.2 Probabilistic PCA . . . . . . . . . . . . . . . . . . . . . . . . . . . 570<br>
  12.2.1 Maximum likelihood PCA . . . . . . . . . . . . . . . . . . . . . 574<br>
  12.2.2 EM algorithm for PCA . . . . . . . . . . . . . . . . . . . . . . . 577<br>
  12.2.3 Bayesian PCA . . . . . . . . . . . . . . . . . . . . . . . . . . . 580<br>
 12.3 Kernel PCA . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 586<br>
 12.4 Nonlinear Latent Variable Models . . . . . . . . . . . . . . . . . . 591<br>
  12.4.1 Independent component analysis . . . . . . . . . . . . . . . . . 591<br>
  12.4.2 Autoassociative neural networks . . . . . . . . . . . . . . . . . 592<br>
  12.4.3 Modelling nonlinear manifolds . . . . . . . . . . . . . . . . . . 595<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 599<br>

13 Sequential Data 605<br>
 13.1 Markov Models . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 607<br>
 13.2 Hidden Markov Models . . . . . . . . . . . . . . . . . . . . . . . . 610<br>
  13.2.1 Maximum likelihood for the HMM . . . . . . . . . . . . . . . . . 615<br>
  13.2.2 The forward‐backward algorithm . . . . . . . . . . . . . . . . . 618<br>
  13.2.3 The sum‐product algorithm for the HMM . . . . . . . . . . . . . 625<br>
  13.2.4 Scaling factors . . . . . . . . . . . . . . . . . . . . . . . . . . 627<br>
  13.2.5 The Viterbi algorithm . . . . . . . . . . . . . . . . . . . . . . . 629<br>
  13.2.6 Extensions of the hidden Markov model . . . . . . . . . . . . . 631<br>
 13.3 Linear Dynamical Systems . . . . . . . . . . . . . . . . . . . . . . 635<br>
  13.3.1 Inference in LDS . . . . . . . . . . . . . . . . . . . . . . . . . 638<br>
  13.3.2 Learning in LDS . . . . . . . . . . . . . . . . . . . . . . . . . 642<br>
  13.3.3 Extensions of LDS . . . . . . . . . . . . . . . . . . . . . . . . 644<br>
  13.3.4 Particle filters . . . . . . . . . . . . . . . . . . . . . . . . . . 645<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 646<br>

14 Combining Models 653<br>
 14.1 Bayesian Model Averaging . . . . . . . . . . . . . . . . . . . . . . 654<br>
 14.2 Committees . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 655<br>
 14.3 Boosting . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 657<br>
  14.3.1 Minimizing exponential error . . . . . . . . . . . . . . . . . . . 659<br>
  14.3.2 Error functions for boosting . . . . . . . . . . . . . . . . . . . 661<br>
 14.4 Tree‑based Models . . . . . . . . . . . . . . . . . . . . . . . . . . 663<br>
 14.5 Conditional Mixture Models . . . . . . . . . . . . . . . . . . . . . 666<br>
  14.5.1 Mixtures of linear regression models . . . . . . . . . . . . . . . 667<br>
  14.5.2 Mixtures of logistic models . . . . . . . . . . . . . . . . . . . . 670<br>
  14.5.3 Mixtures of experts . . . . . . . . . . . . . . . . . . . . . . . . 672<br>
Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 674<br>

Appendix A Data Sets 677<br>
Appendix B Probability Distributions 685<br>
Appendix C Properties of Matrices 695<br>
Appendix D Calculus of Variations 703<br>
Appendix E Lagrange Multipliers 707<br>
References 711<br>
Index 729<br>

---
