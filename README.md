# Machine Learning - Complete Study Material (22AI401)
## All 5 Units with Comprehensive Coverage

---

## TABLE OF CONTENTS

1. **UNIT I - INTRODUCTION** 
2. **UNIT II - FEATURE ENGINEERING AND DIMENSIONALITY REDUCTION**
3. **UNIT III - SUPERVISED LEARNING**
4. **UNIT IV - UNSUPERVISED LEARNING**
5. **UNIT V - NEURAL NETWORKS AND TYPES OF LEARNING**

---

# UNIT I: INTRODUCTION TO MACHINE LEARNING

## 1.1 What is Machine Learning?

**Definition**: Machine Learning is a subset of Artificial Intelligence that enables machines to learn from data and past experiences without being explicitly programmed.

**Key Concept**: "A machine has the ability to learn if it can improve its performance by gaining more data."

### How Machine Learning Works:

```
Training Data → ML Algorithm → Learning Models → Predictions on New Data
```

Machine learning brings together Computer Science and Statistics to create predictive models using historical data.

### Features of Machine Learning:
- Detects various patterns in given datasets
- Learns from past data and improves automatically
- Data-driven technology
- Similar to data mining (deals with huge amounts of data)

---

## 1.2 Types of Machine Learning

```
                    MACHINE LEARNING
                           |
        ___________|___________|___________
        |           |           |          |
    Supervised   Unsupervised  Reinforcement
    Learning     Learning      Learning
        |           |           |
    ┌───┴───┐   ┌───┴────┐
    |       |   |        |
  Class   Regr Cluster  Assoc
  ific    ession Analysis
  ation   ion
```

### 1.2.1 Supervised Learning (Predictive Learning)

**Definition**: Machine learns from labeled data where both input and output are known.

**Characteristics**:
- Learning is guided by training data (experience)
- Each training example has input features and a target output
- Algorithm learns to map input to output

**Types**:
1. **Classification**: Predicting discrete categories
   - Example: Email spam detection (spam/not spam)
   
2. **Regression**: Predicting continuous values
   - Example: House price prediction

### 1.2.2 Unsupervised Learning (Descriptive Learning)

**Definition**: Machine finds patterns in unlabeled data without pre-defined categories.

**Characteristics**:
- No labeled output data
- Machine finds hidden patterns and groupings
- Data exploration and pattern discovery

**Types**:
1. **Clustering**: Grouping similar objects
   - Example: Customer segmentation
   
2. **Association Rule Learning**: Finding relationships
   - Example: "Customers who buy bread also buy milk"

### 1.2.3 Reinforcement Learning

**Definition**: Machine learns to make decisions through trial and error to achieve goals.

**Characteristics**:
- Agent learns from environment feedback
- Receives rewards for correct actions
- Learns optimal policy through experience

**Example**: Game playing, Robot control

---

## 1.3 Data Types and Data Quality

### 1.3.1 Types of Data

```
              DATA
              |
        _____|_____
        |         |
    Qualitative  Quantitative
      Data        Data
        |         |
    ┌───┴───┐  ┌──┴───┐
    |       |  |      |
  Nominal Ordinal Interval Ratio
  - Blood - Grades - Temp - Age
    Group - Ratings - Dates - Weight
  - Gender          - Time  - Height
```

#### Qualitative Data (Categorical)

1. **Nominal Data**
   - No numeric value, named values only
   - Cannot be quantified
   - Examples: Blood group (A, B, O), Gender (M, F), Color
   - Only mode operation possible

2. **Ordinal Data**
   - Can be ordered/ranked
   - Named values with natural sequence
   - Examples: Grades (A, B, C), Customer satisfaction (Happy, Unhappy)
   - Mode, median, quartiles possible

#### Quantitative Data (Numeric)

1. **Interval Data**
   - Exact difference between values known
   - No true zero point
   - Examples: Temperature in Celsius, Date, Time
   - Addition and subtraction possible
   - Mean, median, mode, standard deviation calculable
   - NO ratios (40°C ≠ 2 × 20°C)

2. **Ratio Data**
   - True zero point exists
   - All mathematical operations possible
   - Examples: Height, Weight, Age, Salary
   - Mean, median, mode possible
   - Ratios meaningful (2m = 2 × 1m)

### 1.3.2 Data Quality Issues

**Common Problems**:
- **Missing Data**: Incomplete records
- **Outliers**: Unusual extreme values
- **Noise**: Random errors in data
- **Inconsistency**: Conflicting values
- **Duplicates**: Repeated records

---

## 1.4 Data Pre-processing

### Steps in Data Preparation:

```
Raw Data → Data Cleaning → Data Integration → Data Transformation → 
Data Reduction → Feature Selection
```

### 1.4.1 Data Cleaning

- Handle missing values (imputation, removal)
- Detect and treat outliers
- Correct inconsistencies
- Remove duplicates

### 1.4.2 Data Integration

- Combine data from multiple sources
- Resolve conflicts
- Merge datasets

### 1.4.3 Data Transformation

- **Normalization**: Scale values to range [0,1] or [-1,1]
- **Standardization**: Transform to mean=0, std=1
- **Discretization**: Convert continuous to categorical
- **Feature engineering**: Create new features

### 1.4.4 Data Reduction

- Reduce dimensionality (fewer features)
- Compress data
- Remove irrelevant features

---

## 1.5 Model Evaluation Metrics

### 1.5.1 For Classification Problems

#### Confusion Matrix

```
                 Predicted
               Positive  Negative
Actual Positive    TP      FN
       Negative    FP      TN
```

Where:
- **TP (True Positive)**: Correctly predicted positive
- **TN (True Negative)**: Correctly predicted negative
- **FP (False Positive)**: Incorrectly predicted positive
- **FN (False Negative)**: Incorrectly predicted negative

#### Key Metrics

1. **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
   - Overall correctness percentage

2. **Precision** = TP / (TP + FP)
   - When model predicts positive, how often correct?

3. **Recall (Sensitivity)** = TP / (TP + FN)
   - Of actual positives, how many predicted correct?

4. **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)
   - Harmonic mean of precision and recall

5. **Specificity** = TN / (TN + FP)
   - Of actual negatives, how many predicted correct?

#### ROC-AUC Curve

- **ROC**: Receiver Operating Characteristic
- Plots TPR vs FPR at various thresholds
- **AUC**: Area Under Curve (0 to 1)
  - AUC = 1: Perfect classifier
  - AUC = 0.5: Random classifier

### 1.5.2 For Regression Problems

1. **Mean Absolute Error (MAE)**
   ```
   MAE = (1/n) × Σ|y_actual - y_predicted|
   ```
   - Average absolute difference

2. **Mean Squared Error (MSE)**
   ```
   MSE = (1/n) × Σ(y_actual - y_predicted)²
   ```
   - Penalizes larger errors more

3. **Root Mean Squared Error (RMSE)**
   ```
   RMSE = √MSE
   ```
   - In same unit as target

4. **R-Squared (R²)**
   ```
   R² = 1 - (SS_res / SS_tot)
   ```
   - Proportion of variance explained (0 to 1)

5. **Adjusted R-Squared**
   ```
   Adjusted R² = 1 - [(1-R²) × (n-1)/(n-p-1)]
   ```
   - Accounts for number of features

---

## 1.6 Overfitting and Underfitting

### Overfitting
```
          Error
           |
    Train |___
          |    \___
    Test  |        \___
          |____________ Model Complexity
```

**Problem**: Model learns noise, poor generalization

**Solutions**:
- Use more training data
- Reduce model complexity
- Use regularization
- Cross-validation
- Feature selection

### Underfitting
**Problem**: Model too simple, high bias, poor on both train and test

**Solutions**:
- Increase model complexity
- Add more features
- Train longer

---

# UNIT II: FEATURE ENGINEERING AND DIMENSIONALITY REDUCTION

## 2.1 Feature Engineering Basics

### What is a Feature?

An attribute of a dataset used in machine learning. Features (dimensions) are the input variables.

**Example - Iris Dataset**:
```
Sepal.Length, Sepal.Width, Petal.Length, Petal.Width → Features
Species (Setosa, Versicolor, Virginica) → Target Class
```

### Feature Engineering Definition

**Process of translating raw data into features that represent the data effectively, resulting in better learning performance.**

### Two Major Elements

```
            Feature Engineering
                    |
        ____|____         ____|____
        |        |       |        |
    Feature    Feature   Feature  Feature
    Transform  Select    Extract  Construct
```

---

## 2.2 Feature Transformation

### Purpose
Convert features into more suitable form for ML algorithms

### Techniques

#### 1. Normalization
**Scale values to specific range [0,1] or [-1,1]**

```
x_normalized = (x - min) / (max - min)
```

#### 2. Standardization (Z-score normalization)
**Transform to mean=0, standard deviation=1**

```
x_standardized = (x - mean) / std_dev
```

#### 3. Log Transformation
**Handle skewed distributions**

```
x_log = log(x)
```

#### 4. Polynomial Features
**Create non-linear relationships**

```
From: [x₁, x₂]
To: [x₁, x₂, x₁², x₂², x₁×x₂]
```

#### 5. Binning
**Convert continuous to categorical**

```
Age: 0-10, 11-20, 21-30, etc.
```

---

## 2.3 Feature Subset Selection

### Purpose
Select most relevant features from full feature set

### Benefits
- Improved model performance
- Reduced overfitting
- Faster training
- Better interpretability
- Reduced storage

### Methods

#### 1. Filter Methods
**Evaluate features independently based on statistical measures**

```
For each feature:
  Calculate correlation/information gain/chi-square with target
  Rank features
  Select top K features
```

Measures:
- Correlation coefficient
- Information gain
- Chi-square test
- Mutual information

#### 2. Wrapper Methods
**Iteratively select features using model performance**

```
Start with empty set
  Add features one by one
  Evaluate with ML model
  Keep features that improve performance
```

#### 3. Embedded Methods
**Feature selection during model training**

- Regularization (L1/L2)
- Tree-based feature importance
- Coefficients in linear models

---

## 2.4 Principal Component Analysis (PCA)

### Purpose
Reduce dimensionality by transforming to uncorrelated components

### Key Concepts

```
Original Features (High Dimensional)
         |
         ↓
    PCA Applied
         |
         ↓
Principal Components (Low Dimensional)
```

### How PCA Works

1. **Standardize Data**: Zero mean, unit variance
2. **Covariance Matrix**: Calculate relationships
3. **Eigenvalues & Eigenvectors**: Find directions of variance
4. **Select Components**: Choose components with highest variance
5. **Transform**: Project data onto selected components

### Mathematical Formulation

```
PC₁ = Direction of Maximum Variance
PC₂ = Direction of 2nd Maximum Variance (orthogonal to PC₁)
PC_n = ...
```

### Advantages
- Reduces computation
- Removes multicollinearity
- Visualization possible
- Noise reduction

### Disadvantages
- Components not interpretable
- Assumes linear relationships
- Data scaling important

---

## 2.5 Other Dimensionality Reduction Techniques

### Factor Analysis
**Discover underlying factors explaining variance**

### Singular Value Decomposition (SVD)
**Matrix decomposition technique**

```
A = U × Σ × V^T
```

### Linear Discriminant Analysis (LDA)
**Maximize class separability**

```
Maximize: Between-class variance
Minimize: Within-class variance
```

### t-SNE
**Non-linear dimensionality reduction for visualization**

### Isomap
**Preserve geodesic distances**

### Locally Linear Embedding (LLE)
**Preserve local structure**

### Laplacian Eigenmaps
**Preserve graph structure**

---

# UNIT III: SUPERVISED LEARNING

## 3.1 Linear Regression

### Concept
**Model linear relationship between independent and dependent variables**

```
y = mx + b
or
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
```

### Steps

1. **Collect Data**: Gather training data with features and target
2. **Plot Data**: Visualize relationships
3. **Fit Model**: Calculate coefficients (slope, intercept)
4. **Evaluate**: Measure error (MSE, RMSE, R²)
5. **Predict**: Make predictions on new data

### Cost Function (Loss)

```
J(θ) = (1/2m) × Σ(h(x) - y)²
where h(x) = θ₀ + θ₁x
m = number of samples
```

### Optimization: Gradient Descent

```
θ = θ - α × ∇J(θ)
where α = learning rate
```

### Diagram: Linear Regression

```
        │ y
        │     *
        │  *
        │*___*___
        │*   ________
        │*__*
      0 └────────── x
```

---

## 3.2 Logistic Regression

### Concept
**Classification using sigmoid function (probability)**

### Sigmoid Function

```
σ(z) = 1 / (1 + e^(-z))
Output range: 0 to 1 (probability)
```

### Logistic Regression Equation

```
log(odds) = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ
P(y=1) = 1 / (1 + e^(-(β₀ + β₁x)))
```

### Decision Boundary

```
If P(y=1) ≥ 0.5 → Predict Class 1
If P(y=1) < 0.5 → Predict Class 0
```

### Sigmoid Curve Visualization

```
P(y=1)
  1.0 │         ___
      │      __/
      │    _/
  0.5 │___/
      │ /
      │/___
  0.0 └─────────────────
        Decision Boundary
        at z=0
```

---

## 3.3 Decision Tree

### Concept
**Tree-based model for classification and regression**

### Key Terminologies

- **Root Node**: Initial node with full dataset
- **Internal Nodes**: Decision nodes
- **Leaf Nodes**: Final classification/prediction
- **Branches**: Outcomes of decision
- **Depth**: Number of levels

### Decision Tree Structure

```
            Play Tennis?
              /        \
        Outlook       Outlook
         /    \        /    \
       Sun  Cloud   Rain   Wind
      /        |       \      |
    No      Yes       Yes   Maybe
```

### Split Selection Criteria

#### 1. Information Gain (ID3)
**Based on Entropy (measure of impurity)**

```
Entropy(S) = -Σ p_i × log₂(p_i)
Information Gain = Entropy(Parent) - Avg Entropy(Children)
Select split with maximum information gain
```

#### 2. Gini Index (CART)
**Measure of impurity**

```
Gini(S) = 1 - Σ p_i²
Select split with minimum Gini
```

#### 3. Chi-Square (CHAID)
**Statistical test for independence**

### Advantages
- Interpretable, easy to understand
- Handles non-linear relationships
- No feature scaling needed
- Feature importance directly

### Disadvantages
- Prone to overfitting
- Unstable (small data changes cause big tree changes)
- Biased toward dominant classes

### Pruning

**Remove branches to reduce overfitting**

- Pre-pruning: Stop growth early
- Post-pruning: Remove branches after full growth

---

## 3.4 Support Vector Machines (SVM)

### Concept
**Find optimal hyperplane separating classes with maximum margin**

### Key Terminologies

```
Class 1: o o o
          \ ║ /
           \║/  ← Optimal Hyperplane
            ║    (Maximum Margin)
           /║\
          / ║ \
Class 2: × × ×
     ↑        ↑
  Support  Support
  Vectors  Vectors
```

### Hyperplane Equation

```
w·x + b = 0
where w = weight vector
      b = bias
      x = input features
```

### Margin

```
Margin = 2 / ||w||
Maximize margin by minimizing ||w||
```

### Types of SVM

#### 1. Linear SVM
**Linearly separable data**

```
y = sign(w·x + b)
```

#### 2. Non-linear SVM
**Non-linearly separable data using kernel trick**

### Kernel Functions

1. **Linear Kernel**
   ```
   K(x_i, x_j) = x_i · x_j
   ```

2. **Polynomial Kernel**
   ```
   K(x_i, x_j) = (x_i · x_j + c)^d
   ```

3. **RBF (Radial Basis Function) Kernel**
   ```
   K(x_i, x_j) = exp(-γ||x_i - x_j||²)
   ```

4. **Sigmoid Kernel**
   ```
   K(x_i, x_j) = tanh(α·x_i · x_j + c)
   ```

### SVM Visualization

```
Non-linear Data in 2D    →    RBF Kernel    →    Linear in Higher Dimension
      o × o              Transforms         o o o ║ × × ×
    × o × o              to                  o o o ║ × × ×
      × o ×              Higher Dims         o o o ║ × × ×
```

### Advantages
- Effective in high dimensions
- Memory efficient
- Versatile (different kernels)
- Works well for binary and multi-class

### Disadvantages
- Slow for large datasets
- Sensitive to parameter tuning
- Black box (not interpretable)
- Scaling important

---

## 3.5 Naive Bayes Classifier

### Concept
**Probabilistic classifier based on Bayes' theorem with conditional independence assumption**

### Bayes' Theorem

```
P(Class|Features) = P(Features|Class) × P(Class) / P(Features)
```

### Naive Bayes Equation

```
P(y|x₁,x₂,...,xₙ) = P(y) × P(x₁|y) × P(x₂|y) × ... × P(xₙ|y) / P(x)
```

### Naive Independence Assumption

```
Assumes all features are independent given the class
This is "naive" but works surprisingly well in practice!
```

### Classification Rule

```
y = argmax_y P(y) × Π P(xᵢ|y)
```

### Types of Naive Bayes

#### 1. Gaussian Naive Bayes
**Assumes features follow normal distribution**

#### 2. Multinomial Naive Bayes
**For discrete counts (text classification)**

#### 3. Bernoulli Naive Bayes
**For binary features**

### Advantages
- Fast training and prediction
- Works well with small datasets
- Handles high dimensions
- Good for text classification

### Disadvantages
- Assumption of independence often violated
- Zero frequency problem
- Not suitable for continuous features without distribution assumption

---

## 3.6 Bayesian Belief Networks

### Concept
**Directed acyclic graph (DAG) representing probabilistic relationships**

### Structure

```
        Cloudy
         /    \
        /      \
    Rain    Sprinkler
       \        /
        \      /
       WetGrass
```

### Joint Probability

```
P(Cloudy, Rain, Sprinkler, WetGrass) = 
  P(Cloudy) × P(Rain|Cloudy) × P(Sprinkler|Cloudy) × P(WetGrass|Rain,Sprinkler)
```

### Advantages
- Models complex dependencies
- Probabilistic reasoning
- Causal interpretation

### Disadvantages
- Structure determination difficult
- Computationally expensive
- Data requirements high

---

# UNIT IV: UNSUPERVISED LEARNING

## 4.1 Clustering

### Definition
**Grouping similar objects together without pre-defined labels**

### Clustering Types

```
            Clustering
              |    |    |
         Partition Hierarchical Density-based
         Methods   Methods      Methods
            |         |          |
         K-means  Agglomerative  DBSCAN
         K-medoids Divisive      OPTICS
```

### Distance/Similarity Measures

1. **Euclidean Distance**
   ```
   d(x,y) = √(Σ(xᵢ - yᵢ)²)
   ```

2. **Manhattan Distance (L1)**
   ```
   d(x,y) = Σ|xᵢ - yᵢ|
   ```

3. **Cosine Similarity**
   ```
   cos(x,y) = (x·y) / (||x|| × ||y||)
   ```

4. **Jaccard Similarity**
   ```
   J(A,B) = |A∩B| / |A∪B|
   ```

---

## 4.2 K-means Algorithm

### Concept
**Partitioning dataset into K clusters by minimizing within-cluster variance**

### Algorithm Steps

```
1. Initialize K random centroids
2. Repeat until convergence:
   a. Assign each point to nearest centroid
   b. Calculate new centroid for each cluster
   c. If centroids changed, go to step 2a
```

### Cost Function

```
J = Σ Σ ||x - cₖ||²
  k=1 x∈Cₖ
where cₖ = centroid of cluster k
```

### K-means Visualization

```
Initial Centroids      Iteration 1        Iteration 2
   *1  o              *1 ooo              *1 ooo
      o * 2            o  *2 x            o   *2 xxx
         x                x x                  x x
         x                x x                  x x
   o     *3            o     *3            oo   *3
  o o                  o o

   Iteration 3 (Converged)
   *1 ooo
   o   *2 xxx
          x x
       oo   *3
      oo
```

### Choosing K

1. **Elbow Method**: Plot inertia vs K, choose "elbow"
2. **Silhouette Score**: High cohesion, low separation
3. **Calinski-Harabasz Index**: Ratio of between to within-cluster variance

### Advantages
- Fast and scalable
- Easy to implement
- Works well in practice

### Disadvantages
- Must specify K beforehand
- Sensitive to initialization
- May converge to local optimum
- Struggles with non-spherical clusters

---

## 4.3 K-medoids

### Concept
**Similar to K-means but uses actual data points as centers**

### Differences from K-means

```
K-means:              K-medoids:
Center = Mean         Center = Actual Point
         (Not necessarily                (Robust to
          in dataset)                     outliers)
```

### PAM Algorithm (Partitioning Around Medoids)

```
1. Initialize K random medoids from data
2. Calculate distances between all points
3. Assign points to nearest medoid
4. For each non-medoid:
   - Swap with current medoid
   - Calculate cost change
   - If improvement, accept swap
5. Repeat until no improvement
```

### Advantages
- Robust to outliers
- Can use any distance metric
- Clear interpretation (medoid is real point)

### Disadvantages
- More computationally expensive than K-means
- Not scalable to large datasets

---

## 4.4 Hierarchical Clustering

### Concept
**Creates hierarchy of clusters (dendrogram)**

### Types

#### 1. Agglomerative (Bottom-up)
```
Points          →        Merge similar        →        Hierarchy
                         points into clusters
  •                          ∧
  •••              →      ∧∧∧  ∧  ∧  ∧      →      Final Tree
  •••                          |  |  |
  •                            ∨  ∨  ∨
```

Steps:
```
1. Start: Each point is its own cluster
2. Repeatedly merge two closest clusters
3. Stop when one cluster remains
```

#### 2. Divisive (Top-down)
```
Reverse: Start with all points, recursively split
```

### Linkage Methods

1. **Single Linkage**: Minimum distance between clusters
   ```
   d(C₁,C₂) = min(d(x,y)) for x∈C₁, y∈C₂
   ```

2. **Complete Linkage**: Maximum distance
   ```
   d(C₁,C₂) = max(d(x,y)) for x∈C₁, y∈C₂
   ```

3. **Average Linkage**: Average distance
   ```
   d(C₁,C₂) = avg(d(x,y)) for x∈C₁, y∈C₂
   ```

4. **Centroid Linkage**: Distance between centroids
   ```
   d(C₁,C₂) = d(centroid₁, centroid₂)
   ```

### Dendrogram

```
                     ┌──────────────────────┐
                     │    All 4 Points      │
                     └──────────────────────┘
                          /        \
            ┌──────────────┐    ┌────────┐
            │   • •        │    │  • •   │
            │   • •        │    │  • •   │
            └──────────────┘    └────────┘
                /      \             |
              /  \      \           /
            •     •      •         •
           0.5   1.5    2.0       3.0
```

### Advantages
- Produces interpretable dendrogram
- No need to specify cluster count a priori
- Works with any distance metric

### Disadvantages
- Computationally expensive O(n²)
- Greedy (cannot undo merges)
- Sensitive to noise

---

## 4.5 DBSCAN (Density-Based Clustering)

### Concept
**Groups nearby points with similar density, identifies outliers**

### Key Concepts

1. **Epsilon (ε)**: Neighborhood radius
2. **MinPts**: Minimum points in ε-neighborhood
3. **Core Point**: Has ≥ MinPts points within ε
4. **Border Point**: Not core, but within ε of core point
5. **Noise Point**: Neither core nor border

### DBSCAN Visualization

```
ε (neighborhood radius)
        ←─────→
      • ••••• •
     • •••◎••• •      ◎ = Core point
      • ••••• •      ◯ = Border point
         ◯             × = Noise point
              ×
```

### Algorithm Steps

```
1. Mark all points as unvisited
2. For each unvisited point P:
   a. Mark P as visited
   b. If P is core point:
      - Create new cluster
      - Add P and density-reachable points
   c. Else if P is border point:
      - Skip (will be added by core point)
   d. Else (noise point):
      - Mark as outlier
```

### Advantages
- Discovers arbitrary-shaped clusters
- Identifies outliers
- No need to specify K
- Parameter insensitive once tuned

### Disadvantages
- Sensitive to parameters (ε, MinPts)
- Struggles with varying density
- Computationally expensive for large data

---

## 4.6 Association Rule Learning

### Concept
**Discover relationships between variables in large databases**

### Key Terminologies

1. **Itemset**: Collection of items
   - {Bread, Milk, Eggs}

2. **Support**: Frequency of itemset
   ```
   Support(A→B) = |A∩B| / Total Transactions
   How often rule occurs
   ```

3. **Confidence**: Conditional probability
   ```
   Confidence(A→B) = |A∩B| / |A|
   If A then B occurs how often?
   ```

4. **Lift**: Strength of association
   ```
   Lift(A→B) = P(A∩B) / (P(A) × P(B))
   Lift > 1: Positively correlated
   Lift = 1: Independent
   Lift < 1: Negatively correlated
   ```

### Example: Market Basket Analysis

```
Transactions:
1. {Bread, Milk, Eggs}
2. {Bread, Diapers}
3. {Milk, Diapers, Eggs}
4. {Bread, Milk, Diapers, Eggs}
5. {Bread, Milk, Eggs}

Rule: Bread → Milk
Support = 3/5 = 60%
Confidence = 3/3 = 100%
Lift = (3/5) / ((3/5) × (4/5)) = 1.25
```

### Apriori Algorithm

**Principle**: If an itemset is frequent, all its subsets are frequent

**Benefits**: Reduces search space exponentially

Algorithm:
```
1. Find all 1-itemsets with support ≥ minSupport
2. For k = 2, 3, ...:
   a. Generate k-itemsets from (k-1)-itemsets
   b. Prune itemsets below minSupport
   c. If no k-itemsets, stop
3. Generate rules from frequent itemsets
4. Prune rules below minConfidence
```

---

## 4.7 Hidden Markov Model (HMM)

### Concept
**Probabilistic model for sequence data with hidden states**

### Key Assumptions

1. **Markov Assumption**: Future depends only on present
2. **Stationary Assumption**: Transition probabilities constant over time

### Components

1. **Hidden States**: Q = {q₁, q₂, ..., qₙ}
   - Not directly observable
   - Example: Weather (Sunny, Rainy, Cloudy)

2. **Observation Symbols**: O = {o₁, o₂, ..., oₘ}
   - Observable outputs
   - Example: What person does (Walk, Shop, Clean)

3. **Transition Probabilities**: A = aᵢⱼ
   - P(qⱼ at t+1 | qᵢ at t)

4. **Emission Probabilities**: B = bⱼ(oₖ)
   - P(oₖ | qⱼ)

5. **Initial State Distribution**: π = πᵢ
   - P(qᵢ at t=1)

### HMM Representation

```
States:     q₁ ──→ q₂ ──→ q₃
            ↓      ↓      ↓
Outputs:   o₁     o₂     o₃
```

### Algorithms

1. **Forward Algorithm**: P(observation sequence)
2. **Viterbi Algorithm**: Most likely hidden state sequence
3. **Baum-Welch Algorithm**: Learn parameters

---

# UNIT V: NEURAL NETWORKS AND TYPES OF LEARNING

## 5.1 Biological Neuron

### Structure

```
        Dendrites      Soma           Axon        Axon Terminal
      (Receiving)   (Processing)   (Transmitting)  (Output)
         /\              |             |              |
        /  \             |             |              |
       /    \  Nucleus   |          Axon Terminal     |
      /      \────•──────/─────────────║──────────────•
                                       ║
                                    Synapse
                                 (Gap between neurons)
```

### Function

1. **Dendrites**: Receive signals from neighboring neurons (excitatory/inhibitory)
2. **Soma**: Accumulates signals, fires when threshold reached
3. **Axon**: Transmits signal to neighboring neurons
4. **Synapse**: Gap where chemical/electrical signals pass

---

## 5.2 Artificial Neuron

### Artificial Neuron Model

```
    x₁ ──w₁──┐
    x₂ ──w₂──┤  Σ
    x₃ ──w₃──┤─────┤ f(·) ─── y
     .       │
    xₙ ──wₙ──┤
            ↑
           b (bias)
```

### Mathematical Representation

```
Net Input = Σ(wᵢ × xᵢ) + b
         = w·x + b

Output = f(Net Input)
       = f(w·x + b)
where f(·) = Activation Function
```

---

## 5.3 Types of Activation Functions

### 1. Identity Function

```
f(x) = x
Used in: Input layer
    y
    │    /
    │   /
    │  /
  0 │ /
    │/
    └─────── x
    
Range: (-∞, ∞)
```

### 2. Threshold/Step Function

```
f(x) = 1 if x ≥ 0
       0 if x < 0

    y
    │
  1 │    ┌─────
    │    │
  0 │────┘
    └───┬───── x
        θ
Range: [0, 1]
```

### 3. Sigmoid Function

```
f(x) = 1 / (1 + e^(-x))

    y
  1 │      ___
    │    _/
    │   /
  0.5│__/
    │ /
  0 │/___
    └────────── x
    
Range: (0, 1)
Used in: Binary classification output
```

### 4. Tanh (Hyperbolic Tangent)

```
f(x) = (e^x - e^(-x)) / (e^x + e^(-x))

    y
  1 │      ___
    │     /
    │    /
  0 │___/
    │ /
-1 │/
    └────────── x
    
Range: (-1, 1)
Used in: Hidden layers
```

### 5. ReLU (Rectified Linear Unit)

```
f(x) = max(0, x)

    y
    │      /
    │     /
    │    /
  0 │___/
    │
    └────────── x
    
Range: [0, ∞)
Used in: Deep networks (reduces vanishing gradient)
```

### 6. Softmax

```
f(xᵢ) = e^(xᵢ) / Σ e^(xⱼ)
Used in: Multi-class classification output
```

---

## 5.4 Neural Network Architectures

### 1. Single Layer Feedforward Network (Perceptron)

```
Input Layer          Output Layer
   x₁ ───────w₁──┐
   x₂ ───────w₂──┤ Σ, f(·) ───→ y
   x₃ ───────w₃──┤
                 ↑
                 b
                 
Components: Inputs, Weights, Bias, Activation, Output
Limitation: Cannot solve XOR problem
```

### 2. Multi-layer Feedforward Network

```
Input Layer    Hidden Layer 1  Hidden Layer 2   Output Layer
   x₁                                               y₁
   x₂ ───────→ ◯ ────→ ◯ ────→ ◯ ─────→
   x₃              ◯        ◯      ◯
                                      y₂
                
- Forward propagation: Input → Hidden layers → Output
- Multiple layers learn hierarchical representations
- Can solve non-linear problems
```

### 3. Recurrent Neural Network (RNN)

```
            ↑ (Recurrent connection)
            │
    x_t ─→ ◯ ──→ h_t ──→ y_t
            │
            └────→ h_{t-1}
            
- Connections form cycles
- Memory of past inputs
- Processes sequential data
- Used in: Language modeling, time series
```

### 4. Convolutional Neural Network (CNN)

```
Input     Conv    Pool    Conv    Pool    Fully Connected
 img    Filters Layers  Filters Layers      Layers
 │        ↓      ↓       ↓      ↓           ↓
 x ──→ [3×3] ──┘ ──→ [3×3] ──┘ ──→ ◯ ──→ y
           ↓      ↓       ↓      ↓
 
- Local receptive fields
- Shared weights
- Used in: Image recognition
```

---

## 5.5 Learning Process in ANN

### 1. Forward Propagation

```
Calculate output by passing input through network:

Layer 1: z₁ = w₁·x + b₁
         a₁ = f₁(z₁)
         
Layer 2: z₂ = w₂·a₁ + b₂
         a₂ = f₂(z₂)
         
Output: ŷ = a_L
```

### 2. Error Calculation

```
Loss = L(ŷ, y)

For classification: Cross-entropy loss
L = -Σ(y × log(ŷ) + (1-y) × log(1-ŷ))

For regression: Mean squared error
L = (ŷ - y)²
```

### 3. Backpropagation

**Algorithm**: Compute gradients by applying chain rule backward

```
1. Forward pass: Compute activations
2. Calculate output layer error: δ_L = ∇L(ŷ)
3. Backward pass: Calculate hidden layer errors
   δᵢ = (w_{i+1}^T × δ_{i+1}) ⊙ f'(zᵢ)
4. Calculate weight gradients: ∂L/∂w = a^T × δ
5. Update weights: w ← w - α × ∂L/∂w
```

### Weight Update Rule

```
Gradient Descent:
w_new = w_old - α × ∂L/∂w
where α = learning rate

Momentum:
v_t = β × v_{t-1} + (1-β) × ∂L/∂w
w_t = w_{t-1} - α × v_t
```

---

## 5.6 Backpropagation Algorithm

### Mathematical Derivation

```
Chain Rule for derivatives:
∂L/∂w = ∂L/∂a_out × ∂a_out/∂z_out × ∂z_out/∂w

For each neuron:
∂z/∂w = x (input)
∂a/∂z = f'(z) (derivative of activation)
∂L/∂a = part of upstream gradient
```

### Backpropagation Steps

```
1. Input: Training sample (x, y)
2. Forward pass: Compute all activations
3. Output layer error: δ_L = (ŷ - y) ⊙ f'(z_L)
4. For each layer l from L-1 down to 1:
   δ_l = (W_{l+1}^T × δ_{l+1}) ⊙ f'(z_l)
5. Gradient: dW_l = δ_l × a_{l-1}^T
6. Update: W_l ← W_l - α × dW_l
```

### Challenges

1. **Vanishing Gradient**: Gradients become very small
   - Solution: ReLU activation, batch normalization

2. **Exploding Gradient**: Gradients become very large
   - Solution: Gradient clipping, regularization

---

## 5.7 Deep Learning

### Concept
**Neural networks with multiple hidden layers**

```
Traditional NN:
Input → Hidden → Output
(3 layers)

Deep NN:
Input → Hidden → Hidden → Hidden → Hidden → Output
(6+ layers)
```

### Deep Learning Features

1. **Hierarchical Feature Learning**
   ```
   Layer 1: Learns edges
   Layer 2: Learns shapes
   Layer 3: Learns parts
   Layer 4: Learns objects
   ```

2. **Representation Learning**
   - Automatically learns useful feature representations

3. **Architecture Types**
   - CNN: Computer vision
   - RNN: Sequence data
   - Transformer: NLP
   - Autoencoder: Unsupervised learning

### Advantages
- Powerful feature learning
- State-of-the-art results
- Handles complex relationships

### Disadvantages
- Requires large amounts of data
- Computationally expensive
- Black box (not interpretable)
- Prone to overfitting

---

## 5.8 Other Types of Learning

### 1. Active Learning

**Concept**: Model selects which data points to label

```
Labeled Data → Train Model
                    ↓
            Model selects uncertain samples
                    ↓
            Human labels selected samples
                    ↓
            Update model
                    ↓
                Repeat
```

**Benefits**: Reduces labeling cost, efficient learning

### 2. Instance-Based Learning

**Concept**: Store training examples, use them directly for prediction

Examples:
- k-Nearest Neighbors (kNN)
- Case-based reasoning

```
Query: ? 
Similar cases in memory: ★ ★ ★
Decision: Based on similar cases
```

### 3. Association Rule Learning

**Concept**: (Already covered in Unit IV)
Discover relationships between variables

### 4. Ensemble Learning

**Concept**: Combine multiple weak learners to create strong learner

Methods:
1. **Bagging**: Train independently, average predictions
2. **Boosting**: Train sequentially, weight errors
3. **Stacking**: Train base learners, then meta-learner

```
Bagging:
Model 1 ─┐
Model 2 ─┤─ Average ─→ Prediction
Model 3 ─┘
```

### 5. Reinforcement Learning

**Concept**: Agent learns from environment feedback (rewards/penalties)

```
Agent ─ Action ─→ Environment
   ↑             ↓
   └─ Reward ─────┘
   
Goal: Maximize cumulative reward
```

Key Components:
- **State**: Current situation
- **Action**: Choice by agent
- **Reward**: Feedback signal
- **Policy**: Strategy for action selection
- **Value**: Expected future reward

---

## 5.9 Regularization Techniques

### Purpose
**Prevent overfitting, improve generalization**

### 1. L1 Regularization (Lasso)

```
Cost = Original Loss + λ × Σ|wᵢ|
λ = regularization parameter

Effect: Sparse weights (some become zero)
```

### 2. L2 Regularization (Ridge)

```
Cost = Original Loss + λ × Σ(wᵢ²)

Effect: Smaller weights overall
```

### 3. Dropout

```
During training: Randomly drop neurons (set to 0)
Probability: p (e.g., p=0.5)

Effect: Prevents co-adaptation, ensemble effect
```

### 4. Early Stopping

```
Monitor validation loss
Stop training when validation loss stops improving

Effect: Prevents overfitting
```

### 5. Data Augmentation

```
Artificially increase training data
Examples: Image rotation, noise addition, cropping
```

---

## 5.10 Temporal Difference Learning

### Concept
**Reinforcement learning combining Monte Carlo and Dynamic Programming**

### TD Error

```
TD Error = r_t + γ × V(s_{t+1}) - V(s_t)
           ↑        ↑
        Immediate  Estimated
        Reward     Future Value
```

### TD Learning

```
V(s_t) ← V(s_t) + α × TD_Error

Updates value estimates based on one-step look-ahead
```

### Algorithms

1. **TD(0)**: One-step TD
2. **TD(λ)**: Multi-step TD with eligibility traces
3. **Q-Learning**: Learn action-value function
4. **SARSA**: State-Action-Reward-State-Action

---

## KEY SUMMARY TABLES

### ML Algorithms Comparison

| Algorithm | Type | Supervised | Best For | Complexity |
|-----------|------|-----------|----------|-----------|
| Linear Regression | Regression | Yes | Linear relationships | Low |
| Logistic Regression | Classification | Yes | Binary classification | Low |
| Decision Tree | Classification/Regression | Yes | Non-linear, interpretability | Medium |
| SVM | Classification | Yes | High dimensions | High |
| Naive Bayes | Classification | Yes | Text, fast prediction | Low |
| K-means | Clustering | No | Spherical clusters | Low |
| Hierarchical | Clustering | No | Dendrogram, arbitrary shapes | High |
| DBSCAN | Clustering | No | Arbitrary shapes, outliers | Medium |
| Neural Networks | Classification/Regression | Yes/No | Complex patterns, images | Very High |

### Activation Functions Comparison

| Function | Range | Derivative | Use Case | Problem |
|----------|-------|-----------|----------|---------|
| Sigmoid | (0,1) | f'=f(1-f) | Output (binary) | Vanishing gradient |
| Tanh | (-1,1) | f'=1-f² | Hidden layers | Vanishing gradient |
| ReLU | [0,∞) | 0 or 1 | Hidden layers | Dead neurons |
| Softmax | (0,1) | - | Output (multi-class) | - |
| Linear | (-∞,∞) | 1 | Input, Regression | No learning |

---

## IMPORTANT FORMULAS

### Regression Metrics
```
MAE = (1/n)Σ|y_i - ŷ_i|
MSE = (1/n)Σ(y_i - ŷ_i)²
RMSE = √MSE
R² = 1 - (SS_res/SS_tot)
```

### Classification Metrics
```
Accuracy = (TP+TN)/(TP+TN+FP+FN)
Precision = TP/(TP+FP)
Recall = TP/(TP+FN)
F1 = 2×(Precision×Recall)/(Precision+Recall)
```

### Distance Measures
```
Euclidean = √(Σ(x_i - y_i)²)
Manhattan = Σ|x_i - y_i|
Cosine = (x·y)/(||x||×||y||)
```

### Information Theory
```
Entropy = -Σp_i×log₂(p_i)
Information Gain = Entropy(Parent) - AvgEntropy(Children)
Gini = 1 - Σp_i²
```

---

## EXAM PREPARATION TIPS

### Short Answer Questions Focus
1. Define key concepts clearly
2. Provide formulas when relevant
3. Give practical examples
4. Mention advantages/disadvantages

### Algorithm Explanation Tips
1. Explain basic concept
2. List algorithm steps
3. Provide computational complexity
4. Mention when to use/avoid

### Problem-Solving Tips
1. Identify problem type (classification/regression/clustering)
2. Choose appropriate algorithm
3. Show calculations clearly
4. Verify answer makes sense

### Important Concepts to Remember
- Machine Learning types and when to use
- Evaluation metrics (accuracy, precision, recall, F1)
- Distance measures for clustering
- Hyperplane concept for SVM
- Forward/backward propagation in neural networks
- Regularization to prevent overfitting

---

## END OF STUDY MATERIAL

**Total Coverage**: 5 Complete Units with detailed explanations, algorithms, diagrams, formulas, and exam preparation guidance.

**Last Updated**: November 2025

---
