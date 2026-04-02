import matplotlib
matplotlib.use("Agg")

print(">>> Starting Cell 0...", flush=True)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    precision_recall_curve, average_precision_score, roc_auc_score
)
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer

import xgboost as xgb
from xgboost import XGBClassifier, plot_importance

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100
sns.set_style('whitegrid')

print('All imports successful.')

print(">>> Starting Cell 1...", flush=True)
# Load the main application training data
df = pd.read_csv('application_train.csv')
print(f'Dataset shape: {df.shape}')
print(f'Target distribution:\n{df["TARGET"].value_counts(normalize=True)}')
df.head()

print(">>> Starting Cell 2...", flush=True)
# Basic dataset info
print(f'Number of features: {df.shape[1] - 1}')
print(f'Number of samples: {df.shape[0]}')
print(f'\nTarget class counts:')
print(df['TARGET'].value_counts())
print(f'\nClass imbalance ratio: {df["TARGET"].value_counts()[0] / df["TARGET"].value_counts()[1]:.2f}:1')

print(">>> Starting Cell 3...", flush=True)
# Check missing values
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing %', ascending=False)
print(f'Features with missing values: {len(missing_df)} out of {df.shape[1]}')
print(missing_df.head(20))

print(">>> Starting Cell 4...", flush=True)
# Drop columns with more than 40% missing values
# Rationale: columns with too many missing values provide unreliable signal
# and imputation on >40% missing data introduces too much noise.
threshold = 0.4
cols_to_drop = missing_pct[missing_pct > threshold * 100].index.tolist()
print(f'Dropping {len(cols_to_drop)} columns with >{threshold*100:.0f}% missing values')
df = df.drop(columns=cols_to_drop)
print(f'Remaining shape: {df.shape}')

print(">>> Starting Cell 5...", flush=True)
# Fix anomalous values
# DAYS_BIRTH is negative (days before application), convert to positive years
df['AGE_YEARS'] = (-df['DAYS_BIRTH']) / 365.25
# DAYS_EMPLOYED: 365243 is a sentinel for unemployed/retired
df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
df['YEARS_EMPLOYED'] = (-df['DAYS_EMPLOYED']) / 365.25

print(f'Age range: {df["AGE_YEARS"].min():.1f} - {df["AGE_YEARS"].max():.1f} years')
print(f'Anomalous DAYS_EMPLOYED entries: {df["DAYS_EMPLOYED_ANOM"].sum()}')

print(">>> Starting Cell 6...", flush=True)
# Construct useful ratio features
# Credit-to-income ratio: higher ratio may indicate higher risk
df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
# Annuity-to-income ratio: measures monthly payment burden
df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)
# Credit-to-goods ratio: how much more is borrowed relative to goods price
df['CREDIT_GOODS_RATIO'] = df['AMT_CREDIT'] / (df['AMT_GOODS_PRICE'] + 1)
# Income per family member
df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1)

# Age group buckets for interpretability
df['AGE_GROUP'] = pd.cut(df['AGE_YEARS'], bins=[0, 25, 35, 45, 55, 65, 100],
                         labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])

print('Engineered features created successfully.')
print(f'New shape: {df.shape}')

print(">>> Starting Cell 7...", flush=True)
# Identify categorical columns
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f'Categorical columns ({len(cat_cols)}): {cat_cols}')

print(">>> Starting Cell 8...", flush=True)
# Label encode categorical features
# We use label encoding (rather than one-hot) to keep dimensionality manageable
# for this dataset with 100+ features. XGBoost handles label-encoded categoricals well.
# For MLP, the encoded values will be standardized.
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    # Handle NaN by converting to string first
    df[col] = df[col].astype(str)
    le.fit(df[col])  # Will be refit on train only below
    label_encoders[col] = le
    df[col] = le.transform(df[col])

print('Label encoding applied to all categorical columns.')
df.dtypes.value_counts()

print(">>> Starting Cell 9...", flush=True)
# Drop SK_ID_CURR (identifier, not a feature)
if 'SK_ID_CURR' in df.columns:
    df = df.drop(columns=['SK_ID_CURR'])

X = df.drop(columns=['TARGET'])
y = df['TARGET']

# First split: 70% train, 30% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
# Second split: 50/50 of temp -> 15% val, 15% test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
)

print(f'Train: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)')
print(f'Val:   {X_val.shape[0]} ({X_val.shape[0]/len(X)*100:.1f}%)')
print(f'Test:  {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)')
print(f'\nTarget distribution in train: {y_train.value_counts(normalize=True).to_dict()}')

print(">>> Starting Cell 10...", flush=True)
# Impute missing values with median (robust to outliers)
# IMPORTANT: fit on training set only, then transform val and test
imputer = SimpleImputer(strategy='median')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_val = pd.DataFrame(imputer.transform(X_val), columns=X_val.columns, index=X_val.index)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

print(f'Remaining missing values - Train: {X_train.isnull().sum().sum()}, Val: {X_val.isnull().sum().sum()}, Test: {X_test.isnull().sum().sum()}')

print(">>> Starting Cell 11...", flush=True)
# StandardScaler: fit on train only
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns, index=X_val.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

print('StandardScaler fitted on training data and applied to all sets.')
print(f'Train scaled mean (sample): {X_train_scaled.iloc[:, :3].mean().values}')
print(f'Train scaled std  (sample): {X_train_scaled.iloc[:, :3].std().values}')

print(">>> Starting Cell 12...", flush=True)
# Calculate scale_pos_weight for class imbalance
scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]
print(f'scale_pos_weight: {scale_pos_weight:.2f}')

# Baseline model
xgb_baseline = XGBClassifier(
    n_estimators=500,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    use_label_encoder=False
)

# Train with early stopping
xgb_baseline.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=50
)

print(f'\nBest iteration: {xgb_baseline.best_iteration}')

print(">>> Starting Cell 13...", flush=True)
# Plot training vs validation loss
results = xgb_baseline.evals_result()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(results['validation_0']['logloss'], label='Train Loss', linewidth=1.5)
ax.plot(results['validation_1']['logloss'], label='Validation Loss', linewidth=1.5)
ax.set_xlabel('Boosting Rounds', fontsize=12)
ax.set_ylabel('Log Loss', fontsize=12)
ax.set_title('XGBoost: Training vs Validation Loss', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('xgb_train_val_loss.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 14...", flush=True)
# Feature importance plot (top 20)
fig, ax = plt.subplots(figsize=(10, 8))
plot_importance(xgb_baseline, max_num_features=20, importance_type='gain', ax=ax)
ax.set_title('XGBoost Feature Importance (Top 20, by Gain)', fontsize=14)
plt.tight_layout()
plt.savefig('xgb_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 15...", flush=True)
# Compare 3 learning rates: 0.01, 0.1, 0.3
learning_rates = [0.01, 0.1, 0.3]
lr_results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for i, lr in enumerate(learning_rates):
    model = XGBClassifier(
        n_estimators=2000,
        learning_rate=lr,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        early_stopping_rounds=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        use_label_encoder=False
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False
    )
    
    res = model.evals_result()
    lr_results[lr] = {
        'model': model,
        'best_iteration': model.best_iteration,
        'train_loss': res['validation_0']['logloss'],
        'val_loss': res['validation_1']['logloss']
    }
    
    axes[i].plot(res['validation_0']['logloss'], label='Train', linewidth=1.2)
    axes[i].plot(res['validation_1']['logloss'], label='Val', linewidth=1.2)
    axes[i].set_title(f'LR = {lr} (best iter: {model.best_iteration})', fontsize=12)
    axes[i].set_xlabel('Boosting Rounds')
    if i == 0:
        axes[i].set_ylabel('Log Loss')
    axes[i].legend()
    
    y_val_pred = model.predict(X_val)
    print(f'LR={lr}: Best iter={model.best_iteration}, '
          f'Val F1={f1_score(y_val, y_val_pred):.4f}, '
          f'Val Acc={accuracy_score(y_val, y_val_pred):.4f}')

plt.suptitle('Effect of Learning Rate on XGBoost Training', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('xgb_learning_rate_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 16...", flush=True)
# Hyperparameter search space
param_dist_xgb = {
    'max_depth': [3, 4, 5, 6, 7, 8],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [200, 300, 500],
    'subsample': [0.6, 0.7, 0.8, 0.9],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
    'reg_alpha': [0, 0.01, 0.1, 1.0],
    'reg_lambda': [0.5, 1.0, 2.0, 5.0],
}

xgb_search = RandomizedSearchCV(
    XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        use_label_encoder=False
    ),
    param_distributions=param_dist_xgb,
    n_iter=15,
    scoring='f1',
    cv=3,
    random_state=RANDOM_STATE,
    verbose=1,
    n_jobs=1
)

xgb_search.fit(X_train, y_train)

print(f'\nBest params: {xgb_search.best_params_}')
print(f'Best CV F1 score: {xgb_search.best_score_:.4f}')

print(">>> Starting Cell 17...", flush=True)
# Train final GBDT model with best params + early stopping
best_xgb_params = xgb_search.best_params_
best_xgb_params['n_estimators'] = 1000  # allow more trees with early stopping

xgb_final = XGBClassifier(
    **best_xgb_params,
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    use_label_encoder=False
)

start_time_xgb = time.time()
xgb_final.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=50
)
xgb_train_time = time.time() - start_time_xgb
print(f'\nXGBoost training time: {xgb_train_time:.2f}s')
print(f'Best iteration: {xgb_final.best_iteration}')

print(">>> Starting Cell 18...", flush=True)
# Evaluate on validation set
y_val_pred_xgb = xgb_final.predict(X_val)
y_val_proba_xgb = xgb_final.predict_proba(X_val)[:, 1]

print('=== XGBoost Validation Results ===')
print(classification_report(y_val, y_val_pred_xgb, target_names=['Repay (0)', 'Default (1)']))
print(f'AUC-PR: {average_precision_score(y_val, y_val_proba_xgb):.4f}')
print(f'ROC-AUC: {roc_auc_score(y_val, y_val_proba_xgb):.4f}')

print(">>> Starting Cell 19...", flush=True)
# Baseline MLP using scaled data
mlp_baseline = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=200,
    batch_size=256,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=15,
    random_state=RANDOM_STATE,
    verbose=True
)

mlp_baseline.fit(X_train_scaled, y_train)
print(f'\nTraining converged after {mlp_baseline.n_iter_} iterations')
print(f'Final training loss: {mlp_baseline.loss_:.4f}')

print(">>> Starting Cell 20...", flush=True)
# Plot training loss curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(mlp_baseline.loss_curve_, label='Training Loss', linewidth=1.5)
if hasattr(mlp_baseline, 'validation_scores_'):
    ax2 = ax.twinx()
    ax2.plot(mlp_baseline.validation_scores_, label='Validation Score', color='orange', linewidth=1.5)
    ax2.set_ylabel('Validation Accuracy', fontsize=12)
    ax2.legend(loc='center right', fontsize=11)
ax.set_xlabel('Iterations', fontsize=12)
ax.set_ylabel('Training Loss', fontsize=12)
ax.set_title('MLP: Training Loss Curve', fontsize=14)
ax.legend(loc='center left', fontsize=11)
plt.tight_layout()
plt.savefig('mlp_loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 21...", flush=True)
# Compare different architectures
architectures = [
    (64,),
    (128, 64),
    (256, 128, 64)
]
arch_results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for i, arch in enumerate(architectures):
    model = MLPClassifier(
        hidden_layer_sizes=arch,
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        max_iter=200,
        batch_size=256,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
        verbose=False
    )
    model.fit(X_train_scaled, y_train)
    
    y_val_pred = model.predict(X_val_scaled)
    val_f1 = f1_score(y_val, y_val_pred)
    val_acc = accuracy_score(y_val, y_val_pred)
    
    arch_results[str(arch)] = {
        'model': model,
        'val_f1': val_f1,
        'val_acc': val_acc,
        'n_iter': model.n_iter_
    }
    
    axes[i].plot(model.loss_curve_, linewidth=1.2)
    axes[i].set_title(f'Arch: {arch}\nF1={val_f1:.4f}, Iters={model.n_iter_}', fontsize=11)
    axes[i].set_xlabel('Iterations')
    if i == 0:
        axes[i].set_ylabel('Training Loss')
    
    print(f'Architecture {str(arch):20s}: Val F1={val_f1:.4f}, Val Acc={val_acc:.4f}, Iters={model.n_iter_}')

plt.suptitle('Effect of Network Architecture on MLP Training', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('mlp_architecture_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 22...", flush=True)
# Compare relu vs tanh
activations = ['relu', 'tanh']

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for i, act in enumerate(activations):
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation=act,
        solver='adam',
        learning_rate_init=0.001,
        max_iter=200,
        batch_size=256,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
        verbose=False
    )
    model.fit(X_train_scaled, y_train)
    
    y_val_pred = model.predict(X_val_scaled)
    val_f1 = f1_score(y_val, y_val_pred)
    
    axes[i].plot(model.loss_curve_, linewidth=1.2)
    axes[i].set_title(f'Activation: {act} | F1={val_f1:.4f}', fontsize=12)
    axes[i].set_xlabel('Iterations')
    if i == 0:
        axes[i].set_ylabel('Training Loss')
    
    print(f'Activation={act}: Val F1={val_f1:.4f}, Iters={model.n_iter_}')

plt.suptitle('Effect of Activation Function on MLP', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('mlp_activation_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 23...", flush=True)
# Compare learning rates: 0.001, 0.01, 0.1
mlp_lrs = [0.001, 0.01, 0.1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

for i, lr in enumerate(mlp_lrs):
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        learning_rate_init=lr,
        max_iter=300,
        batch_size=256,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE,
        verbose=False
    )
    model.fit(X_train_scaled, y_train)
    
    y_val_pred = model.predict(X_val_scaled)
    val_f1 = f1_score(y_val, y_val_pred)
    
    axes[i].plot(model.loss_curve_, linewidth=1.2)
    axes[i].set_title(f'LR = {lr} | F1={val_f1:.4f}', fontsize=12)
    axes[i].set_xlabel('Iterations')
    if i == 0:
        axes[i].set_ylabel('Training Loss')
    
    print(f'LR={lr}: Val F1={val_f1:.4f}, Iters={model.n_iter_}')

plt.suptitle('Effect of Learning Rate on MLP', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('mlp_learning_rate_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 24...", flush=True)
# Hyperparameter search for MLP
param_dist_mlp = {
    'hidden_layer_sizes': [(64,), (128,), (128, 64), (256, 128), (256, 128, 64)],
    'activation': ['relu', 'tanh'],
    'learning_rate_init': [0.0005, 0.001, 0.005, 0.01],
    'batch_size': [128, 256, 512],
    'alpha': [0.0001, 0.001, 0.01],  # L2 regularization
}

mlp_search = RandomizedSearchCV(
    MLPClassifier(
        solver='adam',
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=RANDOM_STATE
    ),
    param_distributions=param_dist_mlp,
    n_iter=15,
    scoring='f1',
    cv=3,
    random_state=RANDOM_STATE,
    verbose=1,
    n_jobs=-1
)

mlp_search.fit(X_train_scaled, y_train)

print(f'\nBest params: {mlp_search.best_params_}')
print(f'Best CV F1 score: {mlp_search.best_score_:.4f}')

print(">>> Starting Cell 25...", flush=True)
# Train final MLP with best params
best_mlp_params = mlp_search.best_params_

mlp_final = MLPClassifier(
    **best_mlp_params,
    solver='adam',
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
    random_state=RANDOM_STATE,
    verbose=True
)

start_time_mlp = time.time()
mlp_final.fit(X_train_scaled, y_train)
mlp_train_time = time.time() - start_time_mlp

print(f'\nMLP training time: {mlp_train_time:.2f}s')
print(f'Converged after {mlp_final.n_iter_} iterations')

print(">>> Starting Cell 26...", flush=True)
# Plot final MLP loss curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(mlp_final.loss_curve_, label='Training Loss', linewidth=1.5)
ax.set_xlabel('Iterations', fontsize=12)
ax.set_ylabel('Training Loss', fontsize=12)
ax.set_title('Final MLP: Training Loss Curve', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('mlp_final_loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 27...", flush=True)
y_val_pred_mlp = mlp_final.predict(X_val_scaled)
y_val_proba_mlp = mlp_final.predict_proba(X_val_scaled)[:, 1]

print('=== MLP Validation Results ===')
print(classification_report(y_val, y_val_pred_mlp, target_names=['Repay (0)', 'Default (1)']))
print(f'AUC-PR: {average_precision_score(y_val, y_val_proba_mlp):.4f}')
print(f'ROC-AUC: {roc_auc_score(y_val, y_val_proba_mlp):.4f}')

print(">>> Starting Cell 28...", flush=True)
# Evaluate both models on the held-out TEST set
# XGBoost
y_test_pred_xgb = xgb_final.predict(X_test)
y_test_proba_xgb = xgb_final.predict_proba(X_test)[:, 1]

# MLP
y_test_pred_mlp = mlp_final.predict(X_test_scaled)
y_test_proba_mlp = mlp_final.predict_proba(X_test_scaled)[:, 1]

def compute_metrics(y_true, y_pred, y_proba):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'AUC-PR': average_precision_score(y_true, y_proba),
        'ROC-AUC': roc_auc_score(y_true, y_proba)
    }

xgb_metrics = compute_metrics(y_test, y_test_pred_xgb, y_test_proba_xgb)
mlp_metrics = compute_metrics(y_test, y_test_pred_mlp, y_test_proba_mlp)

# Summary comparison table
comparison_df = pd.DataFrame({
    'XGBoost (GBDT)': xgb_metrics,
    'MLP': mlp_metrics
})
comparison_df['Difference'] = comparison_df['XGBoost (GBDT)'] - comparison_df['MLP']
print('\n=== Test Set Comparison ===')
print(comparison_df.round(4).to_string())

print(">>> Starting Cell 29...", flush=True)
# Visualize comparison
fig, ax = plt.subplots(figsize=(10, 6))
metrics_names = list(xgb_metrics.keys())
x_pos = np.arange(len(metrics_names))
width = 0.35

bars1 = ax.bar(x_pos - width/2, [xgb_metrics[m] for m in metrics_names], width, label='XGBoost (GBDT)', color='#2196F3', alpha=0.85)
bars2 = ax.bar(x_pos + width/2, [mlp_metrics[m] for m in metrics_names], width, label='MLP', color='#FF9800', alpha=0.85)

ax.set_ylabel('Score', fontsize=12)
ax.set_title('GBDT vs MLP: Test Set Performance Comparison', fontsize=14)
ax.set_xticks(x_pos)
ax.set_xticklabels(metrics_names, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 1)

# Add value labels
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('gbdt_vs_mlp_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 30...", flush=True)
# Training time comparison
print(f'XGBoost training time: {xgb_train_time:.2f} seconds')
print(f'MLP training time:     {mlp_train_time:.2f} seconds')
print(f'Ratio (MLP/XGB):       {mlp_train_time/xgb_train_time:.2f}x')

fig, ax = plt.subplots(figsize=(6, 4))
models = ['XGBoost', 'MLP']
times = [xgb_train_time, mlp_train_time]
colors = ['#2196F3', '#FF9800']
bars = ax.bar(models, times, color=colors, alpha=0.85, width=0.5)
for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
            f'{t:.1f}s', ha='center', va='bottom', fontsize=12)
ax.set_ylabel('Training Time (seconds)', fontsize=12)
ax.set_title('Training Time Comparison', fontsize=14)
plt.tight_layout()
plt.savefig('training_time_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 31...", flush=True)
# Precision-Recall curves for both models
fig, ax = plt.subplots(figsize=(10, 6))

# XGBoost PR curve
prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, y_test_proba_xgb)
ax.plot(rec_xgb, prec_xgb, label=f'XGBoost (AUC-PR={xgb_metrics["AUC-PR"]:.4f})', linewidth=1.5)

# MLP PR curve
prec_mlp, rec_mlp, _ = precision_recall_curve(y_test, y_test_proba_mlp)
ax.plot(rec_mlp, prec_mlp, label=f'MLP (AUC-PR={mlp_metrics["AUC-PR"]:.4f})', linewidth=1.5)

# Baseline
baseline = y_test.sum() / len(y_test)
ax.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.3f})')

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve: GBDT vs MLP', fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('pr_curves_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 32...", flush=True)
# Side-by-side confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, y_pred, title in zip(axes,
                              [y_test_pred_xgb, y_test_pred_mlp],
                              ['XGBoost (GBDT)', 'MLP']):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Repay', 'Default'],
                yticklabels=['Repay', 'Default'])
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'{title} Confusion Matrix', fontsize=13)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()

print(">>> Starting Cell 33...", flush=True)
# Final summary
summary = comparison_df.copy()
summary.loc['Training Time (s)'] = [xgb_train_time, mlp_train_time, xgb_train_time - mlp_train_time]
print('\n' + '='*60)
print('FINAL MODEL COMPARISON (Test Set)')
print('='*60)
print(summary.round(4).to_string())
print('='*60)

print(">>> Starting Cell 34...", flush=True)
# Save comparison table as a styled figure
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
table_data = summary.round(4).reset_index()
table_data.columns = ['Metric', 'XGBoost (GBDT)', 'MLP', 'Difference']

table = ax.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    cellLoc='center',
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.5)

# Style header
for j in range(len(table_data.columns)):
    table[0, j].set_facecolor('#4472C4')
    table[0, j].set_text_props(color='white', fontweight='bold')

ax.set_title('GBDT vs MLP: Final Comparison', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('final_comparison_table.png', dpi=150, bbox_inches='tight')
plt.show()

