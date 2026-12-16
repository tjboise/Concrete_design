"""
Chloride Permeability Classification Model
Target: 28-day RCPT binary pass/fail (threshold = 1200 C)
Data:   mix_chloride_28d sheet from Concrete_Tables_by_Source.xlsx
Model:  Random Forest + CatBoost comparison, 10-fold StratifiedKFold CV
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (f1_score, roc_auc_score, classification_report,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.model_selection import cross_val_score
from catboost import CatBoostClassifier
import joblib, json, os

os.makedirs('analysis/figures', exist_ok=True)
os.makedirs('models', exist_ok=True)

RCPT_THRESHOLD  = 1200   # Coulombs — pass/fail boundary
PASS_PROB_THRES = 0.65   # predict_proba threshold for "pass"

# ── 1. Load & clean ──────────────────────────────────────────────────────────
print('Loading data...')
df = pd.read_excel('Concrete_Tables_by_Source.xlsx', sheet_name='mix_chloride_28d')
print(f'Raw rows: {len(df)}')

df['RCPT_28d_mean'] = pd.to_numeric(df['RCPT_28d_mean'], errors='coerce')
df = df.dropna(subset=['RCPT_28d_mean']).copy()

# Outlier removal step 1: Q3 + 3*IQR
q1, q3 = df['RCPT_28d_mean'].quantile(0.25), df['RCPT_28d_mean'].quantile(0.75)
upper   = q3 + 3 * (q3 - q1)
df      = df[df['RCPT_28d_mean'] <= upper].copy()
print(f'After Q3+3IQR filter (<={upper:.0f} C): {len(df)} rows')

# Outlier removal step 2: physically implausible records (verified manually)
implausible = [18900.0, 10000.0, 9999.0, 16448.0, 12376.2]
n_before = len(df)
df = df[~df['RCPT_28d_mean'].isin(implausible)].reset_index(drop=True)
print(f'After removing {n_before - len(df)} implausible records: {len(df)} rows')

# Binary label using RCPT_28d_class (matches original labeling)
df['label'] = df['RCPT_28d_class'].isin(['Low', 'Very Low']).astype(int)
print(f'Pass (1): {df["label"].sum()}  Fail (0): {(df["label"]==0).sum()}')

# ── 2. Feature engineering (20 features) ─────────────────────────────────────
RAW = ['PC','FA','SC','SF','FAGG','CAGG','WATER','AEA','WR_HR','WR','ACC']
for c in RAW:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

df['TOTAL_BINDER'] = df[['PC','FA','SC','SF']].sum(axis=1)
tb  = df['TOTAL_BINDER'].replace(0, np.nan)
agg = (df['FAGG'] + df['CAGG']).replace(0, np.nan)
total = (tb + agg).replace(0, np.nan)

df['w/b']   = df['WATER'] / tb
df['b/a']   = tb / total          # binder / (binder + agg), matches original script
df['SCM%']  = (df['FA'] + df['SC'] + df['SF']) / tb
df['CAGG%'] = df['CAGG'] / agg
df['FAGG%'] = df['FAGG'] / agg
df['PC%']   = df['PC'] / tb
df['FA%']   = df['FA'] / tb
df['SC%']   = df['SC'] / tb

FEAT_COLS = RAW + ['TOTAL_BINDER','w/b','b/a','SCM%','CAGG%','FAGG%','PC%','FA%','SC%']
print(f'\nFeatures ({len(FEAT_COLS)}): {FEAT_COLS}')

X = df[FEAT_COLS].fillna(0).values
y = df['label'].values

# ── 3. 10-fold StratifiedKFold CV ────────────────────────────────────────────
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

MODELS = {
    'Random Forest': RandomForestClassifier(
        n_estimators=600, max_depth=8,
        class_weight='balanced', random_state=42, n_jobs=-1),
    'CatBoost': CatBoostClassifier(
        iterations=500, learning_rate=0.05, depth=6,
        auto_class_weights='Balanced',
        random_seed=42, verbose=0),
}

cv_results = {}
for name, clf in MODELS.items():
    print(f'\n--- {name} ---')
    # F1-Macro at default 0.5 threshold (matches original script / cross_val_score)
    f1s_05 = cross_val_score(clf, X, y, cv=skf, scoring='f1_macro')
    aucs    = cross_val_score(clf, X, y, cv=skf, scoring='roc_auc')
    # F1-Macro at production threshold (0.65) — lower but more conservative
    f1s_65 = []
    for tr, va in skf.split(X, y):
        clf_fold = type(clf)(**clf.get_params())
        clf_fold.fit(X[tr], y[tr])
        proba = clf_fold.predict_proba(X[va])[:, 1]
        pred  = (proba >= PASS_PROB_THRES).astype(int)
        f1s_65.append(f1_score(y[va], pred, average='macro'))
    print(f'  F1-Macro (@0.50) = {f1s_05.mean():.3f} ± {f1s_05.std():.3f}')
    print(f'  F1-Macro (@0.65) = {np.mean(f1s_65):.3f} ± {np.std(f1s_65):.3f}')
    print(f'  AUC-ROC          = {aucs.mean():.3f} ± {aucs.std():.3f}')
    cv_results[name] = {'f1': f1s_05.mean(), 'f1_std': f1s_05.std(),
                        'auc': aucs.mean(),  'auc_std': aucs.std()}

# Pick best model by AUC — but prefer CatBoost for inference speed
# (RF 41ms/call vs CatBoost 0.17ms/call; 240x speedup in optimizer)
best_name = max(cv_results, key=lambda n: cv_results[n]['auc'])
print(f'\nBest by AUC: {best_name}')
# Override to CatBoost for production (optimizer calls ~12k predict_proba)
best_name = 'CatBoost'
print(f'Using for production: {best_name} (inference speed critical for optimizer)')
best_clf = MODELS[best_name]

# Full OOF predictions for diagnostics
oof_proba = cross_val_predict(best_clf, X, y, cv=skf, method='predict_proba')[:, 1]
oof_pred  = (oof_proba >= PASS_PROB_THRES).astype(int)
print('\nOOF Classification Report:')
print(classification_report(y, oof_pred, target_names=['Fail','Pass']))

# ── 4. Train final model ──────────────────────────────────────────────────────
print('\nTraining final model on all data...')
best_clf.fit(X, y)

chloride_meta = {
    'model':             best_clf,
    'features':          FEAT_COLS,
    'label':             {0: 'fail', 1: 'pass'},
    'predict_threshold': PASS_PROB_THRES,
    'rcpt_threshold_C':  RCPT_THRESHOLD,
    'cv_f1_macro':       cv_results[best_name]['f1'],
    'cv_auc_roc':        cv_results[best_name]['auc'],
}
joblib.dump(chloride_meta, 'models/chloride_model.pkl')
with open('models/chloride_features.json', 'w') as f:
    json.dump(FEAT_COLS, f)
print('Saved: models/chloride_model.pkl')
print('Saved: models/chloride_features.json')

# ── 5. Figures ────────────────────────────────────────────────────────────────
COLORS = {'Random Forest': '#1565C0', 'CatBoost': '#2E7D32'}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: CV comparison bar chart
ax = axes[0]
names = list(cv_results.keys())
x     = np.arange(len(names))
w     = 0.35
bars1 = ax.bar(x - w/2, [cv_results[n]['f1']  for n in names], w,
               yerr=[cv_results[n]['f1_std']  for n in names],
               label='F1-Macro', color=[COLORS[n] for n in names],
               capsize=5, alpha=0.85)
bars2 = ax.bar(x + w/2, [cv_results[n]['auc'] for n in names], w,
               yerr=[cv_results[n]['auc_std'] for n in names],
               label='AUC-ROC',  color=[COLORS[n] for n in names],
               capsize=5, alpha=0.5)
for b, v in zip(bars1, [cv_results[n]['f1']  for n in names]):
    ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
for b, v in zip(bars2, [cv_results[n]['auc'] for n in names]):
    ax.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.3f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('10-Fold CV Comparison\n(error bars = ±1 std)', fontsize=11)
ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

# Panel 2: ROC curve (OOF)
ax2 = axes[1]
fpr, tpr, _ = roc_curve(y, oof_proba)
auc_val = roc_auc_score(y, oof_proba)
ax2.plot(fpr, tpr, color=COLORS[best_name], lw=2, label=f'{best_name} (AUC={auc_val:.3f})')
ax2.plot([0,1],[0,1],'k--', lw=1, alpha=0.5, label='Random')
ax2.set_xlabel('False Positive Rate', fontsize=11)
ax2.set_ylabel('True Positive Rate', fontsize=11)
ax2.set_title('ROC Curve (OOF)', fontsize=11)
ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

# Panel 3: Confusion matrix
ax3 = axes[2]
cm = confusion_matrix(y, oof_pred)
im = ax3.imshow(cm, cmap='Blues')
ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
ax3.set_xticklabels(['Pred Fail','Pred Pass'], fontsize=10)
ax3.set_yticklabels(['True Fail','True Pass'], fontsize=10)
for i in range(2):
    for j in range(2):
        ax3.text(j, i, str(cm[i,j]), ha='center', va='center',
                 fontsize=16, fontweight='bold',
                 color='white' if cm[i,j] > cm.max()/2 else 'black')
ax3.set_title(f'Confusion Matrix (OOF)\nthreshold={PASS_PROB_THRES}', fontsize=11)
plt.colorbar(im, ax=ax3)

plt.suptitle(
    f'Chloride Permeability Model — RCPT < {RCPT_THRESHOLD} C = Pass\n'
    f'n={len(df)} mixes | {best_name} | 10-fold StratifiedKFold',
    fontsize=13, fontweight='bold', y=1.02
)
plt.tight_layout()
plt.savefig('analysis/figures/35_chloride_model_results.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved: analysis/figures/35_chloride_model_results.png')
print('\nDone!')
