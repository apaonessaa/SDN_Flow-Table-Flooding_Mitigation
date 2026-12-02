"""
FeatBERT tuning + training (versione resiliente a crash / OOM)

One token per feature: T_j = b_j + x_j * W_j (Linear(1, d) separate for each feature,
Gorishniy et al., 2021, §3.3) with a [CLS] token in the first position.
Encoder BERT (HuggingFace).
"""
import time
import gc
import json
import queue
import multiprocessing as mp
import joblib
import optuna
from optuna.trial import TrialState
from sklearn.metrics import f1_score
from tqdm import tqdm
from transformers import BertConfig, BertForSequenceClassification

# Modules loader
import sys
import os
current = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(current)
sys.path.append(root)

from utils import *
from mitigation.tempbert_arch import *

torch.manual_seed(RANDOM_SEED)

optuna.logging.set_verbosity(optuna.logging.WARNING)

_FINISHED = (TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL)

class FeatureTokenizer(nn.Module):
    """T_j = b_j + x_j * W_j: Linear(1, d) per feature, [CLS] in pos 0."""
    def __init__(self, n_features, d):
        super().__init__()
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        self.proj = nn.ModuleList([nn.Linear(1, d) for _ in range(n_features)])
        init_uniform_(self.cls, *[t for lin in self.proj for t in (lin.weight, lin.bias)], fan_in=d)

    def forward(self, x):                                                   # x: (B, F)
        h = torch.stack([lin(x[:, j:j + 1]) for j, lin in enumerate(self.proj)], dim=1)   # (B, F, d)
        return torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)       # (B, F+1, d)

class FeatBert(nn.Module):
    def __init__(self, n_feat, params):
        super().__init__()
        config = self._build_bert_config(n_feat, params)
        self.tokenizer = FeatureTokenizer(n_feat, config.hidden_size)
        self.bert = BertForSequenceClassification(config)
        self.bert.bert.embeddings = nn.Identity()       # no BertEmbeddings (LayerNorm, positions)

    def forward(self, x):                                                   # x: (B, F) scalato
        h = self.bert.bert.encoder(self.tokenizer(x)).last_hidden_state     # (B, F+1, d)
        return self.bert.classifier(self.bert.dropout(self.bert.bert.pooler(h)))   # pooler sul [CLS]

    def _build_bert_config(self, n_features, params):
        return BertConfig(
            vocab_size=1,                                   # not used: continuous feature
            hidden_size=params['num_attention_heads']*params['head_dim'],
            num_hidden_layers=params['num_hidden_layers'],
            num_attention_heads=params['num_attention_heads'],
            intermediate_size=params['intermediate_size'],
            hidden_dropout_prob=params['dropout'],
            attention_probs_dropout_prob=params['dropout'],
            max_position_embeddings=n_features+1,         # not used: BertEmbeddings saved
            type_vocab_size=1,
            num_labels=2,
        )


def _sample_params(trial):
    return {
        'num_attention_heads': trial.suggest_categorical('num_attention_heads', NUM_ATTENTION_HEADS),
        'head_dim': trial.suggest_categorical('head_dim', HEAD_DIM),
        'num_hidden_layers': trial.suggest_int('num_hidden_layers', NUM_HIDDEN_LAYERS[0], NUM_HIDDEN_LAYERS[1]),
        'intermediate_size': trial.suggest_categorical('intermediate_size', INTERMEDIATE_SIZE),
        'dropout': trial.suggest_float('dropout', DROPOUT[0], DROPOUT[1]),
        'learning_rate': trial.suggest_float('learning_rate', LEARNING_RATE[0], LEARNING_RATE[1], log=True),
        'weight_decay': trial.suggest_float('weight_decay', WEIGHT_DECAY[0], WEIGHT_DECAY[1], log=True),
        'batch_size': trial.suggest_categorical('batch_size', BATCH_SIZE),
    }


def _cv_worker(params, X_train, y_train, splits, n_features, q):
    """Eseguita in un sottoprocesso: CV completa, un messaggio in coda per ogni fold."""
    try:
        torch.manual_seed(RANDOM_SEED)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr, X_va = X_train.iloc[tr_idx].values, X_train.iloc[va_idx].values
            y_tr, y_va = y_train.iloc[tr_idx].values, y_train.iloc[va_idx].values

            x_tr, x_va, _ = scale_features(X_tr, X_va)
            model, f1 = fit_feat(params, x_tr, y_tr, x_va, y_va,
                                 n_features, BERT_CV_EPOCHS, BERT_CV_PATIENCE)
            q.put(("fold", fold_idx, float(f1)))

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        q.put(("done", None, None))
    except BaseException as e:  # eccezioni Python (es. CUDA OOM): comunicate al padre
        q.put(("error", type(e).__name__, str(e)))


def _run_cv_isolated(trial, params, X_train, y_train, splits, n_features):
    """
    Esegue la CV in un sottoprocesso (spawn). Ritorna (state, scores, info) con
    state in {"done", "pruned", "failed"}.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_cv_worker,
                    args=(params, X_train, y_train, splits, n_features, q))
    p.start()

    scores, state, info = [], None, ""
    while state is None:
        try:
            kind, a, b = q.get(timeout=5)
        except queue.Empty:
            if p.is_alive():
                continue
            # processo morto senza "done": ultimo tentativo di svuotare la coda, poi e' un kill
            try:
                kind, a, b = q.get(timeout=2)
            except queue.Empty:
                state, info = "failed", f"processo terminato (exitcode={p.exitcode}; -9 = OOM killer)"
                break

        if kind == "fold":
            scores.append(b)
            trial.set_user_attr('fold_scores', [round(s, 6) for s in scores])
            trial.report(float(np.mean(scores)), step=a)
            if trial.should_prune():
                state = "pruned"
        elif kind == "done":
            state = "done"
        elif kind == "error":
            state, info = "failed", f"{a}: {b}"

    if state in ("pruned", "failed") and p.is_alive():
        p.terminate()
    p.join(timeout=15)
    if p.is_alive():
        p.kill()
        p.join()
    return state, scores, info


def _checkpoint(study, trials_csv, best_params_path):
    """Salva su disco lo stato corrente: tabella dei trial + best params parziali."""
    if trials_csv:
        try:
            save_trials_csv(study, trials_csv)
        except Exception as e:
            print(f"[FeatBERT] Salvataggio trials_csv fallito: {e}")
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if completed and best_params_path:
        try:
            with open(best_params_path, "w") as f:
                json.dump({"best_value": study.best_value, "best_params": study.best_params,
                           "n_complete": len(completed)}, f, indent=2)
        except Exception as e:
            print(f"[FeatBERT] Salvataggio best params parziali fallito: {e}")


def tune_featBERT(X_train, y_train, groups_train, profiles_train, plots_dir=None,
                  trials_csv=None, storage_path=None, best_params_path=None):
    """
    storage_path:     file .db SQLite dello study (consigliato: uno per dataset). Abilita la ripresa.
    best_params_path: JSON aggiornato a ogni trial con i best params parziali.
    """
    splits = make_group_kfold_splits(X_train, groups_train, profiles_train)
    n_features = X_train.shape[1]

    storage = f"sqlite:///{storage_path}" if storage_path else None
    study = optuna.create_study(
        direction='maximize', study_name='feat_bert_tuning',
        storage=storage, load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )

    n_done = sum(t.state in _FINISHED for t in study.trials)
    # seed diverso a ogni ripresa, altrimenti il sampler rigenererebbe gli stessi punti iniziali
    study.sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED + n_done)

    remaining = max(N_TRIALS - n_done, 0)
    if n_done:
        print(f"[FeatBERT] Ripresa dello study: {n_done} trial gia' conclusi, ne mancano {remaining}.")

    pbar = tqdm(total=N_TRIALS, initial=n_done, desc="FeatBERT tuning")
    trial = None
    try:
        for _ in range(remaining):
            trial = study.ask()
            params = _sample_params(trial)

            state, scores, info = _run_cv_isolated(trial, params, X_train, y_train, splits, n_features)

            if state == "done":
                study.tell(trial, float(np.mean(scores)))
            elif state == "pruned":
                study.tell(trial, state=TrialState.PRUNED)
            else:
                print(f"\n[FeatBERT] Trial {trial.number} fallito ({info}). Params: {params}")
                # Opzionale: study.tell(trial, 0.0) insegna al TPE ad evitare le config che vanno in OOM.
                study.tell(trial, state=TrialState.FAIL)
            trial = None

            pbar.update(1)
            _checkpoint(study, trials_csv, best_params_path)
    except KeyboardInterrupt:
        print("\n[FeatBERT] Tuning interrotto: uso i best params trovati finora.")
        if trial is not None:
            try:
                study.tell(trial, state=TrialState.FAIL)
            except Exception:
                pass
    finally:
        pbar.close()
        _checkpoint(study, trials_csv, best_params_path)

    n_complete = sum(t.state == TrialState.COMPLETE for t in study.trials)
    if n_complete == 0:
        raise RuntimeError("Nessun trial completato: impossibile ricavare i best params.")

    if plots_dir:
        try:
            save_study_plots(study, "FeatBERT", plots_dir)
        except Exception as e:
            print(f"[FeatBERT] Salvataggio plot fallito: {e}")

    print(f"\n[FeatBERT] Trial completati: {n_complete}/{len(study.trials)}")
    print(f"[FeatBERT] Miglior F1 medio in CV: {study.best_value:.4f}")
    print(f"[FeatBERT] Migliori parametri: {study.best_params}")
    return study.best_params

def train_featBERT(X_train, X_val, X_test, y_train, y_val, y_test, results, best_params, features, model_dir: str, label: str=''):
    n_features = X_train.shape[1]

    x_tr, x_va, x_te, scaler = scale_features(X_train.values, X_val.values, X_test.values)

    t0 = time.time()
    model, _ = fit_feat(best_params, x_tr, y_train.values, x_va, y_val.values,
                        n_features, BERT_FINAL_EPOCHS, BERT_FINAL_PATIENCE)
    elapsed = time.time() - t0

    y_pred = predict_feat(model, x_te)
    evaluate("FeatBERT", y_test, y_pred, results, elapsed)

    ## F1-score permutation importance
    importances = permutation_importance(
        lambda X: predict_feat(model, X), x_te, y_test.values, features
    )
    print(importances.sort_values(ascending=False))
  
    out_dir = os.path.join(model_dir, "feat_bert")
    os.makedirs(out_dir, exist_ok=True)

    save_importances_csv(importances, os.path.join(out_dir, "feature_importance.csv"), model_name=f"FeatBERT{label}")

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    joblib.dump({"scaler": scaler, "params": best_params, "n_features": n_features, "features": features},
                os.path.join(out_dir, "meta.joblib"))
    print(f"Model path: {out_dir}")

    return model

"""
Utilities
"""
def fit_feat(params, x_tr, y_tr, x_va, y_va, n_features, epochs, patience):
    return fit_model(lambda: FeatBert(n_features, params),
                     (x_tr,), y_tr, (x_va,), y_va, params, epochs, patience)

def predict_feat(model, x):
    return predict_model(model, (x,))