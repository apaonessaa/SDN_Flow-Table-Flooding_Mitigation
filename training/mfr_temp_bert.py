"""
TempBERT tuning + training (dataset MFR) - versione resiliente a crash / OOM

One token per round: Linear(F, d) on the feature vector of the round (Zerveas et al., 2021, §3.1),
plus a [CLS] in first position. Random window of W round inside the scenario, with padding mask.
BERT (HuggingFace) encoder.

Difference from the FTF version: the windows do not follow the scenario but the flow key
(flow_key = scenario_id + match_hash, 'keys_*'), while tuning folds are constructed on the scenarios
('groups_train') and on the attack profile.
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


def _sample_params(trial):
    return {
        'window': trial.suggest_categorical('window', WINDOWS),
        'num_attention_heads': trial.suggest_categorical('num_attention_heads', NUM_ATTENTION_HEADS),
        'head_dim': trial.suggest_categorical('head_dim', HEAD_DIM),
        'num_hidden_layers': trial.suggest_int('num_hidden_layers', NUM_HIDDEN_LAYERS[0], NUM_HIDDEN_LAYERS[1]),
        'intermediate_size': trial.suggest_categorical('intermediate_size', INTERMEDIATE_SIZE),
        'dropout': trial.suggest_float('dropout', DROPOUT[0], DROPOUT[1]),
        'learning_rate': trial.suggest_float('learning_rate', LEARNING_RATE[0], LEARNING_RATE[1], log=True),
        'weight_decay': trial.suggest_float('weight_decay', WEIGHT_DECAY[0], WEIGHT_DECAY[1], log=True),
        'batch_size': trial.suggest_categorical('batch_size', BATCH_SIZE),
    }


def _cv_worker(params, X_train, y_train, keys_train, splits, q):
    """Eseguita in un sottoprocesso: CV completa, un messaggio in coda per ogni fold."""
    try:
        torch.manual_seed(RANDOM_SEED)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            X_tr, X_va = X_train.iloc[tr_idx].values, X_train.iloc[va_idx].values
            k_tr, k_va = keys_train.iloc[tr_idx].values, keys_train.iloc[va_idx].values
            y_tr, y_va = y_train.iloc[tr_idx].values, y_train.iloc[va_idx].values

            _, ((s_tr, m_tr), (s_va, m_va)) = prepare_seq(
                X_tr, k_tr, [(X_va, k_va)], params['window'])
            model, f1 = fit_seq(params, s_tr, m_tr, y_tr, s_va, m_va, y_va,
                                BERT_CV_EPOCHS, BERT_CV_PATIENCE)
            q.put(("fold", fold_idx, float(f1)))

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        q.put(("done", None, None))
    except BaseException as e:  # eccezioni Python (es. CUDA OOM): comunicate al padre
        q.put(("error", type(e).__name__, str(e)))


def _run_cv_isolated(trial, params, X_train, y_train, keys_train, splits):
    """
    Esegue la CV in un sottoprocesso (spawn). Ritorna (state, scores, info) con
    state in {"done", "pruned", "failed"}.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_cv_worker,
                    args=(params, X_train, y_train, keys_train, splits, q))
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
            print(f"[TempBERT] Salvataggio trials_csv fallito: {e}")
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    if completed and best_params_path:
        try:
            with open(best_params_path, "w") as f:
                json.dump({"best_value": study.best_value, "best_params": study.best_params,
                           "n_complete": len(completed)}, f, indent=2)
        except Exception as e:
            print(f"[TempBERT] Salvataggio best params parziali fallito: {e}")


def tune_tempBERT(X_train, y_train, groups_train, profiles_train, keys_train, plots_dir=None,
                  trials_csv=None, storage_path=None, best_params_path=None):
    """
    storage_path:     file .db SQLite dello study (consigliato: uno per dataset). Abilita la ripresa.
    best_params_path: JSON aggiornato a ogni trial con i best params parziali.
    trials_csv:       (opzionale) tabella dei trial, aggiornata a ogni trial.
    """
    splits = make_group_kfold_splits(X_train, groups_train, profiles_train)

    storage = f"sqlite:///{storage_path}" if storage_path else None
    study = optuna.create_study(
        direction='maximize', study_name='temp_bert_tuning',
        storage=storage, load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )

    n_done = sum(t.state in _FINISHED for t in study.trials)
    # seed diverso a ogni ripresa, altrimenti il sampler rigenererebbe gli stessi punti iniziali
    study.sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED + n_done)

    remaining = max(N_TRIALS - n_done, 0)
    if n_done:
        print(f"[TempBERT] Ripresa dello study: {n_done} trial gia' conclusi, ne mancano {remaining}.")

    pbar = tqdm(total=N_TRIALS, initial=n_done, desc="TempBERT tuning")
    try:
        for _ in range(remaining):
            trial = study.ask()
            params = _sample_params(trial)

            state, scores, info = _run_cv_isolated(trial, params, X_train, y_train, keys_train, splits)

            if state == "done":
                study.tell(trial, float(np.mean(scores)))
            elif state == "pruned":
                study.tell(trial, state=TrialState.PRUNED)
            else:
                print(f"\n[TempBERT] Trial {trial.number} fallito ({info}). Params: {params}")
                # Opzionale: study.tell(trial, 0.0) insegna al TPE ad evitare le config che vanno in OOM.
                study.tell(trial, state=TrialState.FAIL)

            pbar.update(1)
            _checkpoint(study, trials_csv, best_params_path)
    except KeyboardInterrupt:
        print("\n[TempBERT] Tuning interrotto: uso i best params trovati finora.")
    finally:
        pbar.close()
        _checkpoint(study, trials_csv, best_params_path)

    n_complete = sum(t.state == TrialState.COMPLETE for t in study.trials)
    if n_complete == 0:
        raise RuntimeError("Nessun trial completato: impossibile ricavare i best params.")

    if plots_dir:
        try:
            save_study_plots(study, "TempBERT", plots_dir)
        except Exception as e:
            print(f"[TempBERT] Salvataggio plot fallito: {e}")

    print(f"\n[TempBERT] Trial completati: {n_complete}/{len(study.trials)}")
    print(f"[TempBERT] Miglior F1 medio in CV: {study.best_value:.4f}")
    print(f"[TempBERT] Migliori parametri: {study.best_params}")
    return study.best_params


def train_tempBERT(X_train, X_val, X_test, y_train, y_val, y_test,
              keys_train, keys_val, keys_test, results, best_params, features, model_dir:str, label: str=''):
    scaler, ((s_tr, m_tr), (s_va, m_va), (s_te, m_te)) = prepare_seq(
        X_train.values, keys_train.values,
        [(X_val.values, keys_val.values), (X_test.values, keys_test.values)],
        best_params['window'],
    )

    t0 = time.time()
    model, _ = fit_seq(best_params, s_tr, m_tr, y_train.values, s_va, m_va, y_val.values,
                       BERT_FINAL_EPOCHS, BERT_FINAL_PATIENCE)
    elapsed = time.time() - t0

    y_pred = predict_seq(model, s_te, m_te)
    evaluate(f"TempBERT (W={best_params['window']})", y_test, y_pred, results, elapsed)

    ## F1-score permutation importance
    importances = permutation_importance_seq(
        lambda seq, valid: predict_seq(model, seq, valid), s_te, m_te, y_test.values, features
    )
    print(importances.sort_values(ascending=False))

    out_dir = os.path.join(model_dir, "temp_bert")
    os.makedirs(out_dir, exist_ok=True)
    save_importances_csv(importances, os.path.join(out_dir, "feature_importance.csv"), model_name=f"TempBERT{label}")

    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    joblib.dump({"scaler": scaler, "params": best_params, "features": features},
                os.path.join(out_dir, "meta.joblib"))
    print(f"Model path: {out_dir}")
    return model