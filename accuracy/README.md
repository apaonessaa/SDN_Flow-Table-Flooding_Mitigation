# README

## Misura dei tempi di inferenza

```bash
(utils) $ python3 measure_inference_time.py
```

## Offline sweep

```bash
(accuracy) $ python3 sweep_ftf_threshold.py --subdir 2_100 --expected-acc 0.89
```

## Replay pipeline

```bash
(accuracy) $ python3 replay_pipeline.py --mfr-subdir 2 --ftf-subdir 2_100 --mfr-expected-acc 0.98
```

## Campagna online
```bash
(accuracy) $ sudo python3 run_tau_sweep.py
(accuracy) $ python3 analyze_sweep.py
```