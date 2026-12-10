import pandas as pd

DATASET_FTF_COLUMNS = [
    "payload_entropy_mean", "payload_entropy_cv", "payload_size_entropy",
    "src_ip_entropy", "dst_ip_entropy", "src_mac_entropy", "dst_mac_entropy",
    "c_used", "paf", "ft_psi", "durations_entropy", "pkts_entropy", "bytes_entropy",
    "mean_duration", "cvd", "mean_pkts", "cvp", "mean_bytes", "cvb", 
    "round", "scenario_id", "label", "attack_profile"
]

BEST_FEATURES = ['src_ip_entropy','src_mac_entropy','payload_entropy_cv',
        'mean_pkts', 'bytes_entropy', 'mean_bytes', 
        'durations_entropy', 'pkts_entropy', 'dst_ip_entropy',
        'ft_psi', 'payload_size_entropy', 'payload_entropy_mean']
cols = BEST_FEATURES[:]+["round","scenario_id","label","attack_profile"]
ncols = len(BEST_FEATURES)
pd.read_csv('dataset_ftf_2_100.csv', usecols=DATASET_FTF_COLUMNS)[cols].to_csv(f'dataset_ftf_2_100_top{ncols}.csv', index=False)

BEST_FEATURES = ['src_ip_entropy','src_mac_entropy','payload_entropy_cv',
        'mean_pkts', 'bytes_entropy', 'mean_bytes', 
        'durations_entropy', 'dst_ip_entropy']
cols = BEST_FEATURES[:]+["round","scenario_id","label","attack_profile"]
ncols = len(BEST_FEATURES)
pd.read_csv('dataset_ftf_2_100.csv', usecols=DATASET_FTF_COLUMNS)[cols].to_csv(f'dataset_ftf_2_100_top{ncols}.csv', index=False)

BEST_FEATURES = ['src_ip_entropy','src_mac_entropy','mean_pkts','bytes_entropy']
cols = BEST_FEATURES[:]+["round","scenario_id","label","attack_profile"]
ncols = len(BEST_FEATURES)
pd.read_csv('dataset_ftf_2_100.csv', usecols=DATASET_FTF_COLUMNS)[cols].to_csv(f'dataset_ftf_2_100_top{ncols}.csv', index=False)