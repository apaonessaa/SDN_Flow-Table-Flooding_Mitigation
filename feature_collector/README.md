# **README**

Benign traffic PCAP:

- [CIC-IDS-2017-Dataset/Monday-WorkingHours.pcap](https://github.com/rokibulroni/CIC-IDS-2017-Dataset/tree/f2ec6ceca5be291ae607931423568d23e22b393c/PCAPs)

## Build the traffic 

Splitting by scenarios:

```bash
cat <<'EOF' | bash
#!/bin/bash

PROJECT="$(pwd)" 

python3 "$PROJECT/utils/pcap/split_pcap_sessions.py" --input "$PROJECT/../Monday-WorkingHours.pcap" --outdir "$PROJECT/feature_collector/pcaps/scenarios" --segment-seconds 600
EOF
```

Remapping & splitting by hosts:

```bash
cat <<'EOF' | bash
#!/bin/bash

PROJECT="$(pwd)"

for SCENARIO_DIR in "$PROJECT"/feature_collector/pcaps/scenarios/*.pcap; do
    SCENARIO=$(basename "$SCENARIO_DIR" .pcap)
    mkdir -p "$PROJECT/feature_collector/pcaps/traffics/$SCENARIO/"
done

for SCENARIO_DIR in "$PROJECT"/feature_collector/pcaps/traffics/*/; do
    SCENARIO=$(basename "$SCENARIO_DIR")
    python3 "$PROJECT/utils/pcap/remap_split_by_host_pcap.py" \
        "$PROJECT/feature_collector/pcaps/scenarios/$SCENARIO.pcap" \
        "$PROJECT/feature_collector/pcaps/traffics/$SCENARIO/traffic" \
        -n 14 -d 7
done
EOF
```

## Start the Feature Collector

```bash
sudo python3 simulation.py
```

---
