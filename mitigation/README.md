# **README**

**FTFMController** with mitigation modules:

- Feature Extractor
- TempBERT architecture

Define the .env file variable for the FTFM controller:

```bash
FLOW_TABLE_SIZE=300 
IDLE_TIMEOUT=5 
HARD_TIMEOUT=10 
LOG_LEVEL=DEBUG
```

Launch:

```bash
$ set -a
$ source .env
$ ryu-manager --verbose --observe-links ftfm_controller.py
```
