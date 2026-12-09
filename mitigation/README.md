# **README**

**FTFMController** with mitigation modules:

- Feature Extractor
- TempBERT architecture

```bash
# Run FTFM Controller
$ FLOW_TABLE_SIZE=250 IDLE_TIMEOUT=5 HARD_TIMEOUT=10 LOG_LEVEL=DEBUG ryu-manager --verbose --observe-links ftfm_controller.py

# Run Test net
$ python3 testnet.py
```
