# **README**

**FTFMController** with mitigation modules:

- Feature Extractor
- TempBERT architecture

```bash
# Run FTFM Controller
$ FLOW_TABLE_SIZE=10 IDLE_TIMEOUT=3 HARD_TIMEOUT=4 LOG_LEVEL=DEBUG ryu-manager --verbose --observe-links ftfm_controller.py

# Run Test net
(test) $ python3 testnet.py
```
