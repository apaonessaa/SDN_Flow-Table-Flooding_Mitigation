# **README**

Run the online test campaign for case 1 and case 2, for the aggressive and stealth attack profiles, and set the number of repetitions:

```bash
$ python3 test_online_campaign.py --campaign --cases 1,2 --profiles aggressive,stealth --reps 3 --isolate 
```

## Baseline Controller

```txt
/usr/local/lib/python3.8/dist-packages/ryu/app/simple_switch_14.py
```

- [simple_switch_14](https://github.com/faucetsdn/ryu/blob/master/ryu/app/simple_switch_14.py)

## Traffic analysis

```bash
$ python3 utils/analyze_pcaps.py -d "$PROJECT/eviction/pcaps/scenario_016/"
```

---
