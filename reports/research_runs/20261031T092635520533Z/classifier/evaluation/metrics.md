# XGBoost weather-fusion comparison

proxy/simulation or unverified

| Variant | Accuracy | Macro F1 | Macro precision | Macro recall |
|---|---:|---:|---:|---:|
| visual_only | 0.9964 | 0.9952 | 0.9922 | 0.9983 |
| weather_only | 0.3607 | 0.2596 | 0.4027 | 0.4259 |
| fused | 0.9964 | 0.9949 | 0.9916 | 0.9983 |

Combined features reduce held-out macro F1. Proxy/unverified weather: this does not test genuine event-weather fusion.

Labels are constructed severity rules, not future flood outcomes.