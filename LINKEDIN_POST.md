# LinkedIn post

Attach the three figures from `assets/` in order.

---

A sensor can be logged "healthy" and still hand you bad data.

I built an open-source audit for traffic count quality and ran it on public data:

📍 20 metro Atlanta arterial count stations, 2025 (FHWA TMAS)
97.1% of expected lane-days were there. Being there didn't make them all clean: 1.2% of reported lane-days raised a flag. (Figure 1)

🚦 38,212 signal detectors in Victoria, Australia, where the controller log ships with the counts
2.0% of "healthy" detector-days still failed a data check, and 22% of all failing days had been logged healthy. One detector reported the same impossible value for 24 straight hours, with zero alarms. (Figure 2)

🌍 Downstream (screening estimate, Atlanta)
Over a full year the flagged hours nearly cancel out (0.04% of volume). On a single approach-day they shift volume by as much as 41% and estimated delay by 23%. If you retime a signal from a few days of counts, which days you pick matters. (Figure 3)

My takeaway for SigOps and municipal reporting: check the device log AND the data, and report flag rates next to completeness.

These are screening flags, not field-verified faults. Code, data sources and limitations:
https://github.com/faysalchowdhoury/atlanta-traffic-sensor-quality-audit

#TrafficEngineering #SignalOperations #DataQuality #ITS #Transportation #OpenSource #Python
