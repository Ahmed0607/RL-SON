# Reward Function Design (v2)

## Motivation
In v1 (`Clean5GSiteOutageEnv`), the RL reward optimized hard RLF (`SINR < -6 dB` or `RSRP < -115 dBm`), while the evaluation tables reported 5G broadband QoS outage (`SINR < 3 dB` or `RSRP < -100 dBm`). Additionally, v1 did not include throughput in the reward, which caused PPO v1 to reduce total throughput on `Site2` (`165.6 -> 158.4 Mbps`).

## v2 Reward Formula
At each step $t$, given the outage baseline metrics $(\text{QoS}_0, \overline{\text{SINR}}_0, \text{TP}_0)$ computed at the default healthy configuration ($10^\circ$ tilt, $40\text{ dBm}$ power on non-failed cells; $-100\text{ dBm}$ on failed cells):

$$
R_t = 1.5\,(\text{QoS}_0 - \text{QoS}_t) + 0.3\,(\overline{\text{SINR}}_t - \overline{\text{SINR}}_0) + 0.1\,(\text{TP}_t - \text{TP}_0) - 0.05\,\overline{\max(P_{\text{healthy}, t} - 43.0,\, 0)}
$$

Where:
- $\text{QoS}_t$: percentage of outdoor UEs with $\text{SINR} < 3\text{ dB}$ or $\text{RSRP} < -100\text{ dBm}$ (lower is better).
- $\overline{\text{SINR}}_t$: mean outdoor UE SINR in dB.
- $\text{TP}_t$: total outdoor network throughput in Mbps.
- $P_{\text{healthy}, t}$: transmit power in dBm of non-failed cells (penalizes excess power above $43\text{ dBm}$).
