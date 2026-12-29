<div align="center">

# Snoozed Alarms

**When Alarms Snooze: Certified Timely Detection for Clinical Early Warning**

Conformal risk control for alarm systems that stay silent for a while after each alarm.

<img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-257de0">
<img alt="cohorts: 4" src="https://img.shields.io/badge/cohorts-4-00b894">
<img alt="guarantee: distribution free" src="https://img.shields.io/badge/guarantee-distribution%20free-f47230">
<a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-555555"></a>

<a href="#idea">Idea</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#reproduce">Reproduce</a> · <a href="#scripts-and-results">Scripts and results</a> · <a href="#data-and-licences">Data and licences</a>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/headline-dark.png">
  <img alt="Additional alarms over calibration without a certificate: 0.4 to 2.1 percent for the envelope, 30 to 145 percent for Learn-then-Test" src="docs/headline-light.png">
</picture>

## Idea

Clinical warning systems *snooze*: after an alarm they stay silent for some hours. **Conformal risk control** could certify the share of events that are caught in time, but it assumes that a lower threshold never misses more. A silence breaks this assumption.

<p align="center"><img src="docs/example.png" alt="With the low threshold the first alarm comes too early and its silence covers the useful window" width="62%"></p>

With the low threshold the first alarm comes before the useful window, and its silence covers the moment at which the alarm would have helped. The high threshold catches the event. On patient data, calibrating first and adding the silence afterwards exceeds the target miss rate in 114 of 175 settings.

### How it works

The loss of each stay is replaced by its running maximum over the thresholds, the *monotone envelope*. Calibrating the envelope restores the guarantee. The envelope lies between the misses on the full window and on the window shortened by the silence, so the cost is bounded and a certificate exists whenever the silence is shorter than the window.

<p align="center"><img src="docs/method.png" alt="From the scores to the losses, their envelopes, the threshold and the guarantee" width="100%"></p>

<p align="right"><sub>Icons in the figure by <a href="https://icons8.com">Icons8</a></sub></p>

## Results

Target: at most 10% of the events missed. Additional alarms over calibration without a certificate, in percent:

| Rule | Guarantee | Sepsis, hospital A | Sepsis, hospital B | Hypotension, surgery | Hypotension, ICU |
|:--|:--|--:|--:|--:|--:|
| **Monotone envelope** | mean | **+2.1** | **+1.3** | **+1.6** | **+0.4** |
| Learn-then-Test | mean | +30.3 | +38.2 | +36.6 | +144.5 |
| Timer, no scores | mean | +39.3 | +35.0 | +605.8 | +375.9 |

* Six-hour silences cut the sepsis alarms at hospital A **from 8.86 to 1.76 per patient-day**.
* **Silences longer than the window:** no distribution-free certificate can promise fewer misses than $1-W/(k+1)$, for a window of $W$ and a silence of $k$ steps. This gives the number of responders that a ward needs.
* **When the patients change,** an online version keeps the long-run miss rate at the target for every sequence. From hospital A to B a fixed threshold misses 23% of the events, the online rule 11%.
* **Several events per patient** are covered as well. When all episodes of hypotension count, the certificate costs 0.1% to 1.6% more alarms.
* **Alarms whose value peaks for a short time are expensive.** With the reward curve of the 2019 sepsis challenge, the envelope keeps its guarantee but costs 27% to 109% more alarms, and testing is often cheaper.

<details>
<summary><b>Result figure</b></summary>
<br>

![Simulated and measured miss rates for silences longer than the window](docs/results.png)

Silences longer than the window. Left: simulated miss rates against the floor. Right: sepsis data against the ratio of silence to window.

</details>

> [!WARNING]
> This is research code, evaluated on retrospective public data. It is not a medical device and must not be used for patient care. The guarantee is an average over patients; subgroups need their own calibration. The precision of the sepsis alarms is low, and a certificate cannot change that.

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

The example uses made-up risk scores:

```text
threshold   -1.00   0.00   1.00   2.00   3.00   4.00
miss rate   0.000  0.078  0.456  0.349  0.432  0.859   <- not monotone

calibration on the snoozed loss  miss 0.091  alarms per stay 5.23  (no guarantee)
calibration on its envelope      miss 0.068  alarms per stay 5.55  (mean miss rate at most 0.1)
```

With your own scores:

```python
from core import eval_snooze, envelope, crc     # in src/

miss = eval_snooze(scores, offsets, onset, grid, k, H, h)[0]
j = crc(envelope(miss.astype(float)), .1)
threshold = grid[j] if j >= 0 else None         # None: nothing can be certified
```

| Argument | Meaning |
|:--|:--|
| `scores` | scores of all calibration stays with an event, one stay after the other |
| `offsets` | index at which each stay begins, plus the total length at the end |
| `onset` | step of the event within each stay |
| `grid` | thresholds in increasing order |
| `k` | steps of silence after an alarm |
| `H`, `h` | an alarm is useful from `H` to `h` steps before the event |

The grid of thresholds must be fixed before the calibration data are seen.

## Reproduce

The result tables and data figures can be rebuilt from the stored results. This takes less than a minute and needs no patient data.

```bash
python reproduce.py          # rebuilds them and compares them with the shipped version
python reproduce.py --list   # shows the commands
```

Checks that need no patient data (about three minutes):

```bash
python src/test_theory.py          # both bounds on the envelope, all patterns of the loss
python src/test_floor.py           # the floor for long silences, by dynamic programming
python src/exp_online.py bound     # the online rule on random and adversarial sequences
python src/exp_dismiss.py test
python src/exp_alt.py test
python src/exp_value.py test       # bounds for alarms of graded value
```

The complete experiments, in order and with running times, are described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Scripts and results

Scripts are in `src/`. Names without a folder are LaTeX tables in `tables/`; `tables_color/` holds the same tables with row colours and marked best values. `utility`, `episodes` and `spread` exist only in `tables_color/`.

| Result | Runs | Evaluation | Output |
|:--|:--|:--|:--|
| Why a lower threshold can miss more | | `figures.py` | `figures/fig1_mechanism` |
| Steps of the method on one calibration set | | `fig_flow.py` | `figures/fig5_flow` (needs the patient data, and icons that are not included) |
| Worst case of each rule | `exp_adv_final.py` | `tables.py` | `adversarial` |
| Main comparison on four cohorts | `scorers_sepsis.py`, `scorers_ioh.py`, `exp_main.py`, `exp_grid.py`, `exp_alt.py`, `exp_time.py` | `tables.py` | `main`, `main_a05`, `main_a20`, `windows` |
| Risk models | `scorers_sepsis.py`, `scorer_text.py`, `calib.py` | `tables.py` | `scorers` |
| Silences longer than the window | `exp_phase.py`, `exp_main.py` | `figures.py` | `figures/fig2_phase` |
| Responders, subgroups, transfer, two tiers of alarms | `exp_extra.py` | `figures.py`, `tables.py` | `figures/fig3_staffing`, `figures/fig4_audit`, `ncal`, `referral` |
| Patients who change during use | `exp_online.py` | `table_online.py` | `figures/figS1_online`, `online`, `online_all` |
| Silences that end early | `exp_dismiss.py` | `tables.py` | `dismiss` |
| Stress test with noisy scores and few events | `exp_stress.py` | `table_stress.py` | `stress` |
| Excess without a certificate | `exp_excess.py` | `table_excess.py` | `excess` |
| Alarms of graded value, all episodes of a patient, variation over splits | `exp_value.py` | `table_value.py` | `utility`, `episodes`, `spread` |

The alarm rule, the envelope and all calibration rules are in [`src/core.py`](src/core.py); `src/check_independent.py` recomputes them without this file.

## Layout

```text
snoozed-alarms
├── src/            alarm rule and calibration (core.py), risk models, experiments, analysis
├── examples/       quickstart.py, uses made-up scores
├── results/        averages per setting and seed, no patient data
├── figures/        figures as PDF and PNG
├── tables/         LaTeX tables, in tables_color/ with colours
├── docs/           list of all experiments, images of this page
└── reproduce.py    rebuilds all tables and figures
```

## Data and licences

* Code and results: **MIT** (see [LICENSE](LICENSE)).
* **No patient data are included.** Get them from their sources and follow their licences: the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/) (`src/download_physionet2019.py`), [VitalDB](https://physionet.org/content/vitaldb/) (`src/fetch_vitaldb.py`) and the [eICU demo](https://physionet.org/content/eicu-crd-demo/).
