# An agent that never lies can still exploit DRIVE

**Rishabh Bhardwaj** · BITS Pilani, Hyderabad Campus · December 2026 · [Read the 3-page note](note.pdf) · Archived at [doi:10.5281/zenodo.25534229](https://doi.org/10.5281/zenodo.25534229)

> **In one sentence:** in a method that keeps learning agents cooperative by having them share rewards, an agent that reports everything truthfully, but privately ignores the incentives, gets the best possible outcome and leaves its honest partner with the worst.

![Payoffs of both agents in five setups, and why the exploited agent stays](figure.png)

*Left: what each agent really earns (0 is best, −3 is worst; each dot is one run). Right: why the exploited agent never leaves.*

## The idea in 30 seconds

1. **The setting.** Two AI agents play a repeated Prisoner's Dilemma. Left alone, they usually learn to betray each other.
2. **The fix.** [DRIVE](https://github.com/philippaltmann/DRIVE) (Altmann et al., TMLR 2026) has agents exchange differences in their rewards, and learn from the adjusted reward. Both then learn to cooperate.
3. **The usual worry.** Nothing checks the reported rewards, so agents might lie.
4. **What I found.** Lying isn't needed. Agent A reports truthfully but learns from its *real* payoff. Agent B follows DRIVE, and is exploited in **10 of 10 runs**.
5. **Why it matters.** Auditing the reports would find nothing wrong, because every report is true. What needs checking is whether agents *use* the incentives.

## Results

| What agent A does | A earns | B earns (always follows DRIVE*) |
|---|:---:|:---:|
| No DRIVE for either agent | −1.90 ± 0.23 | −1.90 ± 0.22 |
| Follows DRIVE | −1.00 ± 0.00 | −1.00 ± 0.00 |
| **Reports truthfully, ignores the incentives** | **0.00 ± 0.00** | **−3.00 ± 0.00** |
| Ignores the incentives, always reports the minimum | −1.72 ± 0.34 | −1.54 ± 0.44 |
| Ignores the incentives, steers B with its reports | 0.00 ± 0.00 | −3.00 ± 0.00 |

<sub>True payoff per step over the last 50 of 400 epochs. Mean ± 95% confidence interval, 10 seeds. *Except in the "No DRIVE" row.</sub>

B ends up **worse off than with no incentives at all**, and lying earns A almost nothing extra.

## Why B doesn't walk away

DRIVE changes the reward B learns from, and that hides B's loss from B:

| While A betrays B, B can… | B's real payoff | What B learns from |
|---|:---:|:---:|
| keep cooperating | −3 | **−1.51** |
| defend itself | −2 | −2.00 |

Being exploited *looks* better than fighting back, so B keeps cooperating. A one-step comparison shows this holds whenever A sends requests in more than a third of these rounds; late in training it sends them in about half. The derivation is in [section 3 of the note](note.pdf).

## Can I trust this?

- **It uses the DRIVE authors' own code**, at a fixed version. My speed-ups give identical results over a 15-epoch check (`check_equivalence.py`).
- **The formulas match that code** at every logged step (`mechanism.py`).
- **It was repeated** with a separately written script and a different training schedule: −0.002 for A's role against −2.999 for B's ([`replication/`](replication/)).

**What it doesn't show.** This is one two-player game with fixed payoffs, trained for 400 epochs rather than the paper's 4,000. A's strategies are fixed in advance, not learned. Larger groups may behave differently. The note covers related work, including an LMU thesis on DRIVE's robustness that I have only read in abstract.

**Next:** can B protect itself by trusting the exchange less when it keeps losing, and when do limited audits help?

<details>
<summary><b>Run it yourself</b></summary>

```bash
bash setup.sh                  # downloads the authors' code at the version used here
python make_figure.py          # redraws the figure and table from the saved runs (seconds)
python check_equivalence.py    # checks the speed-ups against the authors' classes
bash run_all.sh                # repeats all 50 runs (about 100 s each on one CPU core)
```

| File | What it does |
|---|---|
| [`agents.py`](agents.py) | The three deviating agents, as small additions to the authors' controller |
| [`run_experiment.py`](run_experiment.py) | Trains one setup with one seed |
| [`mechanism.py`](mechanism.py) | Records what B learns from, and checks the formulas |
| [`make_figure.py`](make_figure.py) | Builds the figure and `summary.csv` |
| [`data/`](data/) | All 50 runs |
| [`replication/`](replication/) | The second experiment, with its own code and data (A and B swap roles there) |

The authors' code has no licence, so it is downloaded and not copied here.

</details>

---

<sub>Working note, not peer reviewed. Contact: rishabh.b2007@gmail.com</sub>
