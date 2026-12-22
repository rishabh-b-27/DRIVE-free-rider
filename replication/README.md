> **Independent replication.** Agent roles are swapped here: B is the agent that deviates and A follows DRIVE.

# Can a peer exploit DRIVE while reporting truthfully?

![Actual rewards and payoff gap across learning](payoffs.png)

**Rishabh Bhardwaj · BITS Pilani, Hyderabad Campus · preliminary study, 22 December 2026**

A learning agent B gained **0.992 payoff units per round** relative to mutual DRIVE when B sent truthful messages but trained on raw payoffs. Its peer A lost **1.974**. The comparison isolates a change to the learning objective. Neither agent was forced to defect. These are paired means across ten seeds of a short, stationary iterated Prisoner's Dilemma experiment.

[All estimates and intervals](summary.csv) · [Epoch logs](data/) · [Experiment](run.py)

Left panel uses the last 40 of 160 updates. Right panel uses consecutive ten-update bins. Bars and shading are pointwise 95% Student t intervals over seed means, often smaller than the markers. In the last two arms A sent no requests in the final window, so B had no occasion to misstate a response then. This comparison cannot establish that lying is generally unprofitable.

## Check in five minutes

With Python 3.12, install the analysis dependencies once using `python -m pip install -r requirements.txt`. From this directory run

    python reproduce.py

This reads the 60 shipped CSVs, checks identities, compares the baseline to the original CLI, and rebuilds summary.csv and payoffs.png. Each row in data is one epoch. A and B are mean raw payoffs per round, trainA and trainB are learning rewards, coopA and coopB are individual cooperation rates, mutual is the fraction of CC rounds, and sendA and sendB are TD-gated request rates. The summary contrasts use same-seed differences. Batches 1 and 10 use final windows of 40 and 5 epochs respectively.

## Train from scratch

Tested on Linux CPU, Python 3.12.16 and PyTorch 2.16.0+cpu. Install PyTorch in addition to the analysis dependencies with `python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu` on Linux. Then run

    python reproduce.py --train

Requires GitHub access to download the upstream modules. fetch.py checks their Git blob IDs against sources.json. Upstream code is excluded from this repository. If you have a local checkout of the pinned version, put it in upstream/ instead. Set WORKERS=2 for lower memory use or UNCACHED=1 to disable the per-epoch inference cache. Retraining overwrites the local logs. Numerical trajectories can vary by platform. The original experiment used GitHub file retrieval and verified the same blob IDs locally.

## Protocol and interpretation

* The [upstream version](https://github.com/philippaltmann/DRIVE/tree/06aefeaa293b964cc7a64a3d39ec24e37107fcbd) provides the matrix environment, controller, TD gate, exchange, actor–critic update and episode runner. See src/controllers/drive.py and mate.py. We cache actor probabilities and TD decisions only for identical inputs between weight updates.
* Seeds 1–10, 150 rounds per episode, identity drift, gamma 0.95, upstream network and optimizer defaults. Main experiment uses one episode per update, 160 updates. Secondary comparison uses the default ten episodes per update and 20 updates, so it also changes the training horizon. Neither repeats the full 4,000 epochs.
* iac uses independent actor–critics. drive uses two DRIVE learners. free restores only B's raw reward after exchange and before replay storage. lie adds a B response computed as if B's running average were zero. B's request remains true. Zero is sometimes the actual mean. Checking the messages alone cannot enforce what B learns from.
* run.py copies the raw values before the upstream in-place reward update. analyze.py independently reconstructs each raw payoff from the cooperation rates, checks two-player reward conservation under mutual DRIVE and verifies the opt-out objective.
* To see the request counts, sum sendA times 150 in each batch-one file. In epochs 1–120 those counts are 4,401 (free) and 6,058 (lie) across all ten seeds. In epochs 121–160 both counts are zero.
* This is a short extension to one implementation. There is no guarantee about convergence, strategic optimality or other games. The authors' published Algorithm 2 initializes minima at zero. The code takes the minimum over messages if present, allowing a positive singleton. 

## Related work

[Altmann et al., TMLR 2026](https://idm-lab.org/bib/abstracts/papers/tmlr26.pdf) discuss non-adherence. [Moritz Sölderer, LMU, 16 September 2026](https://thesis.mobile.ifi.lmu.de/theses/de) studies static defectors and Adaptive DRIVE. Only the public abstract was available for comparison. [Nikkhoo et al., PIMbot](https://arxiv.org/abs/2307.15944) distinguish policy and incentive manipulation. No priority claim.

Prepared with AI assistance in coding, experimentation, analysis and drafting. This working note has not been peer reviewed or endorsed by the original authors.

