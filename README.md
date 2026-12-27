![Wikipedia ML Insights](assets/banner.svg)

# Wikipedia ML Insights

A small machine-learning experiment on Wikipedia data: pull the data, clean
it, train a model, and write down what the results actually say in the
report that lives in this repo.

![Architecture](assets/architecture.svg)

## Stack

Python ML pipeline with CSV and JSON outputs and a written REPORT.

## Run it

Install the requirements and run the pipeline entry point. Outputs land in
the repo root today.

## Reading the results

Start with the report, then look at the outputs it refers to.
[EVALUATION.md](EVALUATION.md) explains how to judge a re-run: what to keep
fixed, what to compare, and how to tell a real change from noise.

## Honest limits

Two commits, one focused experiment. It is a snapshot of an idea tested, not
a maintained library.

## Next idea

Re-run the same pipeline on a newer Wikipedia dump and diff the findings.
What changed in the data over time is more interesting than a single
snapshot.
