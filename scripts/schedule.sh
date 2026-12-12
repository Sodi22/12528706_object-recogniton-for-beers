#!/bin/bash
# Train both experiments with the four seeds reported in the README.
# Run from the project folder with: bash scripts/schedule.sh

for experiment in beer_baseline beer_improved; do
    for seed in 12345 1 2 3; do
        python src/train.py experiment=$experiment logger=csv seed=$seed
    done
done
