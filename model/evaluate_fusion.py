"""Evaluate paired fusion outputs with the versioned seven-metric protocol."""
from evaluation.report import main
from options import TrainOptions

if __name__ == '__main__':
    main(TrainOptions().parse())
