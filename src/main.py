import argparse
import os
import sys
import yaml
from loguru import logger
from munch import munchify
from types import SimpleNamespace

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()

    with open(args.config, 'r') as file:
        config = yaml.safe_load(file)
    config = munchify(config)

    if 'linear_simulation' in config:
        from src.experiments.simulation import (
            linear as linear_simulation,
        )

        logger.info('Running linear simulation experiment.')
        linear_simulation.run(
            **config.linear_simulation,
            hyperparameters=config.hyperparameters
        )
    
    if 'optical_device' in config:
        from src.experiments.real import (
            optical_device as optical_device_experiment,
        )

        logger.info('Running optical device experiment.')
        optical_device_config = dict(config.optical_device)
        optical_device_hyperparameters = optical_device_config.pop(
            'hyperparameters', config.hyperparameters
        )
        optical_device_experiment.run(
            **optical_device_config,
            hyperparameters=optical_device_hyperparameters
        )
    
    if 'colored_mnist' in config:
        from src.experiments.real import (
            cmnist as colored_mnist_experiment,
        )

        logger.info('Running colored MNIST experiment.')
        colored_mnist_config = dict(config.colored_mnist)
        colored_mnist_hyperparameters = colored_mnist_config.pop(
            'hyperparameters', config.hyperparameters
        )
        colored_mnist_experiment.run(
            **colored_mnist_config,
            hyperparameters=colored_mnist_hyperparameters
        )

    if 'ihdp' in config:
        from src.experiments.real import ihdp as ihdp_experiment

        logger.info('Running IHDP causal augmentation experiment.')
        ihdp_experiment.run(SimpleNamespace(**dict(config.ihdp)))


if __name__ == '__main__':
    main()
