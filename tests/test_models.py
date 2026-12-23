"""執行：python -m pytest（在專案根目錄）"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "perceptron"), str(ROOT / "rbfn-car")]

from car_sim import Car, Track, simulate  # noqa: E402
from model import MultilayerPerceptron, load_datasets, train_dataset  # noqa: E402
from rbfn import RBFN, load_dataset  # noqa: E402

CAR_DATA = ROOT / "rbfn-car" / "data"


@pytest.fixture(scope="module")
def datasets():
    return load_datasets(ROOT / "perceptron" / "data")


def train(dataset, kind):
    return train_dataset(dataset, kind, rate=0.02, max_epochs=500, target=1.0, seed=42)


def test_linear_perceptron_separates_linear_data_but_not_xor(datasets):
    assert train(datasets["linear.txt"], "linear").train_accuracy == 1.0
    assert train(datasets["xor.txt"], "linear").test_accuracy < 0.9


@pytest.mark.parametrize("name", ["xor.txt", "ring.txt", "moons.txt"])
def test_mlp_learns_nonlinear_data(datasets, name):
    assert train(datasets[name], "mlp").test_accuracy > 0.95


def test_split_has_no_overlap_and_normalization_uses_training_data(datasets):
    result = train(datasets["iris.txt"], "mlp")
    assert not set(result.train_indices) & set(result.test_indices)
    np.testing.assert_allclose(result.mean, result.dataset.x[result.train_indices].mean(0))


def test_mlp_probabilities_sum_to_one():
    model = MultilayerPerceptron(3, 4, 8, np.random.default_rng(0))
    np.testing.assert_allclose(model.probabilities(np.ones((5, 3))).sum(1), 1)


def test_sensors_at_start():
    front, right, left = Car(Track.load(CAR_DATA / "s_track.txt")).sensors()
    assert front == pytest.approx(35)
    assert right == pytest.approx(left) == pytest.approx(7 * np.sqrt(2))


@pytest.mark.parametrize("dims", [4, 6])
@pytest.mark.parametrize("track", ["s_track.txt", "u_track.txt"])
def test_trained_car_reaches_goal(dims, track):
    model = RBFN(n_centers=20, sigma_scale=1.5).fit(*load_dataset(CAR_DATA / f"train{dims}d.txt"), log=lambda _: None)
    assert simulate(Track.load(CAR_DATA / track), model.predict_one, use_xy=dims == 6)[1] == "goal"


def test_car_crashes_when_driving_straight():
    assert simulate(Track.load(CAR_DATA / "s_track.txt"), lambda _: 0)[1] == "crash"
