import numpy as np
import pytest

from udwm.envs import list_recommended, make_env, space_info


def test_line_registry_seed_and_time_limit():
    name = "HeteroscedasticLine-v0"
    assert name in list_recommended()
    left = make_env(name, seed=7, max_episode_steps=3)
    right = make_env(name, seed=7, max_episode_steps=3)
    spaces = space_info(left)
    assert spaces["obs_dim"] == spaces["action_dim"] == 1
    for step in range(3):
        action = np.array([0.25], dtype=np.float32)
        obs, reward, terminated, truncated, info = left.step(action)
        other, *rest = right.step(action)
        np.testing.assert_array_equal(obs, other)
        assert rest == [reward, terminated, truncated, info]
        assert left.observation_space.contains(obs)
        assert not terminated
        assert truncated == (step == 2)


@pytest.mark.parametrize("position", [-0.5, 0.0, 0.5])
def test_line_noise_depends_on_position_before_the_action(position):
    env = make_env("HeteroscedasticLine-v0", seed=42)
    outcomes = set()
    for _ in range(32):
        env.reset(options={"position": position})
        obs, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))
        residual = obs.item() - (0.8 * position + 1.0)
        assert abs(residual) == pytest.approx(0.2)
        assert info["noise_variance"] == pytest.approx(0.04)
        outcomes.add(np.sign(residual))
    assert outcomes == {-1, 1}


@pytest.mark.parametrize("position", [-5.0, -0.51, 0.51, 5.0])
def test_line_outer_region_is_deterministic(position):
    env = make_env("HeteroscedasticLine-v0")
    env.reset(options={"position": position})
    obs, reward, _, _, info = env.step(np.array([-0.25], dtype=np.float32))
    assert obs.item() == pytest.approx(0.8 * position - 0.25)
    assert reward == pytest.approx(-(obs.item() ** 2))
    assert info["noise_variance"] == 0.0


@pytest.mark.parametrize("position", [-5.1, 5.1, np.nan])
def test_line_rejects_invalid_start_positions(position):
    env = make_env("HeteroscedasticLine-v0")
    with pytest.raises(ValueError, match="position"):
        env.reset(options={"position": position})
