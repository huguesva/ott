# Copyright OTT-JAX
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ott.problems.linear import barycenter_problem
from ott.solvers.linear import continuous_barycenter, sinkhorn


def _toy_two_atom_problem():
  # Two measures, each with two 1D points: [-1, +1]
  # Both measures have skewed weights: [0.9, 0.1]
  y = jnp.array(
      [
          [[-1.0], [1.0]],
          [[-1.0], [1.0]],
      ]
  )  # shape (2, 2, 1)

  b = jnp.array(
      [
          [0.9, 0.1],
          [0.9, 0.1],
      ]
  )  # shape (2, 2)

  return barycenter_problem.FreeBarycenterProblem(y=y, b=b)


def _sorted_desc(x):
  return jnp.sort(x)[::-1]


class _DummyLinearOutput(NamedTuple):
  reg_ot_cost: jnp.ndarray
  converged: jnp.ndarray
  errors: jnp.ndarray
  matrix: jnp.ndarray


class _DeterministicLinearSolver:
  """Small deterministic solver used to probe update formulas."""

  outer_iterations = 1

  def __call__(self, prob):
    # Select matrix by measure location: first measure is around 0/10,
    # second measure around 100/110.
    first_measure_matrix = jnp.array([[0.9, 0.0], [0.0, 0.1]])
    second_measure_matrix = jnp.array([[0.1, 0.0], [0.0, 0.9]])
    matrix = jax.lax.cond(
        prob.geom.y[0, 0] < 50.0,
        lambda _: first_measure_matrix,
        lambda _: second_measure_matrix,
        operand=None,
    )
    return _DummyLinearOutput(
        reg_ot_cost=jnp.array(0.0),
        converged=jnp.array(True),
        errors=jnp.zeros((self.outer_iterations,)),
        matrix=matrix,
    )


def test_unbalanced_x_update_uses_row_marginal_weighting():
  # Two segmented measures, each with 2 support points in 1D.
  y = jnp.array(
      [
          [[0.0], [10.0]],
          [[100.0], [110.0]],
      ]
  )
  b = jnp.array(
      [
          [0.9, 0.1],
          [0.1, 0.9],
      ]
  )
  bar_prob = barycenter_problem.FreeBarycenterProblem(
      y=y, b=b, weights=jnp.array([0.5, 0.5])
  )

  state = continuous_barycenter.FreeBarycenterState(
      x=jnp.array([[0.0], [0.0]]),
      a=jnp.array([0.5, 0.5]),
      costs=-jnp.ones((1,)),
      linear_convergence=-jnp.ones((1,)),
  )
  linear_solver = _DeterministicLinearSolver()

  # Unbalanced: should use weights proportional to lambda_i * r_{ik}.
  out_unbalanced = state.update(
      iteration=0,
      bar_prob=bar_prob,
      linear_solver=linear_solver,
      store_errors=False,
      tau_a=0.9,
      learn_a=False,
  )
  np.testing.assert_allclose(
      out_unbalanced.x.squeeze(-1), jnp.array([10.0, 100.0]), atol=1e-6
  )

  # Balanced: preserve historical lambda-only aggregation.
  out_balanced = state.update(
      iteration=0,
      bar_prob=bar_prob,
      linear_solver=linear_solver,
      store_errors=False,
      tau_a=1.0,
      learn_a=False,
  )
  np.testing.assert_allclose(
      out_balanced.x.squeeze(-1), jnp.array([50.0, 60.0]), atol=1e-6
  )


def test_default_keeps_uniform_a():
  bar_prob = _toy_two_atom_problem()

  solver = continuous_barycenter.FreeWassersteinBarycenter(
      linear_solver=sinkhorn.Sinkhorn(),
      max_iterations=8,
  )
  out = solver(bar_prob, bar_size=2, rng=jax.random.key(0))

  # Default behavior: barycenter masses are uniform.
  assert jnp.allclose(out.a, jnp.array([0.5, 0.5]), atol=1e-6)


def test_learn_a_requires_unbalanced_tau_a():
  bar_prob = _toy_two_atom_problem()

  # learn_a=True but tau_a=1 => balanced, row marginals forced to a,
  # so no learning.
  solver = continuous_barycenter.FreeWassersteinBarycenter(
      linear_solver=sinkhorn.Sinkhorn(),
      learn_a=True,
      tau_a=1.0,
      max_iterations=8,
  )
  out = solver(bar_prob, bar_size=2, rng=jax.random.key(0))

  assert jnp.allclose(out.a, jnp.array([0.5, 0.5]), atol=1e-6)


def test_learn_a_updates_toward_skewed_masses():
  bar_prob = _toy_two_atom_problem()

  solver = continuous_barycenter.FreeWassersteinBarycenter(
      linear_solver=sinkhorn.Sinkhorn(),
      learn_a=True,
      tau_a=0.9,  # unbalanced on barycenter side => masses can move
      a_update="geom",
      max_iterations=25,
  )
  out = solver(bar_prob, bar_size=2, rng=jax.random.key(0))

  # Barycenter weights might be permuted; compare sorted.
  got = _sorted_desc(out.a)
  target = jnp.array([0.9, 0.1])

  # Loose tolerance: support learning + entropic smoothing can keep this
  # from hitting exactly [0.9, 0.1] in few iterations.
  assert jnp.allclose(got, target, atol=0.15), f"got {out.a}, expected ~{target}"
  assert jnp.isfinite(out.a).all()
  assert jnp.all(out.a > 0.0)
  assert jnp.allclose(jnp.sum(out.a), 1.0, atol=1e-6)
  assert jnp.max(jnp.abs(out.a - 0.5)) > 1e-2
