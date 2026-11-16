####################################################################################################
#                                         test_nufft.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 2026-08-07                                                                              #
#                                                                                                  #
# Purpose: Holds the backend-agnostic gridding NUFFT to the torchkbnufft reference, and to the     #
#          two properties that justify it: it runs natively on every backend and passes            #
#          gradients back to the samples.                                                          #
#                                                                                                  #
####################################################################################################

"""
Tests for the Kaiser-Bessel gridding NUFFT.

A gridding NUFFT is an approximation, so the reference comparison is on
correlation and relative error rather than exact equality. torchkbnufft is the
reference because it is the implementation this replaces.
"""

#*************#
#   imports   #
#*************#
import numpy as np
import pytest

from nifti_mrs_plus import ops
from augmentrum.sampling.kspace_reconstructor import GriddingNUFFT

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import torchkbnufft  # noqa: F401
    TKBN_AVAILABLE = True
except ImportError:
    TKBN_AVAILABLE = False

N = 32


#**************#
#   fixtures   #
#**************#
def _radial(n_spokes=48, n_read=N):
    """Radial trajectory in [-0.5, 0.5), shaped [K, 2]."""
    angles = np.linspace(0, np.pi, n_spokes, endpoint=False)
    radius = np.linspace(-0.5, 0.5, n_read, endpoint=False)
    kx = (radius[None, :] * np.cos(angles)[:, None]).ravel()
    ky = (radius[None, :] * np.sin(angles)[:, None]).ravel()
    return np.stack([kx, ky], axis=-1).astype(np.float32)


def _samples(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)[None]


#**************************************************************************************************#
#                                        Class TestGeometry                                        #
#**************************************************************************************************#
#                                                                                                  #
# Grid sizing and shapes.                                                                          #
#                                                                                                  #
#**************************************************************************************************#
class TestGeometry:
    """Grid sizing and shapes."""

    def test_grid_is_oversampled(self):
        assert GriddingNUFFT((16, 16), osf=2.0).grid_size == (32, 32)
        assert GriddingNUFFT((16, 16, 8), osf=1.5).grid_size == (24, 24, 12)

    def test_rejects_unsupported_rank(self):
        with pytest.raises(ValueError, match="2-D and 3-D"):
            GriddingNUFFT((8, 8, 8, 8))

    def test_adjoint_returns_the_image_matrix(self):
        coords = _radial()
        out = GriddingNUFFT((N, N)).adjoint(_samples(len(coords)), coords)
        assert ops.shape(out) == (1, N, N)


#**************************************************************************************************#
#                                  Class TestAgainstTorchKbNufft                                   #
#**************************************************************************************************#
#                                                                                                  #
# The reference this implementation replaces.                                                      #
#                                                                                                  #
#**************************************************************************************************#
@pytest.mark.skipif(not (TORCH_AVAILABLE and TKBN_AVAILABLE),
                    reason="torchkbnufft not installed")
class TestAgainstTorchKbNufft:
    """The reference this implementation replaces."""

    def test_adjoint_matches_reference(self):
        import torchkbnufft as tkbn

        coords = _radial()
        kdata = _samples(len(coords))

        mine = np.asarray(GriddingNUFFT((N, N)).adjoint(kdata, coords))[0]

        # torchkbnufft takes the trajectory in radians per voxel
        ktraj = torch.from_numpy((2 * np.pi * coords.T).astype(np.float32))
        ref = tkbn.KbNufftAdjoint(im_size=(N, N))(
            torch.from_numpy(kdata)[None], ktraj[None]).numpy()[0, 0]

        def unit(a):
            return a / (np.abs(a).max() + 1e-30)

        a, b = unit(mine), unit(ref)
        correlation = np.abs(np.vdot(a.ravel(), b.ravel())) / (
            np.linalg.norm(a) * np.linalg.norm(b))

        assert correlation > 0.999, f"correlation with torchkbnufft is only {correlation:.6f}"
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 0.01


#**************************************************************************************************#
#                                      Class TestDirectSum                                         #
#**************************************************************************************************#
#                                                                                                  #
# The forward against the sum it approximates, voxels counted from n // 2 on every axis.           #
#                                                                                                  #
#**************************************************************************************************#
class TestDirectSum:
    """The forward against the sum it approximates, voxels counted from n // 2 on every axis."""

    #: An odd axis sits half a cell off the middle of its grid, which an even one hides.
    @pytest.mark.parametrize('im_size', [(8, 6), (9, 7), (9, 8), (15, 13, 9)])
    def test_forward_matches(self, im_size):
        rng = np.random.default_rng(0)
        image = (rng.standard_normal((2,) + im_size)
                 + 1j * rng.standard_normal((2,) + im_size)).astype(np.complex64)
        coords = rng.uniform(-0.5, 0.5, (40, len(im_size)))
        nufft = GriddingNUFFT(im_size, width=6.0)

        voxels = np.stack(np.meshgrid(*[np.arange(n) - n // 2 for n in im_size], indexing='ij'),
                          axis=-1)
        phase = np.exp(-2j * np.pi * np.tensordot(voxels, coords, axes=([-1], [-1])))
        direct = (image.reshape(2, -1) @ phase.reshape(-1, len(coords))
                  / np.sqrt(np.prod(nufft.grid_size)))

        samples = np.asarray(nufft.forward(image, coords))
        assert np.abs(samples - direct).max() < 1e-4 * np.abs(direct).max()


#**************************************************************************************************#
#                                    Class TestBackendAgnostic                                     #
#**************************************************************************************************#
#                                                                                                  #
# Why this exists: it must run on every backend and stay differentiable.                           #
#                                                                                                  #
#**************************************************************************************************#
class TestBackendAgnostic:
    """Why this exists: it must run on every backend and stay differentiable."""

    def test_runs_natively_on_every_backend(self):
        coords = _radial()
        kdata = _samples(len(coords))
        nufft = GriddingNUFFT((N, N))

        cases = [("numpy", lambda a: a, lambda v: isinstance(v, np.ndarray))]
        if TORCH_AVAILABLE:
            cases.append(("torch", torch.from_numpy, ops.is_torch))
        try:
            import jax.numpy as jnp
            cases.append(("jax", jnp.array, ops.is_jax))
        except ImportError:
            pass
        try:
            import tensorflow as tf
            cases.append(("tensorflow", tf.constant, ops.is_tf))
        except ImportError:
            pass

        reference = None
        for name, convert, is_native in cases:
            out = nufft.adjoint(convert(kdata), coords)
            assert is_native(out), f"{name}: result left its backend"

            result = ops.to_numpy(out)
            if reference is None:
                reference = result
            else:
                assert np.allclose(result, reference, atol=1e-5), (
                    f"{name} disagrees with the NumPy result"
                )

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
    def test_gradient_reaches_the_samples(self):
        coords = _radial()
        kdata = torch.from_numpy(_samples(len(coords))).requires_grad_(True)

        torch.abs(GriddingNUFFT((N, N)).adjoint(kdata, coords)).sum().backward()

        assert kdata.grad is not None
        assert float(kdata.grad.abs().sum()) > 0


#**************************************************************************************************#
#                                      Class TestForwardPair                                       #
#**************************************************************************************************#
#                                                                                                  #
# The forward operator, and its consistency with the adjoint.                                      #
#                                                                                                  #
#**************************************************************************************************#
class TestForwardPair:
    """The forward operator, and its consistency with the adjoint."""

    def test_forward_returns_one_value_per_sample(self):
        coords = _radial()
        rng = np.random.default_rng(0)
        image = (rng.standard_normal((1, N, N))
                 + 1j * rng.standard_normal((1, N, N))).astype(np.complex64)

        out = GriddingNUFFT((N, N)).forward(image, coords)
        assert ops.shape(out) == (1, len(coords))

    def test_adjoint_property(self):
        """
        <Ax, y> == <x, A^H y>.

        The one test that catches a convention error in either direction:
        scaling, fftshift placement or index ordering that disagrees between
        forward and adjoint breaks this even when each looks reasonable alone.
        """
        coords = _radial(n_spokes=64)
        nufft = GriddingNUFFT((N, N))
        rng = np.random.default_rng(0)

        x = (rng.standard_normal((1, N, N))
             + 1j * rng.standard_normal((1, N, N))).astype(np.complex64)
        y = (rng.standard_normal((1, len(coords)))
             + 1j * rng.standard_normal((1, len(coords)))).astype(np.complex64)

        lhs = np.vdot(np.asarray(nufft.forward(x, coords)).ravel(), y.ravel())
        rhs = np.vdot(x.ravel(), np.asarray(nufft.adjoint(y, coords)).ravel())

        assert np.allclose(lhs, rhs, rtol=2e-3), (
            f"forward and adjoint disagree: {lhs} vs {rhs}"
        )

    def test_forward_is_native_on_every_backend(self):
        coords = _radial()
        rng = np.random.default_rng(0)
        image = (rng.standard_normal((1, N, N))
                 + 1j * rng.standard_normal((1, N, N))).astype(np.complex64)
        nufft = GriddingNUFFT((N, N))

        cases = [("numpy", lambda a: a, lambda v: isinstance(v, np.ndarray))]
        if TORCH_AVAILABLE:
            cases.append(("torch", torch.from_numpy, ops.is_torch))
        try:
            import jax.numpy as jnp
            cases.append(("jax", jnp.array, ops.is_jax))
        except ImportError:
            pass
        try:
            import tensorflow as tf
            cases.append(("tensorflow", tf.constant, ops.is_tf))
        except ImportError:
            pass

        reference = None
        for name, convert, is_native in cases:
            out = nufft.forward(convert(image), coords)
            assert is_native(out), f"{name}: result left its backend"
            result = ops.to_numpy(out)
            if reference is None:
                reference = result
            else:
                assert np.allclose(result, reference, atol=1e-4), f"{name} disagrees"

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
    def test_forward_gradient_reaches_the_image(self):
        coords = _radial()
        rng = np.random.default_rng(0)
        image = torch.from_numpy(
            (rng.standard_normal((1, N, N))
             + 1j * rng.standard_normal((1, N, N))).astype(np.complex64)
        ).requires_grad_(True)

        torch.abs(GriddingNUFFT((N, N)).forward(image, coords)).sum().backward()

        assert image.grad is not None
        assert float(image.grad.abs().sum()) > 0


#**************************************************************************************************#
#                                     Class TestDeviceKernels                                      #
#**************************************************************************************************#
#                                                                                                  #
# The Triton path on CUDA against the torch path it stands in for.                                 #
#                                                                                                  #
#**************************************************************************************************#
@pytest.mark.skipif(not (TORCH_AVAILABLE and torch.cuda.is_available()), reason="needs CUDA")
class TestDeviceKernels:
    """The Triton path on CUDA against the torch path it stands in for."""

    @pytest.mark.parametrize('im_size, n_samples', [((24, 20, 16), 3001), ((32, 24), 1200),
                                                    ((15, 13, 9), 900)])
    def test_matches_the_torch_path_and_repeats(self, im_size, n_samples):
        coords = np.random.default_rng(1).uniform(-0.5, 0.5, (n_samples, len(im_size)))
        generator = torch.Generator('cuda').manual_seed(0)
        image = torch.randn((5,) + im_size, dtype=torch.complex64, device='cuda',
                            generator=generator)
        fused, plain = GriddingNUFFT(im_size), GriddingNUFFT(im_size)
        if fused._kernels(image) is None:
            pytest.skip("Triton not installed")
        plain._kernels = lambda like: None
        kdata = plain.forward(image, coords)
        for kernel, steps in ((fused.forward(image, coords), kdata),
                              (fused.adjoint(kdata, coords), plain.adjoint(kdata, coords))):
            assert float((kernel - steps).abs().max() / steps.abs().max()) < 2e-6
        trip = lambda: fused.adjoint(fused.forward(image, coords), coords)
        assert torch.equal(trip(), trip())

    @pytest.mark.parametrize('im_size, n_samples', [((24, 20, 16), 3001), ((32, 24), 1200)])
    def test_density_weights_match_numpy_and_repeat(self, im_size, n_samples):
        coords = np.random.default_rng(2).uniform(-0.5, 0.5, (n_samples, len(im_size)))
        like = torch.zeros(1, dtype=torch.complex64, device='cuda')
        nufft = GriddingNUFFT(im_size)
        if nufft._kernels(like) is None:
            pytest.skip("Triton not installed")
        on_device = nufft.density_weights(coords, like=like)
        np.testing.assert_allclose(on_device, nufft.density_weights(coords), rtol=1e-12)
        assert np.array_equal(on_device, nufft.density_weights(coords, like=like))


#**************************************************************************************************#
#                                     Class TestVoronoiWeights                                     #
#**************************************************************************************************#
#                                                                                                  #
# Density compensation by cell area, per in-plane partition, and the Hamming window.               #
#                                                                                                  #
#**************************************************************************************************#
class TestVoronoiWeights:
    """Density compensation by cell area, per in-plane partition, and the Hamming window."""

    @staticmethod
    def _grid(n=16):
        g = (np.arange(n) - n // 2) / (2 * n)
        return np.stack(np.meshgrid(g, g, indexing='ij'), axis=-1).reshape(-1, 2)

    def test_a_grid_has_equal_cells_inside(self):
        pts = self._grid()
        w = GriddingNUFFT((N, N)).voronoi_weights(pts)
        inside = (np.abs(pts) < 7 / 32).all(axis=1)
        np.testing.assert_allclose(w[inside], (1 / 32) ** 2, rtol=1e-9)

    def test_samples_on_one_spot_share_their_cell(self):
        pts = self._grid()
        nufft = GriddingNUFFT((N, N))
        w, twice = nufft.voronoi_weights(pts), nufft.voronoi_weights(np.concatenate([pts, pts[:5]]))
        np.testing.assert_allclose(twice[:5] * 2, w[:5], rtol=1e-9)
        np.testing.assert_allclose(twice[len(pts):], twice[:5], rtol=1e-9)

    def test_a_stack_is_weighted_plane_by_plane(self):
        pts = self._grid()
        coarse = pts[(np.round(pts * 32) % 2 == 0).all(axis=1)]          # every other row and column
        stack = np.concatenate([np.c_[pts, np.full(len(pts), -0.25)],
                                np.c_[coarse, np.full(len(coarse), 0.25)]])
        w = GriddingNUFFT((N, N, 4)).voronoi_weights(stack)
        nufft = GriddingNUFFT((N, N))
        np.testing.assert_allclose(w[:len(pts)], nufft.voronoi_weights(pts), rtol=1e-12)
        np.testing.assert_allclose(w[len(pts):], nufft.voronoi_weights(coarse), rtol=1e-12)

    def test_rejects_a_3d_trajectory_that_is_no_stack(self):
        coords = np.random.default_rng(3).uniform(-0.5, 0.5, (500, 3))
        with pytest.raises(ValueError, match="stack of planes"):
            GriddingNUFFT((N, N, 8)).voronoi_weights(coords)

    def test_hamming_runs_from_one_to_its_floor(self):
        h = GriddingNUFFT.hamming(np.array([[0.0, 0.0], [0.25, 0.0], [0.5, 0.0], [0.4, 0.4]]))
        np.testing.assert_allclose(h, [1.0, 0.54, 0.08, 0.08])
