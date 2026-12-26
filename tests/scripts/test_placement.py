import numpy as np
import xarray as xr

from ds_greenland.scripts.placement import land_data_mask, mask_fingerprint


def grid(values, name=None):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values,
        coords={"lat": np.arange(values.shape[-2]), "lon": np.arange(values.shape[-1])},
        dims=("lat", "lon") if values.ndim == 2 else ("time", "lat", "lon"),
        name=name,
    )


class TestLandDataMask:
    # 6x6 all-land pixels -> four 3x3 search cells with centres at (1, 1), (1, 4),
    # (4, 1) and (4, 4).
    LSM = grid(np.ones((6, 6)))

    def test_drops_cells_without_target_data_at_centre(self):
        target = np.ones((2, 6, 6))
        target[:, 1, 4] = np.nan  # centre of cell (lat 1, lon 4): never observed
        target[0, 4, 4] = np.nan  # centre of cell (4, 4): observed on one date
        target[:, 0, 0] = np.nan  # off-centre pixel of cell (1, 1): irrelevant
        mask = land_data_mask(self.LSM, grid(target, "snmel"), 3, 0.25)
        assert mask.sel(lat=1, lon=4).item() == 0
        assert mask.sel(lat=1, lon=1).item() == 1
        assert mask.sel(lat=4, lon=4).item() == 1
        assert int((mask > 0).sum()) == 3

    def test_keeps_land_fraction_rule(self):
        lsm = np.ones((6, 6))
        lsm[3:, :3] = 0.1  # cell (4, 1) mostly sea
        mask = land_data_mask(grid(lsm), grid(np.ones((6, 6))), 3, 0.25)
        assert mask.sel(lat=4, lon=1).item() == 0
        np.testing.assert_allclose(mask.sel(lat=1, lon=1).item(), 1.0)

    def test_output_on_coarse_grid_matching_lsm_coarsening(self):
        mask = land_data_mask(self.LSM, grid(np.ones((1, 6, 6))), 3, 0.25)
        expected = self.LSM.coarsen({"lat": 3, "lon": 3}, boundary="trim").mean()
        xr.testing.assert_equal(mask, expected)

    def test_full_resolution_target_mask(self):
        # coarsen_factor=1 (pred_resolution 0): each pixel is its own centre.
        lsm = np.ones((4, 4))
        lsm[0, 0] = 0.1
        target = np.ones((3, 4, 4))
        target[:, 2, 3] = np.nan
        mask = land_data_mask(grid(lsm), grid(target), 1, 0.25, label="Target grid")
        xr.testing.assert_equal(mask.coords["lat"], grid(lsm).coords["lat"])
        assert mask.sel(lat=0, lon=0).item() == 0
        assert mask.sel(lat=2, lon=3).item() == 0
        assert int((mask > 0).sum()) == 14


class TestMaskFingerprint:
    def test_depends_only_on_selected_cells(self):
        mask = np.ones((4, 4))
        fraction = mask * 0.5  # same cells, different land fractions
        assert mask_fingerprint(grid(mask)) == mask_fingerprint(grid(fraction))

    def test_changes_when_a_cell_is_dropped(self):
        mask = np.ones((4, 4))
        dropped = mask.copy()
        dropped[2, 3] = 0
        assert mask_fingerprint(grid(mask)) != mask_fingerprint(grid(dropped))
