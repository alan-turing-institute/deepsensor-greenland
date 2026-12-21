import pytest

import ds_greenland.utils.placement_files as pf


class TestPlacementRunSuffix:
    def test_matches_placement_py_naming(self):
        # The format placement.py's output files have always had.
        suffix = pf.placement_run_suffix(
            "Random", 44, 10, "seasonal", 50, 9, "weights-ep95"
        )
        assert suffix == "Random_seed44_10-iter_sseasonal_e50_sr9_weights-ep95"

    @pytest.mark.parametrize("prefix_ext", [("NewPlace_", ".csv"), ("AcqFn_", ".nc")])
    def test_round_trips_through_run_fields(self, prefix_ext):
        prefix, ext = prefix_ext
        suffix = pf.placement_run_suffix(
            "OracleRMSE", 7, 5, "regular", 2, 18, "best-weights-stnval"
        )

        fields = pf.placement_run_fields(
            f"outputs/abc/placement/x/{prefix}{suffix}{ext}"
        )

        assert fields == {
            "acq_fn": "OracleRMSE",
            "seed": 7,
            "method_type": "model-based",
            "oracle": True,
            "n_new": 5,
            "search_resolution": 18,
            "weights": "best-weights-stnval",
        }


class TestPlacementRunFields:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (
                "NewPlace_Random_seed44_10-iter_sseasonal_e50_sr9_weights-ep95.csv",
                {
                    "acq_fn": "Random",
                    "seed": 44,
                    "method_type": "heuristic",
                    "oracle": False,
                    "n_new": 10,
                    "search_resolution": 9,
                    "weights": "weights-ep95",
                },
            ),
            (
                "NewPlace_ExpectedOccurrenceEntropyReduction_seed42_10-iter"
                "_sseasonal_e50_sr9_weights-ep95.csv",
                {
                    "acq_fn": "ExpectedOccurrenceEntropyReduction",
                    "seed": 42,
                    "method_type": "model-based",
                    "oracle": False,
                    "n_new": 10,
                    "search_resolution": 9,
                    "weights": "weights-ep95",
                },
            ),
            (
                # Older file names have no seed.
                "NewPlace_OracleRMSE_10-iter_sseasonal_e50_sr9_weights-ep74.csv",
                {
                    "acq_fn": "OracleRMSE",
                    "seed": None,
                    "method_type": "model-based",
                    "oracle": True,
                    "n_new": 10,
                    "search_resolution": 9,
                    "weights": "weights-ep74",
                },
            ),
        ],
    )
    def test_fields_from_file_name(self, name, expected):
        assert pf.placement_run_fields(f"outputs/abc/placement/x/{name}") == expected

    def test_context_dist_is_heuristic(self):
        fields = pf.placement_run_fields(
            "NewPlace_ContextDist_seed42_10-iter_sseasonal_e50_sr9_weights-ep95.csv"
        )
        assert fields["method_type"] == "heuristic"


class TestPlacementRunParameters:
    @pytest.mark.parametrize(
        "name",
        [
            "NewPlace_Random_seed42_10-iter_sseasonal_e50_sr9_weights-ep95.csv",
            "NewPlace_OracleRMSE_10-iter_sseasonal_e50_sr9_weights-ep95.csv",
            "AcqFn_ContextDist_seed42_10-iter_sseasonal_e50_sr9_weights-ep95.nc",
        ],
    )
    def test_leave_out_method_and_seed(self, name):
        assert pf.placement_run_parameters(f"outputs/abc/placement/x/{name}") == (
            "10-iter_sseasonal_e50_sr9_weights-ep95"
        )


class TestPlacementMapFile:
    def test_follows_placement_py_layout(self):
        suffix = "Random_seed44_10-iter_sseasonal_e50_sr9_weights-ep95"

        path = pf.placement_map_file(
            f"outputs/abc/placement/Random/NewPlace_{suffix}.csv"
        )

        assert path == f"outputs/abc/placement/figures/newplacements_{suffix}.jpg"


class TestPlacementCheckpointDir:
    def test_is_run_suffix_without_n_new(self):
        args = ("OracleRMSE", 7, "regular", 2, 18, "best-weights-stnval")
        path = pf.placement_checkpoint_dir("outputs/abc/placement/OracleRMSE", *args)

        suffix = pf.placement_run_suffix(args[0], args[1], 5, *args[2:])
        assert path == (
            "outputs/abc/placement/OracleRMSE/checkpoints/"
            + suffix.replace("_5-iter", "")
        )
