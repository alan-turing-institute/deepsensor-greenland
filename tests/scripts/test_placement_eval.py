import pytest

import ds_greenland.scripts.placement_eval as pe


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
                },
            ),
        ],
    )
    def test_fields_from_file_name(self, name, expected):
        assert pe.placement_run_fields(f"outputs/abc/placement/x/{name}") == expected

    def test_placement_map_file_follows_placement_py_layout(self):
        suffix = "Random_seed44_10-iter_sseasonal_e50_sr9_weights-ep95"

        path = pe.placement_map_file(
            f"outputs/abc/placement/Random/NewPlace_{suffix}.csv"
        )

        assert path == f"outputs/abc/placement/figures/newplacements_{suffix}.jpg"

    def test_context_dist_is_heuristic(self):
        fields = pe.placement_run_fields(
            "NewPlace_ContextDist_seed42_10-iter_sseasonal_e50_sr9_weights-ep95.csv"
        )
        assert fields["method_type"] == "heuristic"
