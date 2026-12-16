import time

from ds_greenland.utils.timing import StageTimer


class TestStageTimer:
    def test_records_laps_in_order(self):
        timer = StageTimer()
        timer.lap("first")
        time.sleep(0.01)
        timer.lap("second")

        assert list(timer.timings) == ["first", "second"]
        assert timer.timings["first"] >= 0
        assert timer.timings["second"] >= 0.01

    def test_repeated_laps_add_up(self):
        timer = StageTimer()
        for _ in range(2):
            time.sleep(0.01)
            timer.lap("loop")
            timer.lap("other")

        assert list(timer.timings) == ["loop", "other"]
        assert timer.timings["loop"] >= 0.02

    def test_summary_formats_seconds(self):
        timer = StageTimer()
        timer.timings = {"load_data": 12.345, "predict": 0.04}

        assert timer.summary() == "load_data 12.3, predict 0.0"
