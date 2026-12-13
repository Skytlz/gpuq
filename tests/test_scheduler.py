import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpuq.scheduler import HostLoad, JobView, Policy, order, plan, shadow_time, simulate  # noqa: E402
from gpuq.units import fmt_cpus, fmt_temp, parse_cpus, parse_duration_s, parse_size_mb, parse_util  # noqa: E402

TOTAL, EXTERNAL = 12288, 1536  # 12 GiB card, desktop uses 1.5 GiB
POL = Policy(headroom_mb=512, util_cap=100, max_running=4, max_temp_c=83, backfill=True)
CAP = TOTAL - EXTERNAL - 512  # 10240 MiB usable by the queue


def J(id, vram=None, util=100, time_s=None, excl=False, prio=0, submit=None, start=None, actual=0, pos=None,
      cpus=None, mem=None, actual_cpus=0.0, actual_mem=0):
    return JobView(id=id, priority=prio, submit_ts=float(id if submit is None else submit), start_ts=start,
                   vram_mb=vram, util=util, time_s=time_s, exclusive=excl, actual_mb=actual, pos=pos,
                   cpus=cpus, mem_mb=mem, actual_cpus=actual_cpus, actual_mem_mb=actual_mem)


def C(id, cpus=None, mem=None, time_s=None, start=None, actual_cpus=0.0, actual_mem=0, **kw):
    """A CPU-only job."""
    j = J(id, vram=0, util=0, time_s=time_s, start=start, cpus=cpus, mem=mem, actual_cpus=actual_cpus,
          actual_mem=actual_mem, **kw)
    j.gpu = False
    return j


# 16 logical CPUs (the queue may fill 14), 64 GiB of RAM
def HOST(outside_cpus=0.0, outside_mem=8192):
    return HostLoad(ncpu=16, outside_cpus=outside_cpus, mem_total_mb=65536, outside_mem_mb=outside_mem)


def used(running):
    return EXTERNAL + sum(r.actual_mb for r in running)


def P(running, waiting, now=100.0, temp=50, policy=POL):
    return plan(now, running, waiting, TOTAL, used(running), temp, policy)


class Units(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(parse_size_mb("3.5G"), 3584)
        self.assertEqual(parse_size_mb("800M"), 800)
        self.assertEqual(parse_size_mb("2048"), 2048)
        self.assertEqual(parse_size_mb("1GiB"), 1024)
        with self.assertRaises(ValueError):
            parse_size_mb("lots")

    def test_durations(self):
        self.assertEqual(parse_duration_s("1h30m"), 5400)
        self.assertEqual(parse_duration_s("25m"), 1500)
        self.assertEqual(parse_duration_s("90s"), 90)
        self.assertEqual(parse_duration_s("90"), 90)
        with self.assertRaises(ValueError):
            parse_duration_s("soon")

    def test_temperatures_show_fahrenheit_too(self):
        self.assertEqual(fmt_temp(40), "40 °C (104 °F)")
        self.assertEqual(fmt_temp(83, space=""), "83°C (181°F)")  # 181.4
        self.assertEqual(fmt_temp(64.6), "65 °C (148 °F)")  # 148.28: each from the reading, not the other
        self.assertEqual(fmt_temp(None), "-")

    def test_cores(self):
        self.assertEqual(parse_cpus("4"), 4.0)
        self.assertEqual(parse_cpus("1.5"), 1.5)
        for bad in ("0", "-2", "lots", "nan"):
            with self.assertRaises(ValueError):
                parse_cpus(bad)
        self.assertEqual([fmt_cpus(x) for x in (4, 1.5, 0.25, 12.345, 0, None)], ["4", "1.5", "0.25", "12.3", "0", "-"])

    def test_util(self):
        self.assertEqual(parse_util("60%"), 60)
        self.assertEqual(parse_util("0.6"), 60)
        self.assertEqual(parse_util("250"), 100)


class Admission(unittest.TestCase):
    def test_empty_gpu_admits_head(self):
        self.assertEqual(P([], [J(1, vram=4000, util=50)]), [1])

    def test_co_scheduling_within_budgets(self):
        self.assertEqual(P([], [J(1, 4000, 40), J(2, 4000, 40), J(3, 4000, 40)]), [1, 2])  # 3rd: util 120 > 100

    def test_vram_budget_respects_external_usage(self):
        # 6000 + 5000 > 10240 usable -> second must wait
        self.assertEqual(P([], [J(1, 6000, 30), J(2, 5000, 30)]), [1])

    def test_measured_usage_above_estimate_is_charged(self):
        running = [J(1, vram=2000, util=30, start=0, actual=7000)]
        self.assertEqual(P(running, [J(2, 4000, 30)]), [])  # 7000 + 4000 > 10240
        self.assertEqual(P(running, [J(3, 3000, 30)]), [3])

    def test_exclusive_runs_alone(self):
        self.assertEqual(P([], [J(1, excl=True), J(2, 1000, 10)]), [1])
        self.assertEqual(P([J(1, excl=True, start=0)], [J(2, 1000, 10)]), [])
        self.assertEqual(P([J(1, 1000, 10, start=0)], [J(2, excl=True)]), [])

    def test_progress_guarantee_for_oversized_job(self):
        self.assertEqual(P([], [J(1, vram=20000, util=100)]), [1])

    def test_max_running(self):
        pol = Policy(headroom_mb=512, util_cap=100, max_running=2)
        self.assertEqual(P([], [J(i, 500, 10) for i in range(1, 5)], policy=pol), [1, 2])

    def test_priority_then_fifo(self):
        waiting = [J(1, 6000, 60), J(2, 6000, 60, prio=5), J(3, 6000, 60)]
        self.assertEqual(P([], waiting), [2])

    def test_queue_position_decides_order(self):
        # Positions (from `gpuq move`) override priority and submission order...
        jobs = [J(1, prio=5, pos=3.0), J(2, pos=1.0), J(3, prio=-1, pos=2.0)]
        self.assertEqual([j.id for j in order(jobs)], [2, 3, 1])
        # ...and the head of that order is what gets admitted.
        self.assertEqual(P([J(9, excl=True, start=0)], jobs), [])
        self.assertEqual(P([], [J(1, vram=8000, util=50, pos=2.0), J(2, vram=8000, util=50, pos=1.0)]), [2])

    def test_jobs_without_position_go_last_by_priority_then_fifo(self):
        # Queued by an older gpuq: no position yet.
        jobs = [J(1), J(2, prio=3), J(3, pos=5.0), J(4, prio=3, submit=0.5)]
        self.assertEqual([j.id for j in order(jobs)], [3, 4, 2, 1])

    def test_hot_gpu_blocks_co_runners_only(self):
        running = [J(1, 2000, 30, start=0, time_s=600)]
        self.assertEqual(P(running, [J(2, 1000, 10)], temp=85), [])
        self.assertEqual(P([], [J(2, 1000, 10)], temp=85), [2])  # alone is fine


class CoresAndRam(unittest.TestCase):
    """Cores and RAM (scheduler.py): CPU-only jobs wait for both, GPU jobs for RAM only."""

    def P(self, running, waiting, host=None, temp=50, policy=POL):
        return plan(100.0, running, waiting, TOTAL, used(running), temp, policy, host or HOST())

    def test_cpu_jobs_share_the_cores(self):
        running = [C(1, cpus=8, start=0)]
        self.assertEqual(self.P(running, [C(2, cpus=6)]), [2])  # 8 + 6 = 14: all of them
        self.assertEqual(self.P(running, [C(2, cpus=7)]), [])

    def test_cores_busy_outside_the_queue_count(self):
        running = [C(1, cpus=2, start=0)]
        self.assertEqual(self.P(running, [C(2, cpus=4)], HOST(outside_cpus=8)), [2])  # 2 + 4 <= 14 - 8
        self.assertEqual(self.P(running, [C(2, cpus=4)], HOST(outside_cpus=9)), [])
        # ... but with nothing of the queue's running, the head job starts anyway (progress)
        self.assertEqual(self.P([], [C(2, cpus=4)], HOST(outside_cpus=15)), [2])

    def test_a_job_is_charged_what_it_uses_when_more_than_it_said(self):
        self.assertEqual(self.P([C(1, cpus=2, actual_cpus=10, start=0)], [C(2, cpus=4)]), [2])  # 10 + 4 = 14
        self.assertEqual(self.P([C(1, cpus=2, actual_cpus=11, start=0)], [C(2, cpus=4)]), [])
        self.assertEqual(self.P([C(1, cpus=2, actual_mem=48000, start=0)], [C(2, cpus=1, mem=8192)]), [])

    def test_ram(self):
        # 65536 - 8192 outside - 4096 headroom = 53248 MiB for the queue
        running = [C(1, cpus=1, mem=40000, start=0)]
        self.assertEqual(self.P(running, [C(2, cpus=1, mem=13000)]), [2])
        self.assertEqual(self.P(running, [C(2, cpus=1, mem=14000)]), [])

    def test_gpu_jobs_dont_wait_for_cores(self):
        # A busy computer slows a GPU job down, but an idle GPU does nothing at all.
        self.assertEqual(self.P([C(1, cpus=14, start=0)], [J(2, 1000, 10)]), [2])
        self.assertEqual(self.P([C(1, cpus=14, start=0)], [J(2, excl=True)]), [2])  # caught by the guard
        self.assertEqual(self.P([C(1, cpus=4, start=0)], [J(2, 1000, 10, cpus=8)], HOST(outside_cpus=12)), [2])

    def test_gpu_jobs_cores_still_count(self):
        running = [J(1, 1000, 10, cpus=4, start=0)]
        self.assertEqual(self.P(running, [C(2, cpus=10)]), [2])  # 4 + 10 = 14
        self.assertEqual(self.P(running, [C(2, cpus=11)]), [])
        self.assertEqual(self.P([J(1, 1000, 10, start=0)], [C(2, cpus=14)]), [])  # one core by default

    def test_gpu_jobs_wait_for_ram(self):
        running = [C(1, cpus=1, mem=50000, start=0)]  # of 53248 for the queue
        self.assertEqual(self.P(running, [J(2, 1000, 10, mem=4000)]), [])
        self.assertEqual(self.P(running, [J(2, 1000, 10, mem=3000)]), [2])

    def test_a_gpu_job_passes_a_cpu_job_waiting_for_cores(self):
        running = [C(1, cpus=8, start=0)]  # no runtime: nothing could backfill behind job 2
        self.assertEqual(self.P(running, [C(2, cpus=8), J(3, 1000, 10)]), [3])
        self.assertEqual(self.P(running, [C(2, cpus=8), J(3, excl=True)]), [3])
        # ...but not a CPU-only one
        self.assertEqual(self.P(running, [C(2, cpus=8), C(3, cpus=2)]), [])

    def test_gpu_jobs_keep_their_order_among_themselves(self):
        running = [J(1, 4000, 70, start=0), C(2, cpus=8, start=0)]
        waiting = [C(3, cpus=8), J(4, 1000, 60), J(5, 1000, 20)]  # job 4 waits for saturation
        self.assertEqual(self.P(running, waiting), [])  # job 5 may not pass job 4 (no runtimes)
        running = [J(1, 4000, 70, start=0, time_s=600), C(2, cpus=8, start=0)]
        waiting = [C(3, cpus=8), J(4, 1000, 60), J(5, 1000, 20, time_s=60)]
        self.assertEqual(self.P(running, waiting), [5])  # ends before job 4 could start

    def test_cpu_jobs_skip_the_gpu_checks(self):
        gpu_full = [J(1, excl=True, start=0)]  # the whole GPU
        self.assertEqual(self.P(gpu_full, [C(2, cpus=4), J(3, 1000, 10)]), [2])
        slots = [J(i, 1000, 10, start=0) for i in range(1, 5)]  # max_running GPU jobs
        self.assertEqual(self.P(slots, [J(5, 1000, 10), C(6, cpus=2)]), [6])
        self.assertEqual(self.P([J(1, 2000, 30, start=0)], [J(2, 1000, 10), C(3, cpus=2)], temp=85), [3])

    def test_a_cpu_job_passes_a_gpu_job_waiting_for_the_gpu_only_if_it_leaves_it_ram(self):
        gpu_full = [J(1, excl=True, start=0)]  # no runtime: nothing could backfill behind job 2
        self.assertEqual(self.P(gpu_full, [J(2, 1000, 10, mem=30000), C(3, cpus=12, mem=20000)]), [3])
        self.assertEqual(self.P(gpu_full, [J(2, 1000, 10, mem=30000), C(3, cpus=12, mem=30000)]), [])

    def test_cpu_jobs_keep_their_order_behind_a_gpu_job(self):
        slots = [J(i, 1000, 10, start=0) for i in range(1, 5)]
        # job 6 waits for cores: job 7, behind it, may not take them (nothing says when job 6 could start)
        self.assertEqual(self.P(slots, [J(5, 1000, 10), C(6, cpus=12), C(7, cpus=2)]), [])
        timed = [J(i, 1000, 10, start=0, time_s=600) for i in range(1, 5)]
        self.assertEqual(self.P(timed, [J(5, 1000, 10), C(6, cpus=12), C(7, cpus=2, time_s=60)]), [7])  # ends first

    def test_an_exclusive_job_may_start_next_to_cpu_jobs(self):
        self.assertEqual(self.P([C(1, cpus=4, start=0)], [J(2, excl=True)]), [2])
        self.assertEqual(self.P([C(1, cpus=4, start=0), J(2, 1000, 10, start=0)], [J(3, excl=True)]), [])

    def test_unknown_load_limits_nothing(self):
        self.assertEqual(plan(100.0, [C(1, cpus=100, start=0)], [C(2, cpus=100)], TOTAL, EXTERNAL, 50, POL, None), [2])

    def test_cpu_cap(self):
        pol = Policy(headroom_mb=512, cpu_cap=8)
        self.assertEqual(self.P([C(1, cpus=4, start=0)], [C(2, cpus=5)], policy=pol), [])
        self.assertEqual(self.P([C(1, cpus=4, start=0)], [C(2, cpus=4)], policy=pol), [2])

    def test_eta_counts_cores(self):
        running = [C(1, cpus=8, time_s=600, start=0)]
        eta = simulate(100, running, [C(2, cpus=8, time_s=60), C(3, cpus=4, time_s=60)], TOTAL, used(running),
                       POL, HOST())
        self.assertEqual(eta[2], 600)  # 8 + 8 > 14: after job 1
        self.assertEqual(eta[3], 100)  # 8 + 4 fits, and it ends before job 2 could start: backfills


class Backfill(unittest.TestCase):
    def setUp(self):
        # job 1 runs until t=1000 with 70% util; head job 2 needs 60% -> blocked until 1000
        self.running = [J(1, 4000, 70, time_s=1000, start=0)]

    def test_shadow_time(self):
        self.assertEqual(shadow_time(100, J(2, 4000, 60), self.running, CAP, POL), 1000)

    def test_shadow_time_skips_jobs_without_runtime(self):
        # Job 9 (no runtime) never ends, but job 2 fits next to it once job 1 has ended.
        running = self.running + [J(9, 1000, 20, start=0)]
        self.assertEqual(shadow_time(100, J(2, 4000, 60), running, CAP, POL), 1000)  # 20 + 60 after job 1
        self.assertIsNone(shadow_time(100, J(2, 4000, 90), running, CAP, POL))  # 20 + 90 > 100: not while job 9 runs

    def test_short_job_backfills(self):
        waiting = [J(2, 4000, 60, time_s=600), J(3, 1000, 20, time_s=300)]
        self.assertEqual(P(self.running, waiting), [3])  # ends at 400 <= 1000

    def test_long_job_does_not_backfill(self):
        waiting = [J(2, 4000, 60, time_s=600), J(3, 1000, 20, time_s=5000)]
        self.assertEqual(P(self.running, waiting), [])

    def test_unknown_runtime_job_never_backfills(self):
        waiting = [J(2, 4000, 60, time_s=600), J(3, 1000, 20, time_s=None)]
        self.assertEqual(P(self.running, waiting), [])

    def test_no_backfill_when_running_job_has_no_estimate(self):
        running = [J(1, 4000, 70, time_s=None, start=0)]
        waiting = [J(2, 4000, 60), J(3, 1000, 20, time_s=10)]
        self.assertEqual(P(running, waiting), [])

    def test_backfill_disabled(self):
        pol = Policy(headroom_mb=512, backfill=False)
        waiting = [J(2, 4000, 60, time_s=600), J(3, 1000, 20, time_s=300)]
        self.assertEqual(P(self.running, waiting, policy=pol), [])


class Simulation(unittest.TestCase):
    def test_eta_chain(self):
        running = [J(1, 4000, 70, time_s=1000, start=0)]
        waiting = [J(2, 4000, 60, time_s=600), J(3, 4000, 60, time_s=100)]
        eta = simulate(100, running, waiting, TOTAL, used(running), POL)
        self.assertEqual(eta[2], 1000)   # after job 1
        self.assertEqual(eta[3], 1600)   # after job 2 (2+3 = 120% util)

    def test_unknown_when_blocked_by_unbounded_job(self):
        running = [J(1, excl=True, start=0)]
        eta = simulate(100, running, [J(2, 1000, 10, time_s=60)], TOTAL, used(running), POL)
        self.assertIsNone(eta[2])


if __name__ == "__main__":
    unittest.main()
