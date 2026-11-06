import json

from src.training.run_queue import default_queue, done_ids, pending, run_id


def test_queue_content_and_order():
    q = default_queue()
    assert len(q) == 15                       # 3 graines x (4 fractions fr2bam + 1 bam2fr)
    assert q[0] == ("fr2bam", 1.0, 0) and q[4] == ("bam2fr", 1.0, 0)
    assert {s for _, _, s in q[:5]} == {0}    # une graine entière avant la suivante
    assert len({run_id(*x) for x in q}) == 15


def test_run_id_matches_train_script_format():
    # train_baseline écrit f"baseline_{direction}_f{fraction}_s{seed}" (fraction en float)
    assert run_id("fr2bam", 0.1, 2) == "baseline_fr2bam_f0.1_s2"
    assert run_id("fr2bam", 1.0, 0) == "baseline_fr2bam_f1.0_s0"


def test_pending_skips_finished_runs(tmp_path):
    p = tmp_path / "runs.jsonl"
    with open(p, "w") as f:
        for rid in ("baseline_fr2bam_f1.0_s0", "baseline_fr2bam_f0.5_s0"):
            for ts in ("test_in", "test_ood"):  # une ligne par jeu de test : doublons ok
                f.write(json.dumps({"run_id": rid, "testset": ts}) + "\n")
    done = done_ids(p)
    todo = pending(default_queue(), done)
    assert len(todo) == 13
    assert ("fr2bam", 1.0, 0) not in todo and ("fr2bam", 0.25, 0) in todo
    assert done_ids(tmp_path / "absent.jsonl") == set()


def test_claim_is_exclusive_and_releasable(tmp_path):
    from src.training.run_queue import release, reset_locks, try_claim
    d = tmp_path / "claims"
    assert try_claim(d, "run_a") is True
    assert try_claim(d, "run_a") is False      # déjà pris par quelqu'un d'autre
    assert try_claim(d, "run_b") is True       # un autre run reste libre
    release(d, "run_a")
    assert try_claim(d, "run_a") is True       # de nouveau libre après release
    assert reset_locks(d) == 2
    assert try_claim(d, "run_b") is True


def test_two_workers_never_take_the_same_run(tmp_path):
    import multiprocessing as mp
    from src.training.run_queue import default_queue, run_id, try_claim
    ids = [run_id(*x) for x in default_queue()]

    def worker(q):
        q.put([r for r in ids if try_claim(tmp_path / "claims", r)])

    q = mp.Queue()
    ps = [mp.Process(target=worker, args=(q,)) for _ in range(4)]
    [p.start() for p in ps]
    got = [q.get() for _ in ps]
    [p.join() for p in ps]
    flat = [r for g in got for r in g]
    assert sorted(flat) == sorted(ids) and len(flat) == len(set(flat)) == 15
