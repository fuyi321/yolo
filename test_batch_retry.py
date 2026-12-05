import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
FAKE = """
import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--name')
p.add_argument('--batch',type=int)
a,_=p.parse_known_args()
case=os.environ['TEST_CASE']
if a.name=='p2':
    if case=='oom' and a.batch>4:
        print('RuntimeError: CUDA out of memory.')
        raise SystemExit(1)
    if case=='error':
        print('file missing')
        raise SystemExit(1)
    if case=='swallowed':
        print('torch.cuda.OutOfMemoryError: CUDA out of memory')
        raise SystemExit(0)
    if case=='missing':
        raise SystemExit(0)
r=Path(os.environ['RUNS'])/a.name
(r/'weights').mkdir(parents=True)
(r/'weights/best.pt').write_text('mock')
(r/'results.csv').write_text(chr(10).join(['epoch,time','1,0.4','']))
(r/'DONE').write_text('mock')
(r/'metrics.json').write_text(json.dumps({'batch':a.batch}))
(r/'args.yaml').write_text('batch: '+str(a.batch)+chr(10))
"""


class TestBatchRetry(unittest.TestCase):
    def run_group(self, case, batch, publish=False):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            script = path / "fake.py"
            script.write_text(FAKE, encoding="utf-8")
            argv = [sys.executable, str(HERE/"batch_retry.py"), "--runs", str(path/"runs"),
                    "--script", str(script), "--group", "unit", "--batch", str(batch),
                    "--experiment", "base:T:1280:base.pt", "--experiment", "p2:T:1280:p2.yaml"]
            if publish:
                argv.append("--publish")
                stale = path/"runs"/"base"
                stale.mkdir(parents=True)
                (stale/"old.txt").write_text("preserve")
            p = subprocess.run(argv, env=dict(os.environ, TEST_CASE=case), capture_output=True, text=True)
            files = list(path.glob("runs/_attempts/unit/*/manifest.json"))
            self.assertEqual(len(files), 1, p.stdout + p.stderr)
            data = json.loads(files[0].read_text(encoding="utf-8"))
            if publish:
                for name in ("base", "p2"):
                    payload = json.loads((path/"runs"/name/"metrics.json").read_text())
                    self.assertEqual(payload["batch"], 4)
                self.assertTrue((files[0].parent/"previous_outputs"/"base"/"old.txt").exists())
                self.assertTrue((files[0].parent/"batch_8"/"base"/"metrics.json").exists())
                again = subprocess.run(argv, env=dict(os.environ, TEST_CASE="error"), capture_output=True, text=True)
                self.assertEqual(again.returncode, 0, again.stderr)
                self.assertIn("Already completed", again.stdout)
            return p.returncode, data

    def test_shared_batch_and_preserved_attempts(self):
        rc, data = self.run_group("oom", 16)
        self.assertEqual(rc, 0)
        self.assertEqual(data["actual_batch"], 4)
        self.assertEqual([a["batch"] for a in data["attempts"]], [16, 8, 4])
        self.assertEqual([[b["status"] for b in a["experiments"]] for a in data["attempts"]],
                         [["ok", "oom"], ["ok", "oom"], ["ok", "ok"]])

    def test_promote_only_complete_pair_and_reuse(self):
        rc, data = self.run_group("oom", 8, publish=True)
        self.assertEqual((rc, data["actual_batch"]), (0, 4))

    def test_non_oom_has_no_retry(self):
        rc, data = self.run_group("error", 8)
        self.assertEqual((rc, data["status"], len(data["attempts"])), (1, "failed", 1))

    def test_no_false_success_for_swallowed_oom(self):
        rc, data = self.run_group("swallowed", 8)
        self.assertEqual((rc, data["status"], len(data["attempts"])), (75, "oom", 2))

    def test_no_success_without_artifacts(self):
        rc, data = self.run_group("missing", 8)
        self.assertEqual((rc, data["status"], len(data["attempts"])),
                         (1, "missing_or_inconsistent_artifacts", 1))


if __name__ == "__main__":
    unittest.main()
