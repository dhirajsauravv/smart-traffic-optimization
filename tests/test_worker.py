"""Exercise the actual live subprocess and command channel without a browser."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from dashboard.components.ipc import publish,read
from src.utils.config import ROOT,settings

class WorkerLifecycle(unittest.TestCase):
    def test_pause_resume_stop(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            folder=Path(temp)
            publish(folder/"job.json",dict(settings=settings(),scenario="low",seed=9,controller="fixed"))
            def command(mode):
                publish(folder/"control.json",dict(mode=mode,speed=8,heartbeat=time.time()))
            command("run")
            process=subprocess.Popen([sys.executable,"-m","dashboard.worker",str(folder)],cwd=ROOT)
            def frame_after(t):
                deadline=time.monotonic()+60
                while time.monotonic()<deadline and process.poll() is None:
                    if (folder/"frame.json").exists():
                        frame=read(folder/"frame.json")
                        if frame["time"]>t:return frame
                    time.sleep(.05)
                self.fail("Worker produced no timely frame")
            try:
                frame_after(1)
                command("pause")
                time.sleep(.5)
                t=read(folder/"frame.json")["time"]
                time.sleep(.35)
                self.assertEqual(read(folder/"frame.json")["time"],t)
                command("run")
                frame_after(t)
            finally:
                command("stop")
                process.wait(timeout=60)
            self.assertEqual(process.returncode,0)
            self.assertTrue(read(folder/"status.json")["ok"])
            self.assertTrue((folder/"decisions.csv").exists())

