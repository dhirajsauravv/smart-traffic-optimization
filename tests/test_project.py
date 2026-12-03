"""Fast offline and SUMO integration checks. Run with unittest discovery."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from src.utils.config import settings,validate,DIRECTIONS,ROOT
from src.simulation.network import build,checked_states
from src.simulation.demand import generate
from src.simulation.manager import Simulation
from src.controllers.signal import advance,decision,feasible
from src.features.state import encode
from src.data_collection.episodes import cost,fingerprint,restore,rollout
from src.models.train import directory,load_model
from src.preprocessing.splits import partition
import pandas as pd

class IntersectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(dir=ROOT)
        cls.folder=Path(cls.temp.name)
        cls.c=settings()
        cls.net=build(cls.c,cls.folder/"net")
        cls.cfg=generate(cls.c,"moderate",11,cls.folder/"routes",cls.net)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_network_conflicts_and_clearance(self):
        states=checked_states(self.net)
        self.assertEqual(len(set(states)),4)
        phases=ET.parse(self.net.parent/"signals.add.xml").findall(".//phase")
        for i,green in enumerate(states):
            self.assertEqual(green.count("G"),3)
            triple=phases[i*3:i*3+3]
            self.assertEqual([p.get("state") for p in triple],[green,green.replace("G","y"),"r"*12])
            self.assertEqual([int(p.get("duration")) for p in triple[1:]],[3,2])

    def test_connected_reproducible_routes(self):
        path=self.cfg.parent/"traffic.rou.xml"
        before=path.read_bytes()
        generate(self.c,"moderate",11,self.cfg.parent,self.net)
        self.assertEqual(before,path.read_bytes())
        connections={(x.get("from"),x.get("to")) for x in ET.parse(self.net).findall(".//connection[@tl]")}
        vehicles=ET.parse(path).findall("vehicle")
        self.assertGreater(len(vehicles),0)
        self.assertTrue(all(tuple(v.find("route").get("edges").split()) in connections for v in vehicles))
        self.assertEqual(len({v.get("id") for v in vehicles}),len(vehicles))

    def test_objective(self):
        c=self.c
        self.assertEqual(cost(c,0,0,0,0,0),0)
        self.assertAlmostEqual(cost(c,120*30,120*20,1,120,0),1)
        self.assertGreater(cost(c,0,0,0,0,2),0)

    def test_constraints_and_starvation(self):
        with self.assertRaises(ValueError):
            validate(dict(self.c,max_red=20))
        sim=SimpleNamespace(c=self.c,upcoming=0,t=135,last=[125,0,80,90])
        self.assertEqual(feasible(sim),[10])
        sim.t=0;sim.last=[0]*4
        self.assertEqual(feasible(sim),[10,30,60])

    def test_split_integrity(self):
        c=self.c
        group=pd.DataFrame([dict(seed=seed,scenario=sc,time=1,candidate=g) for seed in c["seeds"] for sc in ["moderate","ns"] for g in c["candidates"]])
        group["split"]=partition(group,c)
        self.assertTrue((group.groupby("seed").split.nunique()==1).all())
        self.assertTrue((group.groupby(["seed","scenario","time"]).split.nunique()==1).all())
        self.assertEqual(partition(pd.DataFrame([dict(seed=55,scenario="surge")]),c)[0],"unseen")

    def test_lifecycle_features_and_replay(self):
        sim=Simulation(self.cfg,self.c,"moderate",11)
        with self.assertRaisesRegex(RuntimeError,"intentional exit"):
            with sim:
                past={}
                while not (sim.t>=20 and decision(sim)):
                    event=advance(sim)
                    if event:past[sim.t]=event["green"]
                    sim.tick()
                sim.upcoming=(sim.phase//3+1)%4
                t=sim.t
                key=fingerprint(sim)
                x=encode(sim)
                self.assertEqual(x["total_queue"],sum(x[d+"_queue"] for d in DIRECTIONS))
                self.assertFalse({"cost","terminal","best_green","time","seed","scenario"} & x.keys())
                outcome=rollout(sim,10)
                restore(sim,past,t,key)
                self.assertEqual(encode(sim),x)
                self.assertEqual(rollout(sim,10),outcome)
                raise RuntimeError("intentional exit")
        self.assertIsNone(sim.conn)

    def test_inference_and_fallback(self):
        class Broken:
            def predict(self,*args):raise ValueError("test failure")
        with Simulation(self.cfg,self.c,"moderate",11) as sim:
            event=advance(sim,"rf",Broken())
            self.assertEqual(event["override"],"rule fallback")
            for name in ("rf","xgb"):
                if (directory(self.c)/f"{name}.joblib").exists():
                    sim.reset(reload=True)
                    event=advance(sim,name,load_model(self.c,name))
                    self.assertIn(event["green"],self.c["candidates"])
                    self.assertNotEqual(event["override"],"rule fallback")

