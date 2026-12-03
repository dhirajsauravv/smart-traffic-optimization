"""Execute notebooks with this interpreter, writing actual outputs into each notebook."""
import os
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from src.utils.config import ROOT
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

def run():
    runtime=ROOT/".runtime"/"jupyter"
    runtime.mkdir(parents=True,exist_ok=True)
    for k in ["JUPYTER_RUNTIME_DIR","IPYTHONDIR","MPLCONFIGDIR"]:
        os.environ[k]=str(runtime/k)
        Path(os.environ[k]).mkdir(exist_ok=True)
    for file in sorted((ROOT/"notebooks").glob("*.ipynb")):
        nb=nbformat.read(file,as_version=4)
        manager=KernelManager(kernel_name="python3")
        manager.kernel_spec.argv=[sys.executable,"-c",
            "from src.utils.config import ROOT; from ipykernel.kernelapp import IPKernelApp; IPKernelApp.launch_instance()",
            "-f","{connection_file}"]
        client=NotebookClient(nb,km=manager,timeout=120,resources={"metadata":{"path":str(ROOT)}})
        try:
            client.execute()
            nbformat.write(nb,file)
            print("Executed",file.name,flush=True)
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
if __name__=="__main__":run()

