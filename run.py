import subprocess
import sys
import os

if sys.platform == "win32":
    activate_cmd = ["cmd", "/c", "call", "finetune_env\\Scripts\\activate.bat", "&&", "python", "fine.py"]
    subprocess.run(activate_cmd)
elif sys.platform == "darwin":
    activate_cmd = ["bash", "-c", "source finetune_env/bin/activate && python fine.py"]
    subprocess.run(activate_cmd)
else:
    activate_cmd = ["bash", "-c", "source finetune_env/bin/activate && python fine.py"]
    subprocess.run(activate_cmd)
