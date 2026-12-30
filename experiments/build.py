"""Package the original zipimport-based workers. No jobs are submitted."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

root = Path(__file__).resolve().parent
out = root.parent / 'build'
out.mkdir(exist_ok=True)
for name in ['soy_c15','soy_podload','soybean_adapt']:
    path = out / (name + '.zip')
    with ZipFile(path,'w',ZIP_DEFLATED) as archive:
        for item in sorted((root/name).iterdir()):
            if item.is_file():
                archive.write(item,item.name)
    if '--test' in sys.argv:
        subprocess.run([sys.executable,str(path),'selftest' if name=='soybean_adapt' else 'test'],check=True)
