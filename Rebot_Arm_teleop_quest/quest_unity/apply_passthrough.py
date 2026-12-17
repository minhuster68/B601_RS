#!/usr/bin/env python3
"""Apply B601 passthrough additions to a checkout of PickNik's Unity project."""
import argparse
import json
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('project', type=Path, help='Path to UnityProject, not repository root')
args = parser.parse_args()
project = args.project.resolve()
manifest = project / 'Packages/manifest.json'
if not manifest.is_file() or not (project / 'Assets/ROSPublishers.cs').is_file():
    parser.error('Expected PickNik UnityProject with Assets/ROSPublishers.cs')
data = json.loads(manifest.read_text())
data['dependencies']['com.unity.xr.meta-openxr'] = '2.1.0'
data['dependencies']['com.unity.xr.arfoundation'] = '6.1.1'
manifest.write_text(json.dumps(data, indent=2) + '\n')
source = Path(__file__).parent / 'passthrough'
shutil.copytree(source, project / 'Assets/B601Passthrough', dirs_exist_ok=True)
print('Applied passthrough files. Open Unity and follow Rebot_Arm_teleop_quest/quest_unity/README.md to enable Android features and build.')
