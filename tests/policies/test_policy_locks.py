# Project RoboOrchard
#
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Check editable server metadata without installing GPU runtimes."""

import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]


def server_requirements(project):
    """Include the extra markers that uv records even for unused extras."""
    requirements = {Requirement(dep) for dep in project["dependencies"]}
    for extra, deps in project.get("optional-dependencies", {}).items():
        for dep in deps:
            req = Requirement(dep)
            marker = f"extra == '{extra}'"
            if req.marker:
                marker = f"({req.marker}) and {marker}"
            req.marker = Marker(marker)
            requirements.add(req)
    return requirements


@pytest.mark.parametrize("model", ["dream1", "molmoact2"])
def test_policy_lock_editable_server_matches_project_metadata(model):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    directory = ROOT / "impolicyhub" / "policy" / model
    lock = tomllib.loads((directory / "uv.lock").read_text())
    name = canonicalize_name(project["name"])
    (server,) = (pkg for pkg in lock["package"] if pkg["name"] == name)
    assert (directory / server["source"]["editable"]).resolve() == ROOT
    assert server["version"] == project["version"]

    metadata = server["metadata"]
    locked = set()
    for dep in metadata["requires-dist"]:
        spec = dep["name"] + dep.get("specifier", "")
        if "marker" in dep:
            spec += "; " + dep["marker"]
        locked.add(Requirement(spec))
    assert locked == server_requirements(project)
    assert set(metadata.get("provides-extras", [])) == set(
        project.get("optional-dependencies", {})
    )
