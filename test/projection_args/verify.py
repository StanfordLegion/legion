#!/usr/bin/env python3

# Copyright 2026 Stanford University, NVIDIA Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run the projection argument regression and verify its Legion Spy logs."""

import pathlib
import re
import subprocess
import sys
import tempfile


def main():
    root = pathlib.Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix='legion-projection-args-') as directory:
        subprocess.check_call(sys.argv[1:] + [
            '-ll:report_sparsity_leaks', '-lg:spy', '2',
            '-logfile', str(pathlib.Path(directory) / 'spy_%.log')])
        logs = sorted(pathlib.Path(directory).glob('spy_*.log'))
        assert logs, 'The runtime did not generate any Spy logs'
        text = '\n'.join(log.read_text() for log in logs)
        requirements = {}
        for uid, args_hash in re.findall(
                r'Logical Requirement Projection ([0-9]+) 0 1 ([0-9]+)', text):
            uid, args_hash = int(uid), int(args_hash)
            assert uid not in requirements or requirements[uid] == args_hash
            requirements[uid] = args_hash
        contexts = {}
        for context, uid in re.findall(r'Index Task ([0-9]+) 1 ([0-9]+) write', text):
            contexts.setdefault(int(context), set()).add(int(uid))
        assert contexts, 'No argument-using index tasks were logged'
        reference = None
        for uids in contexts.values():
            hashes = [requirements[uid] for uid in sorted(uids)]
            assert len(hashes) == 5
            # Identical bytes in separate buffers agree, different bytes and
            # lengths differ, and the requirement without arguments uses zero.
            assert hashes[0] == hashes[1]
            assert len(set(hashes)) == 4
            assert hashes[-1] == 0
            assert reference is None or hashes == reference
            reference = hashes
        if '-replicate' in sys.argv:
            shards = set(re.findall(r'Replicate Shard [0-9]+ ([0-9]+) [0-9]+', text))
            assert len(shards) > 1, 'The replicated test needs multiple shards'
        subprocess.check_call([
            sys.executable, str(root / 'tools' / 'legion_spy.py'), '-lapc',
        ] + [str(log) for log in logs], cwd=directory)


if __name__ == '__main__':
    main()
