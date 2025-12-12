#!/bin/bash
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

set -e
set -u

source tests/scripts/setup-pytest-env.sh
export PYTHONPATH=${PYTHONPATH}:${TVM_PATH}/apps/extension/python
export LD_LIBRARY_PATH="build:${LD_LIBRARY_PATH:-}"

##########
# need to match same paths as used in the tvm/docker/Dockerfile.ci_cpu file
export TVM_VENV=/venv/apache-tvm-py3.7
echo "*** INFO: TVM_VENV=${TVM_VENV}"
export PATH=${TVM_VENV}/bin:${PATH}
echo "*** INFO: PATH=${PATH}"
# Disable .local directory from affecting CI.
export PYTHONNOUSERSITE=1
echo "*** INFO: PYTHONNOUSERSITE=${PYTHONNOUSERSITE}"
##########

# to avoid CI CPU thread throttling.
export TVM_BIND_THREADS=0
export TVM_NUM_THREADS=2

# NOTE: also set by task_python_integration_gpuonly.sh.
if [ -z "${TVM_INTEGRATION_TESTSUITE_NAME:-}" ]; then
    TVM_INTEGRATION_TESTSUITE_NAME=python-integration
fi

# cleanup pycache
find . -type f -path "*.pyc" | xargs rm -f

# Test TVM
make cython3

# Test extern package
cd apps/extension
rm -rf lib
make
cd ../..

# for test_mrvl
#pip3 install --upgrade pip setuptools wheel
pip3 install --upgrade pip setuptools
pip3 install gluoncv

# run_pytest ctypes ${TVM_INTEGRATION_TESTSUITE_NAME}-contrib --log-cli-level=DEBUG tests/python/contrib/test_mrvl
run_pytest ctypes ${TVM_INTEGRATION_TESTSUITE_NAME}-contrib tests/python/contrib/test_mrvl
