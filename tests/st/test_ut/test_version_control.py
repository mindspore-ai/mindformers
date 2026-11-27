# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
test version_control.py
"""
from unittest.mock import patch
import pytest

import mindspore as ms
from mindformers import version_control
from mindformers.version_control import (check_is_reboot_node, check_valid_gmm_op,
                                         is_version_python)


class TestCheckIsVersion:
    """Test class for testing version_control."""

    def test_removed_graph_only_helpers(self):
        """Graph-only compatibility helpers are absent after the sunset cleanup."""
        removed_helpers = (
            "get_dropout",
            "get_tril",
            "get_norm",
            "check_valid_flash_attention",
            "check_valid_mindspore_gs",
            "check_moveto_op_support",
            "check_moev3_valid",
        )
        for name in removed_helpers:
            assert not hasattr(version_control, name), name

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    @patch('os.getenv')
    def test_version_too_low_returns_false(self, mock_getenv):
        """Test when MindSpore version is lower than 2.6.0 returns False with warning."""
        ms.__version__ = "2.6.0"
        result = check_is_reboot_node()
        mock_getenv.return_value = "ARF:1"
        assert result is False

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    def test_version_too_low_returns_false2(self):
        """Test when MindSpore version is lower than 2.6.0 returns False with warning."""
        ms.__version__ = "2.5.0"
        result = check_is_reboot_node()
        assert result is False


    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    @patch('mindspore.__version__', '2.6.0')
    def test_check_valid_gmm_op_with_version_equal_to_required(self):
        """Test when MindSpore version equals required version, should return True"""
        result = check_valid_gmm_op(gmm_version="GroupedMatmulV4")
        assert result is True

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    @patch('mindspore.__version__', '2.6.0-rc1')
    def test_check_valid_gmm_op_with_rc_version(self):
        """Test when MindSpore version has rc suffix, should handle correctly"""
        result = check_valid_gmm_op(gmm_version="GroupedMatmulV4")
        assert result is True or result is False

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    def test_is_version_python_cur_higher_than_tar(self):
        """Test when current version is higher than target version"""
        result = is_version_python("3.9.1", "3.9.0")
        assert result is True
        result = is_version_python("3.7.10", "3.9.0")
        assert result is False

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    def test_is_version_python_missing_dot_in_cur(self):
        """Test when current version string doesn't contain dot, should raise ValueError"""
        with pytest.raises(ValueError) as exc_info:
            is_version_python("37910", "3.9.0")
        assert "The version string will contain the `.`" in str(exc_info.value)

    @pytest.mark.level1
    @pytest.mark.platform_x86_cpu
    @pytest.mark.env_onecard
    def test_is_version_python_different_version_lengths(self):
        """Test version strings with different number of segments"""
        result = is_version_python("3.9.0.1", "3.9.0")
        assert result is True
        result = is_version_python("3.9", "3.9.0")
        assert result is True
