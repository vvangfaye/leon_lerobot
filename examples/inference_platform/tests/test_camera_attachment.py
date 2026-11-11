"""Camera attachment generations ignore permissions, but detect real replacements."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from inference_platform.discovery import attachment_present, camera_attachment


@pytest.fixture
def camera(tmp_path):
    node = tmp_path / "video0"
    node.touch()
    link = tmp_path / "usb-camera-video-index0"
    link.symlink_to(node)
    info = {"id": "usb-camera", "kind": "camera", "backend": "opencv", "path": str(link)}
    usb = {
        "usb_path": "3-8",
        "serial": "camera-serial",
        "idVendor": "1234",
        "idProduct": "5678",
        "busnum": "3",
        "devnum": "2",
    }
    return node, link, info, usb


def test_chmod_does_not_change_camera_attachment(camera):
    node, _, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        info["attachment"] = camera_attachment(info)
        inode = node.stat().st_ino
        node.chmod(0o600)
        assert node.stat().st_ino == inode
        assert camera_attachment(info) == info["attachment"]
        assert attachment_present(info)


def test_acl_style_ctime_change_with_same_inode_does_not_disconnect(camera):
    _, _, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_ino=1677, st_ctime_ns=100)):
            info["attachment"] = camera_attachment(info)
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_ino=1677, st_ctime_ns=900000)):
            assert camera_attachment(info) == info["attachment"]
            assert attachment_present(info)


def test_replacing_device_node_at_same_path_changes_attachment(camera):
    node, _, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        info["attachment"] = camera_attachment(info)
        previous_inode = node.stat().st_ino
        replacement = node.with_name("new-video-node")
        replacement.touch()
        assert replacement.stat().st_ino != previous_inode
        replacement.replace(node)
        assert not attachment_present(info)


def test_retargeting_by_id_link_to_different_device_changes_attachment(camera):
    node, link, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        info["attachment"] = camera_attachment(info)
        target = node.with_name("video2")
        target.touch()
        link.unlink()
        link.symlink_to(target)
        assert not attachment_present(info)


@pytest.mark.parametrize(
    "field,replacement",
    [("devnum", "3"), ("busnum", "4"), ("serial", "different-camera"), ("usb_path", "3-9")],
)
def test_usb_generation_or_physical_identity_change_disconnects(camera, field, replacement):
    _, _, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        info["attachment"] = camera_attachment(info)
        usb[field] = replacement
        assert not attachment_present(info)


def test_removed_device_node_is_not_present(camera):
    node, _, info, usb = camera
    with patch("inference_platform.discovery.usb_identity", return_value=usb):
        info["attachment"] = camera_attachment(info)
        node.unlink()
        assert not attachment_present(info)
