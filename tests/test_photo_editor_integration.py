"""Tests for the Photo Editor tool."""

import pytest
from tools.photo_editor import photo_editor


class TestPhotoEditor:
    def test_initialization(self):
        assert photo_editor is not None

    def test_has_methods(self):
        assert hasattr(photo_editor, 'get_status')
        assert hasattr(photo_editor, 'apply_filter')
        assert hasattr(photo_editor, 'remove_background')

    def test_get_status(self):
        status = photo_editor.get_status()
        assert isinstance(status, dict)
