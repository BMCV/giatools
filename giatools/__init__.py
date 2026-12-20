"""
Copyright 2017-2025 Leonid Kostrykin, Biomedical Computer Vision Group, Heidelberg University.

Distributed under the MIT license.
See file LICENSE for detail or copy at https://opensource.org/licenses/MIT
"""

from .cli import ToolBaseplate
from .image import (
    Image,
    default_normalized_axes,
)
from .image_processor import (
    BroadcastingImageProcessor,
    ImageProcessor,
)
from .version import __version__

__all__ = [
    '__version__',
    'default_normalized_axes',
    'Image',
    'ImageProcessor',
    'BroadcastingImageProcessor',
    'require_backend',
    'ToolBaseplate',
    'VERSION',
]


#: Alias for backward compatibility.
VERSION = __version__


def require_backend(name: str):
    """
    Ensures that the backend with the given `name` is available.

    Raises:
        ImportError: If the backend is not available.
    """
    from .io import backends

    for backend in backends:
        if backend.name == name:
            break
    else:
        raise ImportError(f'The backend "{name}" is not available.')
